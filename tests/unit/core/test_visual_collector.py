"""Visual collector tests.

Two things carry the weight here.

**Path containment.** An image seed is operator text that becomes a filesystem
read, and the seed layer passes `../` through unchanged — so this collector is
the platform's one path-traversal surface, and the traversal tests below are
the check that stands between a seed and `/etc/passwd`.

**Honest absence.** An image nobody read, an image that failed to read, and an
image with nothing in it are three different findings. A result that collapses
them is wrong rather than merely thin.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.unit.core.test_visual_inspect import (
    ascii_entry,
    build_exif,
    build_jpeg,
    build_png,
)

from osint_profiler.core.collectors.base import CollectorContext
from osint_profiler.core.collectors.visual.collector import (
    MAX_IMAGES_BY_DEPTH,
    ImagePathError,
    VisualCollector,
    resolve_local_image,
)
from osint_profiler.core.engagement.service import EngagementService
from osint_profiler.core.evidence.service import EvidenceService
from osint_profiler.core.models import (
    Engagement,
    EngagementType,
    EvidenceType,
    InvestigationDepth,
    Seed,
    SeedType,
)
from osint_profiler.core.security.http_client import HttpClientError
from osint_profiler.core.visual.ocr import NullOcrEngine, OcrEngine, OcrResult, OcrTextBlock

pytestmark = pytest.mark.asyncio


def make_context(
    *,
    seeds: list[tuple[SeedType, str]] | None = None,
    depth: InvestigationDepth = InvestigationDepth.STANDARD,
    http: object | None = None,
) -> CollectorContext:
    """A collector context with the given image seeds."""
    engagement = Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Case",
    )
    return CollectorContext(
        investigation_id="inv-1",
        engagement=engagement,
        seeds=[
            Seed(id=f"s{index}", seed_type=seed_type, value=value)
            for index, (seed_type, value) in enumerate(seeds or [])
        ],
        depth=depth,
        http=http,  # type: ignore[arg-type]
        evidence=EvidenceService(),
        engagements=EngagementService(),
    )


class FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code
        self.headers = {"content-type": "image/jpeg"}
        self.final_url = "https://example.test/a.jpg"


class FakeHttp:
    def __init__(self, response: object | Exception):
        self.response = response
        self.requested: list[str] = []

    async def get(self, url: str, **kwargs: object) -> object:
        self.requested.append(url)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


# ---------------------------------------------------------------------------
# Path containment
# ---------------------------------------------------------------------------


class TestPathContainment:
    """The platform's one path-traversal surface."""

    @pytest.mark.parametrize(
        "attack",
        [
            "../secret.txt",
            "../../etc/passwd",
            "sub/../../outside.txt",
            "./../../outside.txt",
        ],
    )
    async def test_traversal_is_refused(self, tmp_path: Path, attack: str):
        root = tmp_path / "images"
        root.mkdir()
        (tmp_path / "secret.txt").write_bytes(b"secret")
        (tmp_path / "outside.txt").write_bytes(b"secret")

        with pytest.raises(ImagePathError, match="escapes the image root"):
            resolve_local_image(attack, root=root)

    async def test_an_absolute_path_outside_the_root_is_refused(self, tmp_path: Path):
        """An absolute path would otherwise replace the root entirely."""
        root = tmp_path / "images"
        root.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"secret")

        with pytest.raises(ImagePathError):
            resolve_local_image(str(outside), root=root)

    async def test_a_symlink_out_of_the_root_is_refused(self, tmp_path: Path):
        """Resolution follows links, which a string comparison would miss."""
        root = tmp_path / "images"
        root.mkdir()
        secret = tmp_path / "secret.txt"
        secret.write_bytes(b"secret")

        link = root / "innocent.jpg"
        try:
            link.symlink_to(secret)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not permitted on this machine")

        with pytest.raises(ImagePathError, match="escapes the image root"):
            resolve_local_image("innocent.jpg", root=root)

    async def test_a_file_inside_the_root_is_allowed(self, tmp_path: Path):
        root = tmp_path / "images"
        root.mkdir()
        (root / "photo.jpg").write_bytes(build_jpeg())

        resolved = resolve_local_image("photo.jpg", root=root)
        assert resolved.name == "photo.jpg"

    async def test_a_nested_file_inside_the_root_is_allowed(self, tmp_path: Path):
        root = tmp_path / "images"
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "photo.jpg").write_bytes(build_jpeg())

        assert resolve_local_image("sub/photo.jpg", root=root).exists()

    async def test_a_missing_file_is_refused(self, tmp_path: Path):
        with pytest.raises(ImagePathError, match="does not exist"):
            resolve_local_image("nope.jpg", root=tmp_path)

    async def test_a_directory_is_refused(self, tmp_path: Path):
        (tmp_path / "sub").mkdir()
        with pytest.raises(ImagePathError, match="not a regular file"):
            resolve_local_image("sub", root=tmp_path)

    async def test_an_empty_path_is_refused(self, tmp_path: Path):
        with pytest.raises(ImagePathError, match="empty"):
            resolve_local_image("   ", root=tmp_path)


class TestLocalReadsRequireAnExplicitRoot:
    async def test_without_a_root_local_seeds_are_refused(self, tmp_path: Path):
        """The right default when seeds did not come from the operator's hands."""
        (tmp_path / "photo.jpg").write_bytes(build_jpeg())
        collector = VisualCollector(image_root=None)

        result = await collector.collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        assert result.evidence == []
        failures = result.metadata["failures"]
        assert "no image root is configured" in str(failures)

    async def test_with_a_root_the_file_is_read(self, tmp_path: Path):
        (tmp_path / "photo.jpg").write_bytes(build_jpeg())
        collector = VisualCollector(image_root=tmp_path)

        result = await collector.collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        assert result.succeeded
        assert result.evidence


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


class TestCollection:
    async def test_no_image_seeds_skips_rather_than_failing(self):
        result = await VisualCollector().collect(make_context())

        assert result.was_skipped
        assert "no image seeds" in (result.skipped_reason or "")

    async def test_metadata_becomes_evidence(self, tmp_path: Path):
        exif = build_exif(
            entries=[
                ascii_entry(0x010F, "Canon"),
                ascii_entry(0x0110, "EOS 5D"),
                ascii_entry(0x013B, "Erkan Şahin"),
            ]
        )
        (tmp_path / "photo.jpg").write_bytes(build_jpeg(exif=exif))

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        values = [evidence.raw_value for evidence in result.evidence]
        assert "Canon EOS 5D" in values
        assert "Erkan Şahin" in values

    async def test_the_image_itself_is_recorded_as_image_evidence(self, tmp_path: Path):
        (tmp_path / "photo.jpg").write_bytes(build_jpeg())

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        assert any(e.data_type is EvidenceType.IMAGE for e in result.evidence)

    async def test_every_evidence_carries_its_reason(self, tmp_path: Path):
        """Provenance: a reviewer asking why must get an answer."""
        exif = build_exif(entries=[ascii_entry(0x0110, "EOS 5D")])
        (tmp_path / "photo.jpg").write_bytes(build_jpeg(exif=exif))

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        for evidence in result.evidence:
            assert evidence.confidence.explanation.strip()

    async def test_the_clues_own_reason_reaches_the_evidence(self, tmp_path: Path):
        """Provenance is only useful if the specific reason survives.

        A generic default would also pass "has an explanation", while telling a
        reviewer nothing about why this particular finding is only a lead.
        """
        exif = build_exif(entries=[ascii_entry(0x013B, "Erkan Şahin")])
        (tmp_path / "photo.jpg").write_bytes(build_jpeg(exif=exif))

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        artist = next(e for e in result.evidence if e.raw_value == "Erkan Şahin")
        assert "not necessarily the subject" in artist.confidence.explanation

    async def test_a_corrupt_image_costs_only_itself(self, tmp_path: Path):
        """One broken file must not end a run that others contribute to."""
        (tmp_path / "good.jpg").write_bytes(build_jpeg())
        (tmp_path / "bad.jpg").write_bytes(b"not an image at all")

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(
                seeds=[
                    (SeedType.IMAGE, "good.jpg"),
                    (SeedType.IMAGE, "bad.jpg"),
                ]
            )
        )

        assert result.succeeded
        assert result.evidence
        assert len(result.metadata["failures"]) == 1  # type: ignore[arg-type]

    async def test_duplicate_seeds_are_read_once(self, tmp_path: Path):
        (tmp_path / "photo.jpg").write_bytes(build_jpeg())

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(
                seeds=[
                    (SeedType.IMAGE, "photo.jpg"),
                    (SeedType.IMAGE, "photo.jpg"),
                ]
            )
        )

        assert result.metadata["counts"]["read"] == 1  # type: ignore[index]

    @pytest.mark.parametrize(
        "depth", [InvestigationDepth.QUICK, InvestigationDepth.STANDARD]
    )
    async def test_depth_bounds_how_many_images_are_read(
        self, tmp_path: Path, depth: InvestigationDepth
    ):
        limit = MAX_IMAGES_BY_DEPTH[depth]
        seeds = []
        for index in range(limit + 3):
            name = f"photo{index}.jpg"
            (tmp_path / name).write_bytes(build_jpeg())
            seeds.append((SeedType.IMAGE, name))

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=seeds, depth=depth)
        )

        assert result.metadata["counts"]["read"] == limit  # type: ignore[index]


class TestRemoteImages:
    async def test_a_remote_image_is_fetched_through_the_guarded_client(self):
        http = FakeHttp(FakeResponse(build_jpeg()))

        result = await VisualCollector().collect(
            make_context(
                seeds=[(SeedType.IMAGE, "https://example.test/a.jpg")], http=http
            )
        )

        assert http.requested == ["https://example.test/a.jpg"]
        assert result.evidence

    async def test_a_fetch_failure_is_recorded_not_raised(self):
        http = FakeHttp(HttpClientError("connection refused"))

        result = await VisualCollector().collect(
            make_context(
                seeds=[(SeedType.IMAGE, "https://example.test/a.jpg")], http=http
            )
        )

        assert result.succeeded
        assert "connection refused" in str(result.metadata["failures"])

    async def test_a_bad_status_is_not_parsed(self):
        http = FakeHttp(FakeResponse(build_jpeg(), status_code=404))

        result = await VisualCollector().collect(
            make_context(
                seeds=[(SeedType.IMAGE, "https://example.test/a.jpg")], http=http
            )
        )

        assert result.evidence == []

    async def test_without_a_client_a_remote_image_is_not_read(self):
        result = await VisualCollector().collect(
            make_context(seeds=[(SeedType.IMAGE, "https://example.test/a.jpg")])
        )

        assert "no HTTP client" in str(result.metadata["failures"])

    async def test_a_file_url_is_not_treated_as_remote(self, tmp_path: Path):
        """file:// would be a route to the filesystem skipping the root check."""
        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "file:///etc/passwd")])
        )

        assert result.evidence == []
        assert result.metadata["failures"]


class TestOcrSeam:
    """No engine ships, so absence is the case that must behave."""

    async def test_without_an_engine_text_is_reported_unread(self, tmp_path: Path):
        (tmp_path / "photo.jpg").write_bytes(build_jpeg())

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        unread = result.metadata["unread"]
        assert any("no OCR engine" in note for note in unread)  # type: ignore[union-attr]

    async def test_the_null_engine_is_treated_as_no_engine(self, tmp_path: Path):
        (tmp_path / "photo.jpg").write_bytes(build_jpeg())

        result = await VisualCollector(
            image_root=tmp_path, ocr=NullOcrEngine()
        ).collect(make_context(seeds=[(SeedType.IMAGE, "photo.jpg")]))

        assert any("no OCR engine" in note for note in result.metadata["unread"])  # type: ignore[union-attr]

    async def test_a_working_engine_produces_text_evidence(self, tmp_path: Path):
        """The seam works the moment an engine is plugged into it."""

        class WorkingEngine(OcrEngine):
            name = "fake"

            def available(self) -> bool:
                return True

            def read(self, content: bytes, *, source: str) -> OcrResult:
                return OcrResult(
                    engine=self.name,
                    blocks=[OcrTextBlock(text="FIRAT ÜNİVERSİTESİ", confidence=0.9)],
                )

        (tmp_path / "photo.jpg").write_bytes(build_jpeg())

        result = await VisualCollector(
            image_root=tmp_path, ocr=WorkingEngine()
        ).collect(make_context(seeds=[(SeedType.IMAGE, "photo.jpg")]))

        assert "FIRAT ÜNİVERSİTESİ" in [e.raw_value for e in result.evidence]

    async def test_a_crashing_engine_costs_only_its_text(self, tmp_path: Path):
        class BrokenEngine(OcrEngine):
            name = "broken"

            def available(self) -> bool:
                return True

            def read(self, content: bytes, *, source: str) -> OcrResult:
                raise RuntimeError("segfault in the decoder")

        (tmp_path / "photo.jpg").write_bytes(build_jpeg())

        result = await VisualCollector(
            image_root=tmp_path, ocr=BrokenEngine()
        ).collect(make_context(seeds=[(SeedType.IMAGE, "photo.jpg")]))

        assert result.succeeded
        assert result.evidence  # metadata clues still made it through
        assert any("segfault" in note for note in result.metadata["unread"])  # type: ignore[union-attr]


class TestReporting:
    async def test_the_summary_separates_read_from_failed(self, tmp_path: Path):
        (tmp_path / "good.jpg").write_bytes(build_jpeg())
        (tmp_path / "bad.jpg").write_bytes(b"garbage")

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(
                seeds=[(SeedType.IMAGE, "good.jpg"), (SeedType.IMAGE, "bad.jpg")]
            )
        )

        counts = result.metadata["counts"]
        assert counts["read"] == 1  # type: ignore[index]
        assert counts["failed"] == 1  # type: ignore[index]

    async def test_a_partial_read_is_visible(self, tmp_path: Path):
        """A truncated result must never look complete."""
        exif = build_exif(entries=[ascii_entry(0x0110, "Camera")]) + b"\x00" * 1_100_000
        (tmp_path / "fat.tif").write_bytes(exif)

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "fat.tif")])
        )

        images = result.metadata["images"]
        assert images[0]["truncated"]  # type: ignore[index]

    async def test_location_presence_is_reported(self, tmp_path: Path):
        (tmp_path / "photo.jpg").write_bytes(
            build_jpeg(exif=build_exif(gps=(41.008238, 28.978359)))
        )

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "photo.jpg")])
        )

        assert result.metadata["counts"]["with_location"] == 1  # type: ignore[index]

    async def test_a_png_without_metadata_still_reports_cleanly(self, tmp_path: Path):
        (tmp_path / "plain.png").write_bytes(build_png())

        result = await VisualCollector(image_root=tmp_path).collect(
            make_context(seeds=[(SeedType.IMAGE, "plain.png")])
        )

        assert result.succeeded
        assert result.metadata["images"][0]["has_metadata"] is False  # type: ignore[index]
