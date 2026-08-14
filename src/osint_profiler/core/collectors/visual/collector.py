"""Turning supplied images into evidence.

An image reaches an investigation one of two ways, and they carry different
risks, so this collector treats them differently.

**A local file** is one the operator put on their own disk. The risk is not
the file's content — Phase 32 handles that — but the *path*. An image seed is
operator-controlled text that becomes a filesystem read, which makes it the
platform's one path-traversal surface. So reads are confined to an explicit
root, resolved against symlinks, and refused otherwise. `../../etc/passwd`
reaching this collector must not read `/etc/passwd`, and the seed layer does
not stop it: it passes traversal strings through unchanged.

**A remote image** is fetched through the same guarded client as everything
else, which is what keeps SSRF protection in one place. It is also subject to
the engagement's scope, because a URL the operator typed is still a target
somebody has to have authorized.

Nothing found inside an image is ever fetched. That is the rule documents
follow too, and for the same reason: an image full of references is a list of
strings here, and the leads it produces are for the expansion engine to weigh
rather than for this collector to chase.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.models import InvestigationDepth, SeedType
from osint_profiler.core.reliability.service import SourceContext, SourceKind
from osint_profiler.core.security.http_client import HttpClientError
from osint_profiler.core.visual.clues import (
    VisualFindings,
    evidence_type_for,
    extract_clues,
    is_stale,
    observed_at_for,
)
from osint_profiler.core.visual.inspect import (
    MAX_IMAGE_BYTES,
    ImageError,
    InspectedImage,
    inspect_image,
)
from osint_profiler.core.visual.ocr import OcrEngine, OcrResult, OcrUnavailableError

#: How many images one run will read, by depth. Images are cheap to inspect
#: but each remote one is a fetch, and a run pointed at a gallery should not
#: quietly become a hundred requests.
MAX_IMAGES_BY_DEPTH: dict[InvestigationDepth, int] = {
    InvestigationDepth.QUICK: 3,
    InvestigationDepth.STANDARD: 10,
    InvestigationDepth.DEEP: 30,
}

#: How many images are read at once.
DEFAULT_MAX_CONCURRENCY = 3

Submit = Callable[..., None]


class ImagePathError(RuntimeError):
    """Raised when a local image path is refused."""


@dataclass(frozen=True, slots=True)
class ImageCandidate:
    """One image to read, and where it came from."""

    reference: str
    #: True when the reference is a local file rather than a URL.
    local: bool
    origin: str


@dataclass(slots=True)
class ImageReading:
    """The outcome of reading one image."""

    candidate: ImageCandidate
    image: InspectedImage | None = None
    findings: VisualFindings | None = None
    error: str = ""
    #: Clue value to the id of the evidence recorded for it. Carried so a
    #: correlation can cite its source: the graph refuses an uncited edge, and
    #: this is what makes citing one possible.
    evidence_ids: dict[str, str] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.image is not None


def resolve_local_image(reference: str, *, root: Path) -> Path:
    """Resolve a local image reference inside `root`, or refuse it.

    The platform's one path-traversal surface. An image seed is operator text
    that becomes a filesystem read, and the seed layer passes `../` through
    unchanged, so containment is enforced here.

    Resolution happens before the check and follows symlinks, because a link
    inside the root pointing outside it is the case a string comparison on the
    raw path would miss.
    """
    if not reference.strip():
        raise ImagePathError("image path is empty")

    try:
        resolved_root = root.resolve(strict=False)
        candidate = (resolved_root / reference).resolve(strict=False)
    except (OSError, ValueError, RuntimeError) as exc:
        # RuntimeError covers a symlink loop, which resolve() raises on.
        raise ImagePathError(f"path could not be resolved: {exc}") from exc

    if not candidate.is_relative_to(resolved_root):
        raise ImagePathError(
            f"path escapes the image root: {reference!r} resolves outside {resolved_root}"
        )

    if not candidate.exists():
        raise ImagePathError(f"file does not exist: {reference!r}")
    if not candidate.is_file():
        raise ImagePathError(f"not a regular file: {reference!r}")

    return candidate


@dataclass(slots=True)
class VisualCollector(Collector):
    """Reads the images an investigation was pointed at."""

    name: str = "visual"
    required_seed_types: frozenset[SeedType] = frozenset({SeedType.IMAGE})

    max_concurrency: int = DEFAULT_MAX_CONCURRENCY

    #: Directory local image seeds are resolved inside. None means local files
    #: are refused entirely, which is the correct default for a run whose
    #: seeds came from somewhere other than the operator's own hands.
    image_root: Path | None = None

    #: Text recognition, when the platform has any. None means unread, which
    #: is reported rather than silently producing no text clues.
    ocr: OcrEngine | None = None

    async def collect(self, context: CollectorContext) -> CollectorResult:
        """Read the candidate images and record what they carry."""
        result = CollectorResult(collector_name=self.name)

        candidates = self._candidates(context)
        if not candidates:
            return CollectorResult.skipped(self.name, "no image seeds supplied")

        semaphore = asyncio.Semaphore(self.max_concurrency)
        readings = list(
            await asyncio.gather(
                *(self._read(context, candidate, semaphore) for candidate in candidates)
            )
        )

        for reading in readings:
            if reading.findings is not None:
                self._record(context, result, reading)

        # Carried on the result rather than written to a graph here: a
        # collector produces evidence, and deciding what that evidence means
        # for the graph belongs to the correlation phase. Clues are handed over
        # intact because evidence alone cannot express them — every clue kind
        # but the file hash stores as a plain observation, so a location and a
        # camera model are indistinguishable once recorded.
        result.metadata["findings"] = [
            reading.findings for reading in readings if reading.findings is not None
        ]
        result.metadata["clue_evidence_ids"] = {
            reading.candidate.reference: dict(reading.evidence_ids)
            for reading in readings
            if reading.findings is not None
        }

        result.metadata.update(self._summarize(readings))
        return result

    def _candidates(self, context: CollectorContext) -> list[ImageCandidate]:
        """Return the images to read, in the order supplied."""
        limit = MAX_IMAGES_BY_DEPTH.get(context.depth, 10)
        seen: set[str] = set()
        candidates: list[ImageCandidate] = []

        for value in context.seed_values(SeedType.IMAGE):
            reference = value.strip()
            if not reference or reference in seen:
                continue
            seen.add(reference)
            candidates.append(
                ImageCandidate(
                    reference=reference,
                    local=not _is_url(reference),
                    origin=f"image seed {reference!r}",
                )
            )

        return candidates[:limit]

    async def _read(
        self,
        context: CollectorContext,
        candidate: ImageCandidate,
        semaphore: asyncio.Semaphore,
    ) -> ImageReading:
        """Read one image, recording rather than raising failures."""
        reading = ImageReading(candidate=candidate)

        async with semaphore:
            try:
                content = (
                    self._read_local(candidate)
                    if candidate.local
                    else await self._fetch(context, candidate)
                )
            except asyncio.CancelledError:
                raise
            except (ImagePathError, HttpClientError) as exc:
                reading.error = str(exc)
                return reading
            except Exception as exc:
                reading.error = f"{type(exc).__name__}: {exc}"
                return reading

        if content is None:
            return reading

        try:
            reading.image = inspect_image(content, source=candidate.reference)
        except ImageError as exc:
            reading.error = str(exc)
            return reading
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # inspect_image contains its own failures; this is the backstop.
            reading.error = f"image could not be read: {type(exc).__name__}: {exc}"
            return reading

        reading.findings = extract_clues(
            reading.image, ocr=self._recognize(content, candidate)
        )
        return reading

    def _read_local(self, candidate: ImageCandidate) -> bytes:
        """Read a local file, confined to the configured root."""
        if self.image_root is None:
            raise ImagePathError(
                "local image seeds are not enabled for this run; "
                "no image root is configured"
            )

        path = resolve_local_image(candidate.reference, root=self.image_root)

        size = path.stat().st_size
        if size > MAX_IMAGE_BYTES:
            raise ImagePathError(
                f"image is {size} bytes, over the {MAX_IMAGE_BYTES} byte limit"
            )

        return path.read_bytes()

    async def _fetch(
        self, context: CollectorContext, candidate: ImageCandidate
    ) -> bytes | None:
        """Fetch a remote image through the guarded client."""
        if context.http is None:
            raise HttpClientError("no HTTP client available to fetch images")

        context.check_scope(candidate.reference)
        response = await context.http.get(candidate.reference)

        status = getattr(response, "status_code", None)
        if status is None or not (200 <= int(status) < 300):
            raise HttpClientError(f"unusable response status {status}")

        content = getattr(response, "content", b"")
        if not isinstance(content, bytes) or not content:
            raise HttpClientError("response carried no readable body")

        return content

    def _recognize(self, content: bytes, candidate: ImageCandidate) -> OcrResult | None:
        """Run text recognition, if this platform has any.

        None means no engine at all, which `extract_clues` records as an unread
        channel. An engine that failed returns a result carrying its error —
        also unread, but for a reason worth reporting differently.
        """
        if self.ocr is None or not self.ocr.available():
            return None

        try:
            return self.ocr.read(content, source=candidate.reference)
        except OcrUnavailableError as exc:
            return OcrResult.unavailable(self.ocr.name, str(exc))
        except Exception as exc:
            return OcrResult(
                engine=self.ocr.name,
                error=f"{type(exc).__name__}: {exc}",
            )

    # -- evidence ---------------------------------------------------------

    def _record(
        self,
        context: CollectorContext,
        result: CollectorResult,
        reading: ImageReading,
    ) -> None:
        """Turn one image's clues into evidence."""
        image = reading.image
        findings = reading.findings
        assert image is not None and findings is not None

        source_context = SourceContext(
            # An image is a primary artefact: it is the thing itself, not a
            # description of it.
            primary_source=True,
            attributed=bool(image.metadata.artist),
            dated=image.metadata.taken_at is not None,
            # A supplied image is one the operator believes concerns the
            # target. Believing it does not make it so, and an image carries
            # no self-evident link to a person.
            identity_uncertain=True,
        )

        for clue in findings.clues:
            intake = context.evidence.submit(
                source_type="image",
                collector=self.name,
                raw_value=clue.value,
                normalized_value=clue.value,
                data_type=evidence_type_for(clue.kind),
                source_url=reading.candidate.reference
                if not reading.candidate.local
                else None,
                source_kind=SourceKind.UNKNOWN,
                source_context=source_context,
                observed_at=observed_at_for(clue, image),
                confidence_explanation=clue.reason,
            )
            if not intake.is_duplicate:
                result.evidence.append(intake.evidence)

            # Recorded whether or not the observation was new: a duplicate is
            # still evidence this clue can cite, and a correlation left uncited
            # because an identical clue arrived twice would be refused for a
            # reason that has nothing to do with the correlation.
            reading.evidence_ids[clue.value] = intake.evidence.id

    @staticmethod
    def _summarize(readings: list[ImageReading]) -> dict[str, object]:
        """Report what was read, what it yielded, and what nobody read."""
        read = [r for r in readings if r.image is not None]
        failed = [r for r in readings if r.image is None]

        return {
            "images": [
                {
                    "source": r.candidate.reference,
                    "local": r.candidate.local,
                    "format": r.image.image_format.value if r.image else None,
                    "dimensions": (
                        f"{r.image.width}x{r.image.height}"
                        if r.image and r.image.has_dimensions
                        else ""
                    ),
                    "has_metadata": (
                        not r.image.metadata.is_empty if r.image else False
                    ),
                    "has_location": r.findings.has_location if r.findings else False,
                    "clues": len(r.findings.clues) if r.findings else 0,
                    # Kept visible: a partial read must never look complete.
                    "truncated": r.image.truncated if r.image else [],
                    "warnings": r.image.warnings if r.image else [],
                    "stale": is_stale(r.image) if r.image else False,
                }
                for r in read
            ],
            "failures": [
                {"source": r.candidate.reference, "reason": r.error} for r in failed
            ],
            # The gaps. Reported separately from failures because an image
            # nobody read is not an image that failed to read.
            "unread": sorted(
                {note for r in read if r.findings for note in r.findings.unread}
            ),
            "counts": {
                "read": len(read),
                "failed": len(failed),
                "with_metadata": len(
                    [r for r in read if r.image and not r.image.metadata.is_empty]
                ),
                "with_location": len([r for r in read if r.findings and r.findings.has_location]),
                "clues": sum(len(r.findings.clues) for r in read if r.findings),
            },
        }


def _is_url(reference: str) -> bool:
    """Whether a reference is a URL rather than a local path.

    Only http(s) counts. `file://` is deliberately not a URL here: it would be
    a route to the filesystem that skips the root confinement above.
    """
    lowered = reference.strip().lower()
    return lowered.startswith(("http://", "https://"))
