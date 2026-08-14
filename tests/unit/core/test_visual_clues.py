"""Visual clue extraction tests.

The risk this layer carries is over-reading. Every EXIF field has a plausible
innocent explanation that would make a confident finding wrong, and the
temptation is to treat `/Artist` as a name, a timestamp as a date, and a GPS
fix as an address.

So these tests hold the layer to three things: nothing an image yields may
claim more than MEDIUM on its own, every clue must carry the reason it is only
a clue, and an image nobody read must never be reported as an image with
nothing in it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from osint_profiler.core.models import EvidenceType
from osint_profiler.core.visual.clues import (
    COARSE_PRECISION_DIGITS,
    ClueKind,
    ClueStrength,
    evidence_type_for,
    extract_clues,
    is_stale,
    observed_at_for,
)
from osint_profiler.core.visual.inspect import (
    GpsPosition,
    ImageFormat,
    ImageMetadata,
    InspectedImage,
)
from osint_profiler.core.visual.ocr import OcrResult, OcrTextBlock

pytestmark = pytest.mark.unit


def make_image(
    *,
    metadata: ImageMetadata | None = None,
    perceptual_hash: str = "",
    source: str = "photo.jpg",
) -> InspectedImage:
    """An inspected image, without going through a real file."""
    return InspectedImage(
        source=source,
        image_format=ImageFormat.JPEG,
        byte_size=1024,
        width=1920,
        height=1080,
        content_hash="a" * 64,
        perceptual_hash=perceptual_hash,
        metadata=metadata or ImageMetadata(),
    )


class TestFileIdentity:
    def test_content_hash_is_always_recorded(self):
        findings = extract_clues(make_image())
        identity = findings.of_kind(ClueKind.FILE_IDENTITY)

        assert any(clue.value == "a" * 64 for clue in identity)

    def test_perceptual_hash_is_recorded_when_available(self):
        findings = extract_clues(make_image(perceptual_hash="ff00ff00"))
        values = [clue.value for clue in findings.of_kind(ClueKind.FILE_IDENTITY)]

        assert "ff00ff00" in values

    def test_missing_perceptual_hash_is_reported_as_a_gap(self):
        """Its absence costs a correlation, so it is stated rather than hidden."""
        findings = extract_clues(make_image(perceptual_hash=""))

        assert any("perceptual hash unavailable" in note for note in findings.unread)

    def test_perceptual_hash_points_somewhere(self):
        findings = extract_clues(make_image(perceptual_hash="ff00ff00"))
        clue = next(
            c for c in findings.of_kind(ClueKind.FILE_IDENTITY) if c.value == "ff00ff00"
        )

        assert clue.is_actionable


class TestDeviceClues:
    def test_camera_is_recorded(self):
        metadata = ImageMetadata(make="NIKON CORPORATION", model="NIKON D750")
        findings = extract_clues(make_image(metadata=metadata))

        device = findings.of_kind(ClueKind.DEVICE)
        assert len(device) == 1
        assert device[0].value == "NIKON D750"

    def test_a_distinctive_camera_carries_more_weight(self):
        metadata = ImageMetadata(make="NIKON CORPORATION", model="NIKON D750")
        findings = extract_clues(make_image(metadata=metadata))

        assert findings.of_kind(ClueKind.DEVICE)[0].strength is ClueStrength.MEDIUM

    def test_a_ubiquitous_phone_is_marked_weak(self):
        """Millions of people own one; it distinguishes almost nobody."""
        metadata = ImageMetadata(make="Apple", model="iPhone 15 Pro")
        findings = extract_clues(make_image(metadata=metadata))

        clue = findings.of_kind(ClueKind.DEVICE)[0]
        assert clue.strength is ClueStrength.WEAK
        assert "extremely common" in clue.reason

    def test_the_reason_says_a_model_is_not_an_owner(self):
        metadata = ImageMetadata(make="Canon", model="EOS 5D")
        findings = extract_clues(make_image(metadata=metadata))

        assert "not an owner" in findings.of_kind(ClueKind.DEVICE)[0].reason

    def test_no_camera_produces_no_device_clue(self):
        findings = extract_clues(make_image())
        assert findings.of_kind(ClueKind.DEVICE) == []


class TestSoftwareClues:
    def test_specific_software_is_recorded(self):
        metadata = ImageMetadata(software="Adobe Lightroom 13.2")
        findings = extract_clues(make_image(metadata=metadata))

        clues = findings.of_kind(ClueKind.SOFTWARE)
        assert len(clues) == 1
        assert clues[0].strength is ClueStrength.WEAK

    def test_generic_software_is_dropped(self):
        """A clue nobody could act on is noise in a report."""
        findings = extract_clues(make_image(metadata=ImageMetadata(software="Picasa")))
        assert findings.of_kind(ClueKind.SOFTWARE) == []

    def test_the_reason_calls_it_a_habit(self):
        metadata = ImageMetadata(software="darktable 4.6")
        findings = extract_clues(make_image(metadata=metadata))

        assert "habit rather than an identity" in findings.of_kind(ClueKind.SOFTWARE)[0].reason


class TestAttributionClues:
    """The most tempting field in EXIF and the easiest to over-read."""

    def test_artist_is_recorded(self):
        metadata = ImageMetadata(artist="Erkan Şahin")
        findings = extract_clues(make_image(metadata=metadata))

        clues = findings.of_kind(ClueKind.ATTRIBUTION)
        assert clues[0].value == "Erkan Şahin"

    def test_attribution_never_claims_to_identify_the_subject(self):
        metadata = ImageMetadata(artist="Erkan Şahin")
        findings = extract_clues(make_image(metadata=metadata))

        reason = findings.of_kind(ClueKind.ATTRIBUTION)[0].reason
        assert "not necessarily the photographer" in reason
        assert "not necessarily the subject" in reason

    def test_attribution_tops_out_at_medium(self):
        """A name in a file is a lead, never an identification."""
        metadata = ImageMetadata(artist="Erkan Şahin", copyright="(c) Erkan Şahin")
        findings = extract_clues(make_image(metadata=metadata))

        for clue in findings.of_kind(ClueKind.ATTRIBUTION):
            assert clue.strength is ClueStrength.MEDIUM

    def test_copyright_is_recorded_separately(self):
        metadata = ImageMetadata(artist="A", copyright="(c) B")
        findings = extract_clues(make_image(metadata=metadata))

        assert len(findings.of_kind(ClueKind.ATTRIBUTION)) == 2


class TestCaptureTime:
    def test_capture_time_is_recorded(self):
        taken = datetime(2024, 6, 21, 14, 22, tzinfo=UTC)
        findings = extract_clues(make_image(metadata=ImageMetadata(taken_at=taken)))

        clues = findings.of_kind(ClueKind.CAPTURE_TIME)
        assert clues[0].observed_at == taken

    def test_the_reason_warns_about_clocks_and_zones(self):
        taken = datetime(2024, 6, 21, tzinfo=UTC)
        findings = extract_clues(make_image(metadata=ImageMetadata(taken_at=taken)))

        reason = findings.of_kind(ClueKind.CAPTURE_TIME)[0].reason
        assert "no timezone" in reason
        assert "wrong clocks" in reason

    def test_no_timestamp_invents_nothing(self):
        findings = extract_clues(make_image())
        assert findings.of_kind(ClueKind.CAPTURE_TIME) == []


class TestLocationClues:
    """§14 asks for coarse location, and this is where that is enforced."""

    def test_coordinates_are_published_coarsened(self):
        gps = GpsPosition(latitude=41.008238, longitude=28.978359, precision_digits=6)
        findings = extract_clues(make_image(metadata=ImageMetadata(gps=gps)))

        clue = findings.of_kind(ClueKind.LOCATION)[0]
        assert clue.value == "41.01, 28.98"

    def test_precise_source_data_is_never_published(self):
        gps = GpsPosition(latitude=41.008238, longitude=28.978359, precision_digits=6)
        findings = extract_clues(make_image(metadata=ImageMetadata(gps=gps)))

        assert "41.008238" not in findings.of_kind(ClueKind.LOCATION)[0].value

    def test_withheld_precision_is_disclosed_in_the_reason(self):
        """The operator should know precision existed and was withheld."""
        gps = GpsPosition(latitude=41.008238, longitude=28.978359, precision_digits=6)
        findings = extract_clues(make_image(metadata=ImageMetadata(gps=gps)))

        reason = findings.of_kind(ClueKind.LOCATION)[0].reason
        assert "not published here" in reason

    def test_the_reason_refuses_the_address_inference(self):
        gps = GpsPosition(latitude=41.01, longitude=28.98, precision_digits=2)
        findings = extract_clues(make_image(metadata=ImageMetadata(gps=gps)))

        reason = findings.of_kind(ClueKind.LOCATION)[0].reason
        assert "not a place they live" in reason

    def test_coarse_precision_matches_the_stated_constant(self):
        gps = GpsPosition(latitude=1.23456789, longitude=2.3456789, precision_digits=8)
        findings = extract_clues(make_image(metadata=ImageMetadata(gps=gps)))

        value = findings.of_kind(ClueKind.LOCATION)[0].value
        for part in value.split(","):
            _, _, fraction = part.strip().partition(".")
            assert len(fraction) <= COARSE_PRECISION_DIGITS

    def test_no_gps_produces_no_location(self):
        findings = extract_clues(make_image())
        assert not findings.has_location


class TestTextClues:
    """The distinction the OCR seam exists to preserve."""

    def test_no_engine_is_recorded_as_unread(self):
        findings = extract_clues(make_image(), ocr=None)

        assert findings.of_kind(ClueKind.TEXT) == []
        assert any("no OCR engine is configured" in note for note in findings.unread)

    def test_an_unavailable_engine_is_recorded_as_unread(self):
        result = OcrResult.unavailable("tesseract", "binary not found")
        findings = extract_clues(make_image(), ocr=result)

        assert any("binary not found" in note for note in findings.unread)

    def test_a_failed_engine_is_recorded_separately(self):
        result = OcrResult(engine="fake", error="decoder crashed")
        findings = extract_clues(make_image(), ocr=result)

        assert any("recognition failed" in note for note in findings.unread)

    def test_an_engine_that_found_nothing_reports_no_gap(self):
        """It ran and found nothing. That is a real finding, not a gap."""
        result = OcrResult(engine="fake", blocks=[])
        findings = extract_clues(make_image(), ocr=result)

        assert findings.unread == [] or all(
            "text" not in note for note in findings.unread
        )

    def test_recognized_text_becomes_a_weak_clue(self):
        result = OcrResult(
            engine="fake",
            blocks=[OcrTextBlock(text="FIRAT ÜNİVERSİTESİ", confidence=0.94)],
        )
        findings = extract_clues(make_image(), ocr=result)

        clues = findings.of_kind(ClueKind.TEXT)
        assert clues[0].value == "FIRAT ÜNİVERSİTESİ"
        assert clues[0].strength is ClueStrength.WEAK

    def test_low_confidence_text_is_not_recorded(self):
        result = OcrResult(
            engine="fake", blocks=[OcrTextBlock(text="blurry guess", confidence=0.1)]
        )
        findings = extract_clues(make_image(), ocr=result)

        assert findings.of_kind(ClueKind.TEXT) == []

    def test_the_reason_names_the_engine_and_its_confidence(self):
        result = OcrResult(
            engine="tesseract", blocks=[OcrTextBlock(text="MEZUNİYET", confidence=0.88)]
        )
        findings = extract_clues(make_image(), ocr=result)

        reason = findings.of_kind(ClueKind.TEXT)[0].reason
        assert "tesseract" in reason
        assert "88%" in reason

    def test_the_reason_treats_the_text_as_untrusted(self):
        result = OcrResult(
            engine="fake", blocks=[OcrTextBlock(text="anything", confidence=0.9)]
        )
        findings = extract_clues(make_image(), ocr=result)

        assert "written by whoever made the image" in findings.of_kind(ClueKind.TEXT)[0].reason


class TestClueDiscipline:
    """Rules that hold across every clue kind."""

    def test_nothing_from_one_image_exceeds_medium(self):
        """Corroboration raises confidence, and that happens in the graph."""
        metadata = ImageMetadata(
            make="Canon",
            model="EOS 5D",
            software="Lightroom",
            artist="Someone",
            taken_at=datetime(2024, 1, 1, tzinfo=UTC),
            gps=GpsPosition(latitude=41.0, longitude=28.0, precision_digits=4),
        )
        result = OcrResult(
            engine="fake", blocks=[OcrTextBlock(text="TEXT", confidence=0.99)]
        )
        findings = extract_clues(
            make_image(metadata=metadata, perceptual_hash="ff00"), ocr=result
        )

        assert findings.clues
        for clue in findings.clues:
            assert clue.strength in (ClueStrength.WEAK, ClueStrength.MEDIUM)

    def test_every_clue_explains_why_it_is_only_a_clue(self):
        metadata = ImageMetadata(
            make="Canon", model="EOS 5D", artist="Someone", software="darktable"
        )
        findings = extract_clues(make_image(metadata=metadata))

        for clue in findings.clues:
            assert clue.reason.strip()

    def test_an_empty_image_still_yields_its_identity(self):
        """A file with no metadata is still a file that can recur."""
        findings = extract_clues(make_image())

        assert findings.of_kind(ClueKind.FILE_IDENTITY)


class TestEvidenceMapping:
    def test_the_image_itself_records_as_image_evidence(self):
        assert evidence_type_for(ClueKind.FILE_IDENTITY) is EvidenceType.IMAGE

    def test_everything_else_records_as_an_observation(self):
        for kind in (
            ClueKind.DEVICE,
            ClueKind.SOFTWARE,
            ClueKind.ATTRIBUTION,
            ClueKind.LOCATION,
            ClueKind.TEXT,
        ):
            assert evidence_type_for(kind) is EvidenceType.OBSERVATION

    def test_clues_inherit_the_capture_time(self):
        """What else was true is only known as of when the photo was taken."""
        taken = datetime(2024, 6, 21, tzinfo=UTC)
        image = make_image(metadata=ImageMetadata(make="Canon", model="EOS", taken_at=taken))
        findings = extract_clues(image)

        device = findings.of_kind(ClueKind.DEVICE)[0]
        assert observed_at_for(device, image) == taken

    def test_without_a_timestamp_nothing_is_invented(self):
        image = make_image(metadata=ImageMetadata(make="Canon", model="EOS"))
        findings = extract_clues(image)

        device = findings.of_kind(ClueKind.DEVICE)[0]
        assert observed_at_for(device, image) is None


class TestStaleness:
    """The contradiction engine needs to know before it calls a conflict."""

    def test_an_old_photograph_is_stale(self):
        old = datetime.now(UTC) - timedelta(days=365 * 12)
        assert is_stale(make_image(metadata=ImageMetadata(taken_at=old)))

    def test_a_recent_photograph_is_not(self):
        recent = datetime.now(UTC) - timedelta(days=200)
        assert not is_stale(make_image(metadata=ImageMetadata(taken_at=recent)))

    def test_an_undated_photograph_is_not_assumed_stale(self):
        assert not is_stale(make_image())
