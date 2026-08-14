"""Visual CLI tests.

The command reads a file from disk and prints what it found. What these tests
hold it to is honesty in the output: a claim by the file must not print as a
verified fact, a partial read must not print as complete, and a coordinate
must not print at a precision the file never had.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from tests.unit.core.test_visual_inspect import (
    ascii_entry,
    build_bmp,
    build_exif,
    build_jpeg,
    build_png,
)

pytestmark = pytest.mark.unit

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so a phrase can be asserted on.

    Rich wraps to the terminal width, which splits a sentence across lines at
    whatever column it reaches. Asserting on the wrapped form would tie these
    tests to a width nobody chose.
    """
    return " ".join(output.split())


@pytest.fixture
def image_file(tmp_path: Path):
    """Write image bytes to a temporary file and return its path."""

    def write(content: bytes, name: str = "photo.jpg") -> Path:
        path = tmp_path / name
        path.write_bytes(content)
        return path

    return write


class TestInspectCommand:
    def test_reports_format_and_dimensions(self, image_file):
        path = image_file(build_png(1024, 768), "avatar.png")
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "1024 x 768" in flat(result.output)
        assert "avatar.png" in result.output

    def test_reports_the_content_hash(self, image_file):
        path = image_file(build_png())
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "SHA-256" in result.output

    def test_reports_camera_and_capture_time(self, image_file):
        exif = build_exif(
            entries=[
                ascii_entry(0x010F, "Canon"),
                ascii_entry(0x0110, "EOS 5D"),
                ascii_entry(0x9003, "2024:03:15 10:30:00"),
            ]
        )
        path = image_file(build_jpeg(exif=exif))
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "Canon EOS 5D" in result.output
        assert "2024-03-15" in result.output

    def test_metadata_is_labelled_as_a_claim(self, image_file):
        """EXIF is trivially editable; the output must not imply otherwise."""
        exif = build_exif(entries=[ascii_entry(0x013B, "Erkan Şahin")])
        path = image_file(build_jpeg(exif=exif))
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert "claims by the file" in flat(result.output)

    def test_absent_metadata_explains_itself(self, image_file):
        """"No EXIF" usually means a platform stripped it, not that none existed."""
        path = image_file(build_jpeg())
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "No EXIF metadata" in flat(result.output)
        assert "strip it on upload" in flat(result.output)

    def test_perceptual_hash_absence_is_explained(self, image_file):
        """An empty field would read as a failure rather than a design choice."""
        path = image_file(build_jpeg())
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert "not decoded" in flat(result.output)

    def test_perceptual_hash_is_shown_when_available(self, image_file):
        path = image_file(build_bmp(16, 16), "sample.bmp")
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "Perceptual hash" in flat(result.output)

    def test_implausible_dimensions_are_flagged(self, image_file):
        path = image_file(build_png(64_000, 64_000), "bomb.png")
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "implausible" in result.output


class TestGpsOutput:
    def test_coordinates_are_coarsened_by_default(self, image_file):
        path = image_file(build_jpeg(exif=build_exif(gps=(41.008238, 28.978359))))
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "41.01" in flat(result.output)
        assert "41.0082" not in flat(result.output)

    def test_exact_coordinates_require_asking(self, image_file):
        path = image_file(build_jpeg(exif=build_exif(gps=(41.008238, 28.978359))))
        result = runner.invoke(app, ["visual", "inspect", str(path), "--show-gps"])

        assert result.exit_code == 0
        assert "41.0082" in flat(result.output)

    def test_precise_fix_carries_a_warning(self, image_file):
        path = image_file(build_jpeg(exif=build_exif(gps=(41.008238, 28.978359))))
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert "identify a building" in flat(result.output)

    def test_no_location_section_without_gps(self, image_file):
        path = image_file(build_jpeg(exif=build_exif(entries=[ascii_entry(0x0110, "X")])))
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert "Location" not in flat(result.output)


class TestFailureHandling:
    def test_unsupported_file_exits_nonzero(self, image_file):
        path = image_file(b"%PDF-1.7 this is not an image", "doc.pdf")
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 1
        assert "Could not inspect" in flat(result.output)

    def test_missing_file_is_refused(self, tmp_path: Path):
        result = runner.invoke(app, ["visual", "inspect", str(tmp_path / "nope.png")])
        assert result.exit_code != 0

    def test_malformed_image_still_reports_what_it_could_read(self, image_file):
        """A corrupt header costs the dimensions, not the whole result."""
        path = image_file(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4, "cut.png")
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert result.exit_code == 0
        assert "SHA-256" in result.output
        assert "Warning" in result.output


class TestCluesOutput:
    """The reason column is what stops a clue being read as a fact."""

    def test_clues_are_hidden_unless_asked_for(self, image_file):
        exif = build_exif(entries=[ascii_entry(0x0110, "EOS 5D")])
        path = image_file(build_jpeg(exif=exif))
        result = runner.invoke(app, ["visual", "inspect", str(path)])

        assert "Investigative clues" not in flat(result.output)

    def test_every_clue_shows_why_it_is_only_a_clue(self, image_file):
        exif = build_exif(entries=[ascii_entry(0x013B, "Erkan Şahin")])
        path = image_file(build_jpeg(exif=exif))
        result = runner.invoke(app, ["visual", "inspect", str(path), "--clues"])

        output = flat(result.output)
        assert result.exit_code == 0
        assert "not necessarily the subject" in output

    def test_the_medium_ceiling_is_stated(self, image_file):
        exif = build_exif(entries=[ascii_entry(0x0110, "EOS 5D")])
        path = image_file(build_jpeg(exif=exif))
        result = runner.invoke(app, ["visual", "inspect", str(path), "--clues"])

        assert "exceeds MEDIUM" in flat(result.output)

    def test_unread_channels_are_listed_separately(self, image_file):
        """A gap an operator can close, not a finding."""
        path = image_file(build_jpeg())
        result = runner.invoke(app, ["visual", "inspect", str(path), "--clues"])

        output = flat(result.output)
        assert "Not read" in output
        assert "no OCR engine is configured" in output

    def test_location_clue_is_coarse_even_with_clues(self, image_file):
        path = image_file(build_jpeg(exif=build_exif(gps=(41.008238, 28.978359))))
        result = runner.invoke(app, ["visual", "inspect", str(path), "--clues"])

        output = flat(result.output)
        assert "41.01, 28.98" in output
        assert "not a place they live" in output


class TestOcrStatusCommand:
    def test_reports_that_no_engine_is_configured(self):
        result = runner.invoke(app, ["visual", "ocr-status"])

        assert result.exit_code == 0
        assert "no" in result.output.lower()

    def test_explains_that_unread_is_not_absent(self):
        """The distinction the whole OCR interface exists to preserve."""
        result = runner.invoke(app, ["visual", "ocr-status"])

        assert "unread rather than as absent" in flat(result.output)

    def test_reports_whether_images_would_leave_the_machine(self):
        result = runner.invoke(app, ["visual", "ocr-status"])

        assert "Images stay local" in flat(result.output)
