"""Perceptual hashing over untrusted image bytes (§53).

`hashing.py` reaches pixel data by hand: `struct.unpack` at computed offsets,
bounds arithmetic written out longhand, no decoder underneath. That is a
deliberate design — `inspect.py` explains why this layer refuses to decode an
image — but it means the safety of the whole path rests on arithmetic that a
malicious file gets to influence.

Coverage measurement found the TIFF sampler had never been executed by a test.
It was reachable from any fetched `.tiff`, and its correctness was assumed. So
the bulk of this file is the sampler's containment behaviour: a header that
lies about its dimensions, a strip offset past the end of the file, a directory
promising tags it does not carry. None of these may raise into a run, and none
may allocate against a number the file chose.

The rest is the comparison contract. `hamming_distance` returning -1 rather
than 0 for an uncomparable pair, and `average_hash` returning "" rather than
raising, are load-bearing: a 0 would read as "no bits differ" and turn a
missing hash into a claimed identity match between two unrelated people.
"""

from __future__ import annotations

import struct

import pytest

from osint_profiler.core.visual.hashing import (
    HASH_GRID,
    MAX_SAMPLE_PIXELS,
    SIMILARITY_THRESHOLD,
    average_hash,
    content_hash,
    hamming_distance,
    looks_like_same_image,
    perceptual_similarity,
)
from osint_profiler.core.visual.inspect import ImageFormat
from tests.unit.core.test_visual_inspect import build_bmp

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Builder. Real TIFF bytes rather than a mock: the thing under test is offset
# arithmetic, and a mock would only test the test.
# ---------------------------------------------------------------------------


def build_tiff(
    width: int = 8,
    height: int = 8,
    *,
    pattern=None,
    samples_per_pixel: int = 1,
    bits: int = 8,
    compression: int = 1,
    big_endian: bool = False,
    strip_offset: int | None = None,
    declared_width: int | None = None,
    declared_height: int | None = None,
    omit_tags: frozenset[int] = frozenset(),
    value_type: int = 4,
) -> bytes:
    """An uncompressed strip TIFF whose pixels follow `pattern(row, column)`.

    The `declared_*` and `omit_tags` parameters exist so a test can make the
    header disagree with the body — which is what a hostile file does, and the
    only way to reach the sampler's bounds checks.
    """
    if pattern is None:

        def pattern(row: int, column: int) -> int:
            return 255 if (row + column) % 2 == 0 else 0

    prefix = ">" if big_endian else "<"

    pixels = bytearray()
    for row in range(height):
        for column in range(width):
            value = pattern(row, column) & 0xFF
            pixels += bytes([value]) * samples_per_pixel

    tags: list[tuple[int, int]] = [
        (0x0100, declared_width if declared_width is not None else width),
        (0x0101, declared_height if declared_height is not None else height),
        (0x0102, bits),
        (0x0103, compression),
        (0x0111, 0),  # strip offset, patched below once the IFD size is known
        (0x0115, samples_per_pixel),
    ]
    tags = [(tag, value) for tag, value in tags if tag not in omit_tags]

    # header (8) + entry count (2) + entries (12 each) + next-IFD pointer (4)
    pixel_start = 8 + 2 + len(tags) * 12 + 4
    tags = [
        (tag, pixel_start if tag == 0x0111 and strip_offset is None else value)
        for tag, value in tags
    ]
    if strip_offset is not None:
        tags = [
            (tag, strip_offset if tag == 0x0111 else value) for tag, value in tags
        ]

    # Values are written inline. `value_type` selects LONG (4) or SHORT (3);
    # real encoders use both, and a SHORT sits in the first two bytes of the
    # four-byte value field rather than filling it.
    ifd = struct.pack(prefix + "H", len(tags))
    for tag, value in tags:
        if value_type == 3:
            payload = struct.pack(prefix + "H", value & 0xFFFF) + b"\x00\x00"
        else:
            payload = struct.pack(prefix + "I", value)
        ifd += struct.pack(prefix + "HHI", tag, value_type, 1) + payload
    ifd += struct.pack(prefix + "I", 0)

    order = b"MM" if big_endian else b"II"
    header = order + struct.pack(prefix + "HH", 42, 0)[:2] + struct.pack(prefix + "I", 8)

    return header + ifd + bytes(pixels)


class TestTheBuilderProducesSomethingSampleable:
    """If this fails, every containment test below is vacuously passing."""

    def test_a_plain_tiff_yields_a_hash(self) -> None:
        assert average_hash(build_tiff(16, 16), ImageFormat.TIFF) != ""

    def test_dimensions_written_as_short_are_read(self) -> None:
        """The common encoding. Most real TIFFs write width and height as
        SHORT rather than LONG, so a sampler that only handled LONG would fail
        on the majority of files while passing every LONG-built test."""

        def wedge(row: int, column: int) -> int:
            return int(255 * row / 7)

        as_long = average_hash(build_tiff(8, 8, pattern=wedge), ImageFormat.TIFF)
        as_short = average_hash(
            build_tiff(8, 8, pattern=wedge, value_type=3), ImageFormat.TIFF
        )

        assert as_short != ""
        assert as_short == as_long

    def test_both_byte_orders_are_read(self) -> None:
        """Motorola and Intel order describe the same picture."""

        def wedge(row: int, column: int) -> int:
            return int(255 * row / 7)

        little = average_hash(build_tiff(8, 8, pattern=wedge), ImageFormat.TIFF)
        big = average_hash(
            build_tiff(8, 8, pattern=wedge, big_endian=True), ImageFormat.TIFF
        )

        assert little != ""
        assert little == big


class TestTiffSampling:
    def test_identical_tiffs_share_a_hash(self) -> None:
        assert average_hash(build_tiff(16, 16), ImageFormat.TIFF) == average_hash(
            build_tiff(16, 16), ImageFormat.TIFF
        )

    def test_rgb_and_grayscale_of_one_picture_agree(self) -> None:
        """Three equal channels are the same brightness as one, so the same
        photograph saved either way must correlate with itself."""

        def wedge(row: int, column: int) -> int:
            return int(255 * column / 15)

        grayscale = average_hash(
            build_tiff(16, 16, pattern=wedge, samples_per_pixel=1), ImageFormat.TIFF
        )
        rgb = average_hash(
            build_tiff(16, 16, pattern=wedge, samples_per_pixel=3), ImageFormat.TIFF
        )

        assert grayscale != ""
        assert hamming_distance(grayscale, rgb) <= SIMILARITY_THRESHOLD

    def test_a_resized_copy_stays_close(self) -> None:
        """The case perceptual hashing exists for."""

        def gradient(columns: int):
            def pattern(row: int, column: int) -> int:
                return int(255 * column / max(columns - 1, 1))

            return pattern

        large = average_hash(build_tiff(64, 64, pattern=gradient(64)), ImageFormat.TIFF)
        small = average_hash(build_tiff(16, 16, pattern=gradient(16)), ImageFormat.TIFF)

        assert looks_like_same_image(large, small)

    def test_different_pictures_do_not_match(self) -> None:
        def left_half(row: int, column: int) -> int:
            return 255 if column < 8 else 0

        def top_half(row: int, column: int) -> int:
            return 255 if row < 8 else 0

        first = average_hash(build_tiff(16, 16, pattern=left_half), ImageFormat.TIFF)
        second = average_hash(build_tiff(16, 16, pattern=top_half), ImageFormat.TIFF)

        assert first != ""
        assert not looks_like_same_image(first, second)

    def test_a_tiff_and_a_bmp_of_one_picture_correlate(self) -> None:
        """The finding this whole module is for: the same profile photograph
        re-saved in a different container on a different platform."""

        def wedge(row: int, column: int) -> int:
            return int(255 * column / 15)

        as_tiff = average_hash(build_tiff(16, 16, pattern=wedge), ImageFormat.TIFF)
        as_bmp = average_hash(build_bmp(16, 16, pattern=wedge), ImageFormat.BMP)

        assert as_tiff != ""
        assert looks_like_same_image(as_tiff, as_bmp)


class TestTiffContainment:
    """A header is a claim by an unknown author, not a fact about the file."""

    def test_a_header_claiming_more_pixels_than_it_holds_yields_no_hash(self) -> None:
        image = build_tiff(8, 8, declared_width=4000, declared_height=4000)

        assert average_hash(image, ImageFormat.TIFF) == ""

    def test_an_implausible_pixel_count_is_refused_without_allocating(self) -> None:
        """Refused on the declared area alone. Reaching the bounds check per
        pixel would already be too late for a header claiming 10^10 pixels."""
        side = int(MAX_SAMPLE_PIXELS**0.5) + 1000
        image = build_tiff(8, 8, declared_width=side, declared_height=side)

        assert average_hash(image, ImageFormat.TIFF) == ""

    def test_a_strip_offset_past_the_end_yields_no_hash(self) -> None:
        image = build_tiff(8, 8, strip_offset=10_000_000)

        assert average_hash(image, ImageFormat.TIFF) == ""

    @pytest.mark.parametrize("missing", [0x0100, 0x0101, 0x0111])
    def test_a_directory_missing_a_required_tag_yields_no_hash(
        self, missing: int
    ) -> None:
        """Width, height and strip offset have no safe default: guessing one
        means computing pixel addresses from a number the file never gave."""
        image = build_tiff(8, 8, omit_tags=frozenset({missing}))

        assert average_hash(image, ImageFormat.TIFF) == ""

    def test_a_compressed_tiff_is_not_decoded(self) -> None:
        """LZW here would mean running a decompressor on hostile input, which
        is the thing this layer exists to avoid."""
        image = build_tiff(8, 8, compression=5)

        assert average_hash(image, ImageFormat.TIFF) == ""

    def test_an_unusual_bit_depth_is_refused(self) -> None:
        image = build_tiff(8, 8, bits=16)

        assert average_hash(image, ImageFormat.TIFF) == ""

    def test_an_unsupported_channel_count_is_refused(self) -> None:
        """CMYK. Four channels do not map onto the RGB luminance formula, and
        guessing would produce a hash that silently means something else."""
        image = build_tiff(8, 8, samples_per_pixel=4)

        assert average_hash(image, ImageFormat.TIFF) == ""

    @pytest.mark.parametrize("declared", [0, -1])
    def test_a_zero_or_negative_dimension_yields_no_hash(self, declared: int) -> None:
        image = build_tiff(8, 8, declared_width=declared & 0xFFFFFFFF)

        assert average_hash(image, ImageFormat.TIFF) == ""

    def test_a_truncated_file_never_raises(self) -> None:
        """Truncation is ordinary — a fetch cut short by a size limit produces
        exactly this — so it must be a reduced result, never an exception.

        Every prefix, not a sampled few: the interesting lengths are the ones
        that end mid-header or mid-directory, where an unchecked read would
        walk off the buffer.
        """
        full = build_tiff(16, 16)

        for length in range(len(full)):
            average_hash(full[:length], ImageFormat.TIFF)

    def test_a_file_cut_short_of_its_pixels_yields_no_hash(self) -> None:
        """Losing the header or the directory means nothing can be located.

        The last whole row is deliberately not asserted on: an 8x8 sample grid
        over a 16-row image never reads row 15, so dropping it changes no
        sampled cell. The bound that matters is the one below, where the
        sampled region itself is gone.
        """
        full = build_tiff(16, 16)
        pixel_start = len(full) - 16 * 16

        for length in (0, 4, 8, 20, pixel_start, pixel_start + 16):
            assert average_hash(full[:length], ImageFormat.TIFF) == ""

    def test_garbage_claiming_to_be_a_tiff_yields_no_hash(self) -> None:
        assert average_hash(b"II*\x00" + b"\xff" * 200, ImageFormat.TIFF) == ""
        assert average_hash(b"not a tiff at all", ImageFormat.TIFF) == ""


class TestFormatsWithoutReachablePixels:
    """Absent by design, not by failure — see the module docstring."""

    @pytest.mark.parametrize(
        "image_format",
        [ImageFormat.JPEG, ImageFormat.PNG, ImageFormat.GIF, ImageFormat.WEBP],
    )
    def test_compressed_formats_report_no_perceptual_hash(
        self, image_format: ImageFormat
    ) -> None:
        assert average_hash(b"\x00" * 500, image_format) == ""

    def test_the_content_hash_is_still_available(self) -> None:
        """One correlation is lost, not the file's identity."""
        assert len(content_hash(b"\x00" * 500)) == 64


class TestComparisonContract:
    """-1 and "" are the load-bearing return values here."""

    def test_an_unavailable_hash_never_reads_as_a_match(self) -> None:
        """Two images whose pixels could not be reached are not thereby the
        same image. This is the false-identity failure the platform treats as
        critical."""
        left = average_hash(b"\x00" * 500, ImageFormat.JPEG)
        right = average_hash(b"\x11" * 500, ImageFormat.PNG)

        assert left == right == ""
        assert hamming_distance(left, right) == -1
        assert not looks_like_same_image(left, right)
        assert perceptual_similarity(left, right) == 0.0

    def test_hashes_of_different_widths_are_uncomparable(self) -> None:
        assert hamming_distance("ff", "ffff") == -1

    def test_a_non_hex_hash_is_uncomparable_rather_than_raising(self) -> None:
        assert hamming_distance("zzzz", "ffff") == -1

    def test_distance_counts_bits_not_characters(self) -> None:
        # 0x1 ^ 0x0 is one bit; 0xf ^ 0x0 is four.
        assert hamming_distance("0001", "0000") == 1
        assert hamming_distance("000f", "0000") == 4

    def test_similarity_falls_as_distance_grows(self) -> None:
        near = perceptual_similarity("0001", "0000")
        far = perceptual_similarity("ffff", "0000")

        assert near > far
        assert far == 0.0

    def test_the_threshold_is_inclusive(self) -> None:
        """A pair exactly at the threshold is a match; one bit further is not."""
        at_threshold = "0" * 16
        differing = f"{(1 << SIMILARITY_THRESHOLD) - 1:016x}"
        beyond = f"{(1 << (SIMILARITY_THRESHOLD + 1)) - 1:016x}"

        assert hamming_distance(at_threshold, differing) == SIMILARITY_THRESHOLD
        assert looks_like_same_image(at_threshold, differing)
        assert not looks_like_same_image(at_threshold, beyond)


class TestHashShape:
    def test_the_hash_is_the_grid_width(self) -> None:
        """64 cells, one bit each, written as 16 hex characters."""
        digest = average_hash(build_tiff(16, 16), ImageFormat.TIFF)

        assert len(digest) == (HASH_GRID * HASH_GRID) // 4

    def test_a_flat_image_hashes_consistently(self) -> None:
        """Every cell equals the mean, so every bit sets. Not a useful hash —
        the module docstring says flat images correlate spuriously — but it
        must be stable rather than undefined."""

        def flat(row: int, column: int) -> int:
            return 128

        first = average_hash(build_tiff(8, 8, pattern=flat), ImageFormat.TIFF)
        second = average_hash(build_tiff(8, 8, pattern=flat), ImageFormat.TIFF)

        assert first == second != ""
