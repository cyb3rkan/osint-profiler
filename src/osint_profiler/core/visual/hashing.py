"""Two ways to ask whether two images are the same.

They answer different questions, and an investigation needs both.

**Content hash** is SHA-256 over the file's bytes. It answers "is this the
same file?" — exact, cheap, and useless the moment anyone re-saves the image.
It is what deduplicates a document fetched twice.

**Perceptual hash** answers "is this the same photograph?" — the question that
actually matters in OSINT, because the interesting case is a profile picture
that appears on four platforms at four different sizes, re-encoded by each
one. That correlation is the finding; byte equality would never see it.

The perceptual hash here is an average hash: reduce the image to a small grid
of brightness values, and set one bit per cell for whether that cell is
brighter than the mean. Rescaling and re-encoding barely move those bits;
different photographs move a lot of them.

Two limitations, stated because a hash that overpromises produces false
identity matches, and this platform treats those as critical failures:

* **Average hash is not robust to rotation or cropping.** A mirrored or
  heavily cropped copy will not match. It finds re-encodes and resizes, which
  is the common case, not every possible derivative.
* **A small hash distance is corroboration, not proof.** Flat images — a
  white logo on white, a solid-colour banner — produce similar hashes across
  genuinely unrelated files. `perceptual_similarity` reports a distance; what
  it means is for a scoring layer that also knows what else agrees.

Sampling brightness needs pixels, and this platform does not decode images
(see `inspect.py` for why). So sampling is done only for the formats whose
pixel data can be reached with bounded, allocation-free arithmetic — BMP and
uncompressed grayscale/RGB TIFF. For JPEG, PNG, WebP and GIF, reaching the
pixels means running an entropy decoder over hostile input, and the answer is
that the perceptual hash is simply unavailable. An absent hash costs one
correlation; a decoder in this path costs the process.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence

from osint_profiler.core.visual.inspect import ImageFormat

#: Grid the image is reduced to. 8x8 gives a 64-bit hash — the size the
#: technique is normally used at, and enough that unrelated photographs
#: reliably differ by far more than the match threshold.
HASH_GRID = 8

#: Bits that may differ before two images stop being "probably the same".
#: Six of sixty-four: loose enough to survive re-encoding, tight enough that
#: unrelated photographs do not land inside it.
SIMILARITY_THRESHOLD = 6

#: Largest pixel area sampled. Sampling reads scattered bytes rather than
#: whole rows, so cost is fixed at 64 reads; this refuses a header whose
#: declared size would make the arithmetic meaningless.
MAX_SAMPLE_PIXELS = 400_000_000


def content_hash(content: bytes) -> str:
    """SHA-256 of a file's bytes, as hex.

    Identity of the file itself. Used for deduplication, and as the stable
    reference an evidence record points at.
    """
    return hashlib.sha256(content).hexdigest()


def average_hash(content: bytes, image_format: ImageFormat) -> str:
    """Perceptual hash of an image, or an empty string if unavailable.

    Empty rather than an exception: a missing perceptual hash means one
    correlation cannot be attempted, which is a reduced result, not a failed
    one. Callers check for emptiness.
    """
    samples = _sample_brightness(content, image_format)
    if samples is None:
        return ""
    return _bits_to_hex(samples)


def hamming_distance(left: str, right: str) -> int:
    """How many bits differ between two hex hashes.

    Returns -1 when the two cannot be compared — a missing hash, or hashes of
    different widths. Not 0, which would read as "identical", and not an
    exception, since an uncomparable pair is an ordinary outcome here.
    """
    if not left or not right or len(left) != len(right):
        return -1
    try:
        return bin(int(left, 16) ^ int(right, 16)).count("1")
    except ValueError:
        return -1


def perceptual_similarity(left: str, right: str) -> float:
    """Similarity of two perceptual hashes, from 0.0 to 1.0.

    Returns 0.0 when they cannot be compared. This is a raw signal: a scoring
    layer decides what it is worth alongside everything else that agrees.
    """
    distance = hamming_distance(left, right)
    if distance < 0:
        return 0.0
    bits = len(left) * 4
    return round(1.0 - (distance / bits), 4) if bits else 0.0


def looks_like_same_image(left: str, right: str) -> bool:
    """Whether two hashes are close enough to be the same photograph.

    Corroboration, never identity on its own — see this module's docstring.
    """
    distance = hamming_distance(left, right)
    return 0 <= distance <= SIMILARITY_THRESHOLD


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _bits_to_hex(samples: Sequence[float]) -> str:
    """Reduce brightness samples to a hex hash, one bit per cell."""
    if not samples:
        return ""

    mean = sum(samples) / len(samples)
    bits = 0
    for index, value in enumerate(samples):
        if value >= mean:
            bits |= 1 << index

    width = (len(samples) + 3) // 4
    return f"{bits:0{width}x}"


def _sample_brightness(
    content: bytes, image_format: ImageFormat
) -> list[float] | None:
    """Sample an 8x8 grid of brightness values, or None if pixels are unreachable.

    Only formats whose pixel data is directly addressable are sampled. For the
    compressed formats this returns None by design: see the module docstring.
    """
    if image_format is ImageFormat.BMP:
        return _sample_bmp(content)
    if image_format is ImageFormat.TIFF:
        return _sample_tiff(content)
    return None


def _sample_bmp(content: bytes) -> list[float] | None:
    """Sample a 24- or 32-bit uncompressed BMP.

    Reads 64 individual pixels at computed offsets. Nothing proportional to
    the image is allocated — a 20000x20000 BMP costs the same 64 reads as a
    thumbnail, and one whose header lies about its size simply fails a bounds
    check and yields None.
    """
    if len(content) < 54:
        return None

    try:
        pixel_offset = struct.unpack("<I", content[10:14])[0]
        width, raw_height = struct.unpack("<ii", content[18:26])
        bits_per_pixel = struct.unpack("<H", content[28:30])[0]
        compression = struct.unpack("<I", content[30:34])[0]
    except struct.error:
        return None

    if compression != 0 or bits_per_pixel not in (24, 32):
        return None

    height = abs(raw_height)
    if width <= 0 or height <= 0 or width * height > MAX_SAMPLE_PIXELS:
        return None

    bytes_per_pixel = bits_per_pixel // 8
    # BMP rows are padded to a four-byte boundary.
    row_stride = ((width * bytes_per_pixel + 3) // 4) * 4
    bottom_up = raw_height > 0

    samples: list[float] = []
    for row in range(HASH_GRID):
        for column in range(HASH_GRID):
            x = min((column * width) // HASH_GRID, width - 1)
            y = min((row * height) // HASH_GRID, height - 1)
            source_row = (height - 1 - y) if bottom_up else y

            start = pixel_offset + source_row * row_stride + x * bytes_per_pixel
            if start + 3 > len(content):
                return None

            blue, green, red = content[start], content[start + 1], content[start + 2]
            samples.append(_luminance(red, green, blue))

    return samples


def _sample_tiff(content: bytes) -> list[float] | None:
    """Sample an uncompressed, strip-organized TIFF.

    Only the plain case is handled: no compression, one sample per pixel or
    three, eight bits each, and a single strip. Anything else — LZW, tiled
    layout, unusual bit depths — returns None rather than being decoded.
    """
    from osint_profiler.core.visual.inspect import _tiff_header

    header = _tiff_header(memoryview(content), 0)
    if header is None:
        return None

    big_endian, offset = header
    view = memoryview(content)

    # Tags beyond the allow-list in inspect.py, needed only here.
    entries = _read_tiff_layout(view, offset, big_endian=big_endian)
    if entries is None:
        return None

    width, height, bits, samples_per_pixel, compression, strip_offset = entries

    if compression != 1 or bits != 8 or samples_per_pixel not in (1, 3):
        return None
    if width <= 0 or height <= 0 or width * height > MAX_SAMPLE_PIXELS:
        return None

    row_stride = width * samples_per_pixel

    result: list[float] = []
    for row in range(HASH_GRID):
        for column in range(HASH_GRID):
            x = min((column * width) // HASH_GRID, width - 1)
            y = min((row * height) // HASH_GRID, height - 1)

            start = strip_offset + y * row_stride + x * samples_per_pixel
            if start + samples_per_pixel > len(content):
                return None

            if samples_per_pixel == 1:
                result.append(float(content[start]))
            else:
                result.append(
                    _luminance(content[start], content[start + 1], content[start + 2])
                )

    return result


def _read_tiff_layout(
    view: memoryview, offset: int, *, big_endian: bool
) -> tuple[int, int, int, int, int, int] | None:
    """Read the layout tags a TIFF needs before its pixels can be located."""
    prefix = ">" if big_endian else "<"

    if offset + 2 > len(view):
        return None

    try:
        count = struct.unpack(prefix + "H", view[offset : offset + 2])[0]
    except struct.error:
        return None

    wanted = {0x0100, 0x0101, 0x0102, 0x0103, 0x0111, 0x0115}
    values: dict[int, int] = {}

    cursor = offset + 2
    for _ in range(min(count, 512)):
        if cursor + 12 > len(view):
            break
        try:
            tag, value_type, _ = struct.unpack(prefix + "HHI", view[cursor : cursor + 8])
        except struct.error:
            return None

        if tag in wanted and tag not in values:
            if value_type == 3:  # SHORT, inline
                values[tag] = int(struct.unpack(prefix + "H", view[cursor + 8 : cursor + 10])[0])
            elif value_type == 4:  # LONG, inline
                values[tag] = int(struct.unpack(prefix + "I", view[cursor + 8 : cursor + 12])[0])

        cursor += 12

    if not {0x0100, 0x0101, 0x0111}.issubset(values):
        return None

    return (
        values[0x0100],
        values[0x0101],
        values.get(0x0102, 8),
        values.get(0x0115, 1),
        values.get(0x0103, 1),
        values[0x0111],
    )


def _luminance(red: int, green: int, blue: int) -> float:
    """Perceived brightness of one pixel (ITU-R BT.601).

    Weighted rather than a flat average because the eye is far more sensitive
    to green, and an unweighted mean would let a colour shift move bits that a
    viewer would call the same image.
    """
    return 0.299 * red + 0.587 * green + 0.114 * blue
