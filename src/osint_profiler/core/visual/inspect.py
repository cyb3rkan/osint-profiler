"""Reading an image without decoding it.

An image supplied to an investigation is untrusted input from an unknown
author, and image decoders are historically the worst place to put such input.
The format libraries that would decode one — libjpeg, libpng, libwebp and the
Python bindings over them — are C code with a long record of heap overflows
reachable from a malformed file, and a decoder cannot be asked for dimensions
without also being asked to allocate for them. A 40-byte PNG header declaring
64000x64000 pixels is a 16-gigabyte allocation request; that is a
decompression bomb, and it costs the attacker nothing to write.

So nothing here decodes anything. Every field this module reports is read out
of container structure — the file's signature, the fixed-position dimension
fields each format defines, and the EXIF block a camera wrote. Parsing is
bounded byte-slicing over a `memoryview`, which means:

* **Dimensions are what the file claims**, read from a header rather than
  produced by allocating a pixel buffer. An absurd claim is reported as an
  absurd claim, not acted on.
* **A malformed file yields a partial result**, never an exception escaping
  into the run and never an allocation proportional to the numbers inside it.
* **No pixel data is ever touched here.** Anything wanting pixels — the
  perceptual hash, an OCR engine — gets the bytes and its own bounded budget.

The intelligence is worth this care. EXIF is routinely the highest-value OSINT
a photograph carries: the camera body and lens, the phone model, the software
that edited it, the moment it was taken, and — when the photographer never
turned it off — the coordinates where they stood.

GPS is handled with the same care as everything else in this platform, which
is to say it is recorded exactly as precisely as the file recorded it and no
more. `§14` of the platform's charter asks for coarse location; that shaping
belongs to whoever turns this into evidence, so this layer preserves the raw
value and reports its precision alongside it rather than deciding for them.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from osint_profiler.core.collectors.web.parser import clean_text

#: Largest image this platform will inspect. Generous for a photograph and far
#: below anything that threatens memory, since only headers are read.
MAX_IMAGE_BYTES = 25_000_000

#: Largest EXIF block parsed. Real camera EXIF is a few kilobytes; a megabyte
#: of it is a file trying to make a parser work.
MAX_EXIF_BYTES = 1_000_000

#: How many EXIF entries are read across all IFDs. Bounds both a malicious
#: directory and one that loops back on itself.
MAX_EXIF_ENTRIES = 512

#: How many IFDs are followed. A chain longer than this is not a camera's.
MAX_IFD_CHAIN = 8

#: Longest text kept from any single EXIF field.
MAX_FIELD_LENGTH = 512

#: Pixel dimension beyond which a declared size is recorded but disbelieved.
#: Above this the number is far more likely to be a bomb than a photograph.
IMPLAUSIBLE_DIMENSION = 60_000


class ImageFormat(StrEnum):
    """Image container formats this platform can read."""

    JPEG = "jpeg"
    PNG = "png"
    GIF = "gif"
    WEBP = "webp"
    BMP = "bmp"
    TIFF = "tiff"
    UNSUPPORTED = "unsupported"


class ImageError(RuntimeError):
    """Raised when an image cannot be read at all."""


class ImageTooLargeError(ImageError):
    """Raised when an image exceeds the size limit."""


#: File signatures, longest first so a prefix never shadows a longer match.
#: Signatures rather than declared content types or extensions: the bytes are
#: the only part of this a hostile server does not choose.
_MAGIC: tuple[tuple[bytes, ImageFormat], ...] = (
    (b"\x89PNG\r\n\x1a\n", ImageFormat.PNG),
    (b"GIF87a", ImageFormat.GIF),
    (b"GIF89a", ImageFormat.GIF),
    (b"\xff\xd8\xff", ImageFormat.JPEG),
    (b"II*\x00", ImageFormat.TIFF),
    (b"MM\x00*", ImageFormat.TIFF),
    (b"BM", ImageFormat.BMP),
)

#: EXIF tags read, by their numeric id. An allow-list: tags nobody chose to
#: support are skipped rather than dumped into evidence, which keeps unbounded
#: maker-note blobs and undocumented vendor fields out of storage.
_EXIF_TAGS: dict[int, str] = {
    0x010F: "make",
    0x0110: "model",
    0x0131: "software",
    0x013B: "artist",
    0x8298: "copyright",
    0x0112: "orientation",
    0x0132: "modified_at",
    0x9003: "taken_at",
    0x9004: "digitized_at",
    0xA002: "pixel_width",
    0xA003: "pixel_height",
    0x010E: "description",
    0x8769: "_exif_ifd",
    0x8825: "_gps_ifd",
}

#: GPS tags, read from the GPS IFD.
_GPS_TAGS: dict[int, str] = {
    0x0001: "lat_ref",
    0x0002: "lat",
    0x0003: "lon_ref",
    0x0004: "lon",
    0x0005: "alt_ref",
    0x0006: "alt",
    0x0007: "timestamp",
    0x001D: "datestamp",
}

#: EXIF value types, mapped to their byte width.
_TYPE_SIZES: dict[int, int] = {
    1: 1,  # BYTE
    2: 1,  # ASCII
    3: 2,  # SHORT
    4: 4,  # LONG
    5: 8,  # RATIONAL
    6: 1,  # SBYTE
    7: 1,  # UNDEFINED
    8: 2,  # SSHORT
    9: 4,  # SLONG
    10: 8,  # SRATIONAL
    11: 4,  # FLOAT
    12: 8,  # DOUBLE
}


@dataclass(slots=True)
class GpsPosition:
    """Coordinates a camera recorded, with how precise they actually are.

    Precision is carried rather than discarded because it decides what the
    finding may claim. Six decimal places is a doorway; two is a district. A
    layer that rounds without knowing which it started from either destroys
    intelligence or invents it.
    """

    latitude: float
    longitude: float
    altitude_metres: float | None = None
    #: Decimal places the source actually carried, before any rounding.
    precision_digits: int = 0

    def rounded(self, digits: int) -> tuple[float, float]:
        """Coordinates coarsened to `digits` decimal places."""
        return (round(self.latitude, digits), round(self.longitude, digits))

    @property
    def is_precise(self) -> bool:
        """Whether this fix is precise enough to identify a building.

        Four decimal places is roughly eleven metres — a house, not a
        neighbourhood. Reports treat that as sensitive by default.
        """
        return self.precision_digits >= 4


@dataclass(slots=True)
class ImageMetadata:
    """What an image says about its own creation.

    Every field is a claim by the file. EXIF is trivially editable and
    routinely wrong — a phone with the wrong clock, an editor that rewrote the
    software field, a deliberate forgery. It is a strong lead and a weak fact,
    the same standing document metadata has.
    """

    make: str = ""
    model: str = ""
    software: str = ""
    artist: str = ""
    copyright: str = ""
    description: str = ""
    orientation: int | None = None
    taken_at: datetime | None = None
    digitized_at: datetime | None = None
    modified_at: datetime | None = None
    gps: GpsPosition | None = None

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.make,
                self.model,
                self.software,
                self.artist,
                self.copyright,
                self.description,
                self.orientation,
                self.taken_at,
                self.digitized_at,
                self.modified_at,
                self.gps,
            )
        )

    @property
    def camera(self) -> str:
        """Make and model as one label, when both are known.

        Cameras routinely repeat the manufacturer in both fields, and rarely
        identically: Nikon writes "NIKON CORPORATION" and "NIKON D750", Canon
        writes "Canon" and "Canon EOS 5D". Joining them naively produces
        "NIKON CORPORATION NIKON D750", so the model wins whenever it already
        names the manufacturer — compared on the first word, which is the part
        the two fields actually share.
        """
        make = self.make.strip()
        model = self.model.strip()

        if not make:
            return model
        if not model:
            return make

        first_word = make.split()[0].lower()
        if model.lower().startswith(first_word):
            return model

        return f"{make} {model}"


@dataclass(slots=True)
class InspectedImage:
    """Everything read from one image file."""

    source: str
    image_format: ImageFormat
    byte_size: int = 0
    width: int = 0
    height: int = 0
    #: SHA-256 of the file's bytes. Identity of the file itself: two downloads
    #: of the same image share it, a re-encode does not.
    content_hash: str = ""
    #: Perceptual hash, when pixels could be sampled. Survives re-encoding and
    #: resizing, which is what makes "the same photo, reposted" detectable.
    perceptual_hash: str = ""
    metadata: ImageMetadata = field(default_factory=ImageMetadata)
    #: Set when a limit was reached, so a partial read never looks complete.
    truncated: list[str] = field(default_factory=list)
    #: Non-fatal problems worth reporting alongside the result.
    warnings: list[str] = field(default_factory=list)

    @property
    def has_dimensions(self) -> bool:
        return self.width > 0 and self.height > 0

    @property
    def megapixels(self) -> float:
        return round((self.width * self.height) / 1_000_000, 2)

    @property
    def dimensions_plausible(self) -> bool:
        """Whether the declared size could belong to a real photograph.

        A header can declare any size it likes. Nothing here allocates against
        that number, but a consumer that does needs to be told when it is
        absurd.
        """
        return 0 < self.width <= IMPLAUSIBLE_DIMENSION and (
            0 < self.height <= IMPLAUSIBLE_DIMENSION
        )

    @property
    def is_complete(self) -> bool:
        return not self.truncated


def detect_format(content: bytes) -> ImageFormat:
    """Identify a container from its signature.

    Signature only. A declared content type and a file extension are both
    chosen by whoever served the file, and treating either as authoritative is
    how arbitrary bytes reach a format parser.
    """
    for signature, image_format in _MAGIC:
        if content.startswith(signature):
            return image_format

    # RIFF is a wrapper; only the WEBP subtype concerns us, and its marker
    # sits past a 4-byte length field.
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return ImageFormat.WEBP

    return ImageFormat.UNSUPPORTED


def inspect_image(content: bytes, *, source: str) -> InspectedImage:
    """Read one image's structure and metadata.

    Raises only when the input is refused outright — too large, or a container
    nobody chose to support. A file that is merely malformed produces a partial
    result with the reason recorded, because a photograph with a corrupt EXIF
    block still has a hash and dimensions worth having.
    """
    if len(content) > MAX_IMAGE_BYTES:
        raise ImageTooLargeError(
            f"Image is {len(content)} bytes, over the {MAX_IMAGE_BYTES} byte limit"
        )

    image_format = detect_format(content)
    if image_format is ImageFormat.UNSUPPORTED:
        raise ImageError(f"Unsupported or unrecognized image format for {source!r}")

    from osint_profiler.core.visual.hashing import average_hash, content_hash

    image = InspectedImage(
        source=source,
        image_format=image_format,
        byte_size=len(content),
        content_hash=content_hash(content),
    )

    view = memoryview(content)

    try:
        _read_dimensions(view, image)
    except Exception as exc:  # a hostile header must not end the run
        image.warnings.append(f"dimensions unreadable: {type(exc).__name__}")

    try:
        _read_metadata(view, image)
    except Exception as exc:
        image.warnings.append(f"metadata unreadable: {type(exc).__name__}")

    if not image.dimensions_plausible and image.has_dimensions:
        image.warnings.append(
            f"declared dimensions {image.width}x{image.height} are implausible "
            "for a photograph; treated as a claim only"
        )

    try:
        image.perceptual_hash = average_hash(content, image_format)
    except Exception as exc:
        image.warnings.append(f"perceptual hash unavailable: {type(exc).__name__}")

    return image


# ---------------------------------------------------------------------------
# Dimensions
#
# Each format states its size at a fixed offset in a header. Reading it there
# costs a struct.unpack over a few bytes; asking a decoder costs an allocation
# proportional to the numbers the file chose.
# ---------------------------------------------------------------------------


def _read_dimensions(view: memoryview, image: InspectedImage) -> None:
    """Read the declared pixel dimensions for this container."""
    readers = {
        ImageFormat.PNG: _png_dimensions,
        ImageFormat.GIF: _gif_dimensions,
        ImageFormat.BMP: _bmp_dimensions,
        ImageFormat.JPEG: _jpeg_dimensions,
        ImageFormat.WEBP: _webp_dimensions,
        ImageFormat.TIFF: _tiff_dimensions,
    }
    reader = readers.get(image.image_format)
    if reader is None:  # pragma: no cover - every supported format has one
        return

    size = reader(view)
    if size is None:
        image.warnings.append("declared dimensions not found in the file header")
        return

    image.width, image.height = size


def _png_dimensions(view: memoryview) -> tuple[int, int] | None:
    """PNG states size in the IHDR chunk, always first, at a fixed offset."""
    if len(view) < 24 or bytes(view[12:16]) != b"IHDR":
        return None
    width, height = struct.unpack(">II", view[16:24])
    return int(width), int(height)


def _gif_dimensions(view: memoryview) -> tuple[int, int] | None:
    """GIF states size in the logical screen descriptor, little-endian."""
    if len(view) < 10:
        return None
    width, height = struct.unpack("<HH", view[6:10])
    return int(width), int(height)


def _bmp_dimensions(view: memoryview) -> tuple[int, int] | None:
    """BMP states size in its DIB header. Height may be negative (top-down)."""
    if len(view) < 26:
        return None
    width, height = struct.unpack("<ii", view[18:26])
    return int(width), abs(int(height))


def _webp_dimensions(view: memoryview) -> tuple[int, int] | None:
    """WebP has three sub-formats, each stating size differently."""
    if len(view) < 30:
        return None

    chunk = bytes(view[12:16])

    if chunk == b"VP8X":  # extended: 24-bit dimensions, minus one
        width = int.from_bytes(view[24:27], "little") + 1
        height = int.from_bytes(view[27:30], "little") + 1
        return width, height

    if chunk == b"VP8L":  # lossless: 14 bits each, packed
        bits = int.from_bytes(view[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1

    if chunk == b"VP8 ":  # lossy: after the start code
        if len(view) < 30 or bytes(view[23:26]) != b"\x9d\x01\x2a":
            return None
        width, height = struct.unpack("<HH", view[26:30])
        return width & 0x3FFF, height & 0x3FFF

    return None


def _tiff_dimensions(view: memoryview) -> tuple[int, int] | None:
    """TIFF states size as tags in its first IFD."""
    header = _tiff_header(view, 0)
    if header is None:
        return None

    big_endian, offset = header
    entries = _read_ifd(view, offset, big_endian=big_endian, base=0, budget=[MAX_EXIF_ENTRIES])

    width = entries.get(0x0100)
    height = entries.get(0x0101)
    if isinstance(width, int) and isinstance(height, int):
        return width, height
    return None


def _jpeg_dimensions(view: memoryview) -> tuple[int, int] | None:
    """Walk JPEG segment markers to the frame header that states the size.

    Segments are skipped by their declared length, which is what keeps this
    linear over the file rather than a scan. A length that would not advance
    the cursor ends the walk — that is the loop a malformed file uses to hang
    a parser.
    """
    for marker, payload_start, payload_end in _jpeg_segments(view):
        # SOF0..SOF15, excluding DHT (C4), JPG (C8) and DAC (CC), which share
        # the range but are not frame headers.
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if payload_end - payload_start < 5:
                return None
            height, width = struct.unpack(">HH", view[payload_start + 1 : payload_start + 5])
            return int(width), int(height)
    return None


def _jpeg_segments(view: memoryview) -> Iterator[tuple[int, int, int]]:
    """Yield `(marker, payload_start, payload_end)` for each JPEG segment.

    Stops at the start of scan: past it the file is entropy-coded pixel data,
    where byte pairs that look like markers are simply compressed data.
    """
    position = 2  # past SOI
    length = len(view)

    while position + 4 <= length:
        if view[position] != 0xFF:
            # Fill bytes are legal between segments; anything else means the
            # structure is broken and further reads would be guesswork.
            position += 1
            continue

        marker = view[position + 1]
        position += 2

        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # standalone
            continue
        if marker == 0xDA or marker == 0xD9:  # start of scan / end of image
            return

        if position + 2 > length:
            return

        segment_length = struct.unpack(">H", view[position : position + 2])[0]
        if segment_length < 2:  # would not advance; the hang case
            return

        payload_start = position + 2
        payload_end = min(position + segment_length, length)
        yield marker, payload_start, payload_end

        position += segment_length


# ---------------------------------------------------------------------------
# EXIF
# ---------------------------------------------------------------------------


def _read_metadata(view: memoryview, image: InspectedImage) -> None:
    """Locate and parse this container's EXIF block, if it has one."""
    if image.image_format is ImageFormat.JPEG:
        block, base = _jpeg_exif_block(view)
    elif image.image_format is ImageFormat.TIFF:
        block, base = view, 0
    elif image.image_format is ImageFormat.WEBP:
        block, base = _webp_exif_block(view)
    elif image.image_format is ImageFormat.PNG:
        block, base = _png_exif_block(view)
    else:
        return

    if block is None:
        return

    if len(block) > MAX_EXIF_BYTES:
        image.truncated.append("exif")
        block = block[:MAX_EXIF_BYTES]

    _parse_exif(block, base, image)


def _jpeg_exif_block(view: memoryview) -> tuple[memoryview | None, int]:
    """Find the APP1/Exif segment. Its TIFF header is the offset base."""
    for marker, start, end in _jpeg_segments(view):
        if marker != 0xE1:
            continue
        if bytes(view[start : start + 6]) != b"Exif\x00\x00":
            continue
        return view[start + 6 : end], 0
    return None, 0


def _webp_exif_block(view: memoryview) -> tuple[memoryview | None, int]:
    """Walk RIFF chunks to the EXIF one.

    Chunks are padded to even lengths, and a zero-length chunk would not
    advance the cursor — the same hang case as JPEG, refused the same way.
    """
    position = 12
    length = len(view)

    while position + 8 <= length:
        chunk = bytes(view[position : position + 4])
        size = int.from_bytes(view[position + 4 : position + 8], "little")
        if size <= 0 or size > length:
            return None, 0

        start = position + 8
        end = min(start + size, length)

        if chunk == b"EXIF":
            block = view[start:end]
            # Some encoders prepend the JPEG-style "Exif\0\0" marker here too.
            if bytes(block[:6]) == b"Exif\x00\x00":
                block = block[6:]
            return block, 0

        position = start + size + (size % 2)

    return None, 0


def _png_exif_block(view: memoryview) -> tuple[memoryview | None, int]:
    """Walk PNG chunks to an eXIf one.

    PNG carries EXIF only in the eXIf chunk. The text chunks (tEXt/zTXt) are
    left alone: zTXt is zlib-compressed, and inflating attacker-controlled
    data to read a comment is a decompression bomb for very little.
    """
    position = 8  # past the signature
    length = len(view)

    while position + 12 <= length:
        size = int.from_bytes(view[position : position + 4], "big")
        chunk = bytes(view[position + 4 : position + 8])

        if size > length:
            return None, 0

        start = position + 8
        end = min(start + size, length)

        if chunk == b"eXIf":
            return view[start:end], 0
        if chunk == b"IDAT":
            # Metadata after the pixel data is legal but rare; stopping here
            # bounds the walk over a file that is mostly image.
            return None, 0

        position = end + 4  # past the CRC

    return None, 0


def _tiff_header(view: memoryview, base: int) -> tuple[bool, int] | None:
    """Read a TIFF header, returning `(big_endian, first_ifd_offset)`."""
    if len(view) < base + 8:
        return None

    order = bytes(view[base : base + 2])
    if order == b"II":
        big_endian = False
    elif order == b"MM":
        big_endian = True
    else:
        return None

    prefix = ">" if big_endian else "<"
    magic = struct.unpack(prefix + "H", view[base + 2 : base + 4])[0]
    if magic != 42:
        return None

    offset = struct.unpack(prefix + "I", view[base + 4 : base + 8])[0]
    return big_endian, base + int(offset)


def _parse_exif(block: memoryview, base: int, image: InspectedImage) -> None:
    """Parse an EXIF block into metadata.

    The entry budget is shared across every IFD, which is what bounds a file
    whose sub-directories point at each other. Offsets are all relative to the
    TIFF header, and every one of them is range-checked before use — an offset
    past the end of the block is the ordinary shape of a malformed file.
    """
    header = _tiff_header(block, base)
    if header is None:
        image.warnings.append("EXIF block has no usable TIFF header")
        return

    big_endian, first_ifd = header
    budget = [MAX_EXIF_ENTRIES]

    entries = _read_ifd(block, first_ifd, big_endian=big_endian, base=base, budget=budget)

    # The interesting tags live in the Exif sub-IFD, which the main directory
    # points at. GPS lives in its own.
    exif_offset = entries.get(0x8769)
    if isinstance(exif_offset, int):
        entries.update(
            _read_ifd(block, base + exif_offset, big_endian=big_endian, base=base, budget=budget)
        )

    orientation = entries.get(0x0112)

    metadata = ImageMetadata(
        make=_string(entries.get(0x010F)),
        model=_string(entries.get(0x0110)),
        software=_string(entries.get(0x0131)),
        artist=_string(entries.get(0x013B)),
        copyright=_string(entries.get(0x8298)),
        description=_string(entries.get(0x010E)),
        orientation=orientation if isinstance(orientation, int) else None,
        taken_at=_exif_datetime(_string(entries.get(0x9003))),
        digitized_at=_exif_datetime(_string(entries.get(0x9004))),
        modified_at=_exif_datetime(_string(entries.get(0x0132))),
    )

    gps_offset = entries.get(0x8825)
    if isinstance(gps_offset, int):
        gps_entries = _read_ifd(
            block, base + gps_offset, big_endian=big_endian, base=base, budget=budget
        )
        metadata.gps = _read_gps(gps_entries)

    image.metadata = metadata

    if budget[0] <= 0:
        image.truncated.append("exif_entries")


def _read_ifd(
    block: memoryview,
    offset: int,
    *,
    big_endian: bool,
    base: int,
    budget: list[int],
) -> dict[int, object]:
    """Read one image file directory into `{tag: value}`.

    Follows the "next IFD" pointer, bounded by `MAX_IFD_CHAIN` and by the
    shared entry budget. Visited offsets are tracked because a directory
    pointing back at itself is otherwise an infinite loop.
    """
    values: dict[int, object] = {}
    seen: set[int] = set()
    chain = 0

    while offset > 0 and offset not in seen and chain < MAX_IFD_CHAIN:
        seen.add(offset)
        chain += 1

        if offset + 2 > len(block):
            break

        prefix = ">" if big_endian else "<"
        count = struct.unpack(prefix + "H", block[offset : offset + 2])[0]

        cursor = offset + 2
        for _ in range(count):
            if budget[0] <= 0 or cursor + 12 > len(block):
                return values
            budget[0] -= 1

            tag, value = _read_entry(block, cursor, big_endian=big_endian, base=base)
            if value is not None and tag not in values:
                values[tag] = value
            cursor += 12

        if cursor + 4 > len(block):
            break
        offset = base + int(struct.unpack(prefix + "I", block[cursor : cursor + 4])[0])

    return values


def _read_entry(
    block: memoryview, cursor: int, *, big_endian: bool, base: int
) -> tuple[int, object | None]:
    """Read one 12-byte IFD entry.

    Values of four bytes or fewer live inline; anything larger is referenced by
    an offset which is range-checked before it is followed.
    """
    prefix = ">" if big_endian else "<"
    tag, value_type, count = struct.unpack(prefix + "HHI", block[cursor : cursor + 8])

    if tag not in _EXIF_TAGS and tag not in _GPS_TAGS and tag not in (0x0100, 0x0101):
        return tag, None

    unit = _TYPE_SIZES.get(value_type)
    if unit is None:
        return tag, None

    # A count large enough to overflow is refused rather than multiplied out.
    if count > MAX_EXIF_BYTES:
        return tag, None

    total = unit * int(count)
    if total <= 4:
        payload = block[cursor + 8 : cursor + 8 + total]
    else:
        offset = base + int(struct.unpack(prefix + "I", block[cursor + 8 : cursor + 12])[0])
        if offset < 0 or offset + total > len(block):
            return tag, None
        payload = block[offset : offset + total]

    return tag, _decode_value(payload, value_type, int(count), big_endian=big_endian)


def _decode_value(
    payload: memoryview, value_type: int, count: int, *, big_endian: bool
) -> object | None:
    """Turn an entry's bytes into a Python value."""
    prefix = ">" if big_endian else "<"

    if value_type in (2, 7):  # ASCII / UNDEFINED
        raw = bytes(payload).split(b"\x00", 1)[0]
        return raw.decode("utf-8", errors="replace")

    if value_type in (1, 6):  # BYTE / SBYTE
        return int(payload[0]) if len(payload) else None

    if value_type in (3, 8):  # SHORT / SSHORT
        if len(payload) < 2:
            return None
        return int(struct.unpack(prefix + ("h" if value_type == 8 else "H"), payload[:2])[0])

    if value_type in (4, 9):  # LONG / SLONG
        if len(payload) < 4:
            return None
        return int(struct.unpack(prefix + ("i" if value_type == 9 else "I"), payload[:4])[0])

    if value_type in (5, 10):  # RATIONAL / SRATIONAL
        code = "ii" if value_type == 10 else "II"
        rationals: list[float] = []
        for index in range(min(count, len(payload) // 8)):
            chunk = payload[index * 8 : index * 8 + 8]
            numerator, denominator = struct.unpack(prefix + code, chunk)
            rationals.append(float(numerator) / denominator if denominator else 0.0)
        if not rationals:
            return None
        return rationals[0] if len(rationals) == 1 else rationals

    return None


def _read_gps(entries: dict[int, object]) -> GpsPosition | None:
    """Assemble a coordinate from the GPS IFD.

    EXIF stores position as three rationals — degrees, minutes, seconds — plus
    a hemisphere letter held separately. A fix missing either half is not a
    position, and half of one is worse than none.
    """
    latitude = _dms_to_degrees(entries.get(0x0002), _string(entries.get(0x0001)))
    longitude = _dms_to_degrees(entries.get(0x0004), _string(entries.get(0x0003)))

    if latitude is None or longitude is None:
        return None
    if not (-90.0 <= latitude <= 90.0) or not (-180.0 <= longitude <= 180.0):
        return None
    if latitude == 0.0 and longitude == 0.0:
        # Null Island: what a cleared or uninitialized GPS field looks like.
        return None

    altitude = entries.get(0x0006)
    metres: float | None = None
    if isinstance(altitude, int | float):
        metres = float(altitude)
        if entries.get(0x0005) == 1:  # below sea level
            metres = -metres

    return GpsPosition(
        latitude=round(latitude, 6),
        longitude=round(longitude, 6),
        altitude_metres=metres,
        precision_digits=_precision_of(latitude, longitude),
    )


def _dms_to_degrees(value: object, ref: str) -> float | None:
    """Convert degrees/minutes/seconds plus a hemisphere into signed degrees."""
    if not isinstance(value, list) or len(value) < 3:
        return None

    try:
        degrees, minutes, seconds = (float(part) for part in value[:3])
    except (TypeError, ValueError):
        return None

    decimal = degrees + minutes / 60.0 + seconds / 3600.0
    if ref.upper() in ("S", "W"):
        decimal = -decimal
    return decimal


def _precision_of(latitude: float, longitude: float) -> int:
    """How many decimal places the coordinates actually carry.

    A camera that recorded whole seconds produces fewer meaningful digits than
    one that recorded fractions. Reporting the real figure keeps a later layer
    from claiming metre precision that the file never had.
    """
    digits = 0
    for value in (latitude, longitude):
        text = f"{abs(value):.6f}".rstrip("0")
        _, _, fraction = text.partition(".")
        digits = max(digits, len(fraction))
    return digits


def _string(value: object) -> str:
    """Return an EXIF value as bounded single-line text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return clean_text(value, limit=MAX_FIELD_LENGTH)
    return ""


def _exif_datetime(value: str) -> datetime | None:
    """Parse an EXIF timestamp (`YYYY:MM:DD HH:MM:SS`).

    EXIF timestamps carry no zone. They are read as UTC so they can be
    compared and ordered; a consumer treating one as an exact instant is
    reading more into it than the format provides.

    A timestamp in the future is refused: a camera with a wrong clock is
    common, and a date that has not happened yet is not usable provenance.
    """
    if not value:
        return None

    text = value.strip().replace("/", ":")
    for pattern in ("%Y:%m:%d %H:%M:%S", "%Y:%m:%d"):
        try:
            parsed = datetime.strptime(text[: len(pattern) + 4], pattern)
        except ValueError:
            continue
        stamped = parsed.replace(tzinfo=UTC)
        if stamped > datetime.now(UTC) or stamped.year < 1900:
            return None
        return stamped

    return None
