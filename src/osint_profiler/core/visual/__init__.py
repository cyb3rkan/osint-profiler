"""Visual intelligence — what can be learned from an image locally.

This layer reads images without decoding them. Everything it reports comes
from container structure: the file's signature, its dimension headers, and the
EXIF block a camera or phone wrote into it. That is a deliberate boundary,
explained in `inspect.py`.

What is here is the foundation only: validation, hashing, dimensions, metadata
and the OCR seam. Turning any of it into evidence, and reading meaning out of
what an image depicts, belong to the layers above.
"""

from __future__ import annotations

from osint_profiler.core.visual.hashing import (
    average_hash,
    hamming_distance,
    perceptual_similarity,
)
from osint_profiler.core.visual.inspect import (
    MAX_IMAGE_BYTES,
    ImageError,
    ImageFormat,
    ImageMetadata,
    ImageTooLargeError,
    InspectedImage,
    detect_format,
    inspect_image,
)
from osint_profiler.core.visual.ocr import (
    NullOcrEngine,
    OcrEngine,
    OcrResult,
    OcrTextBlock,
    OcrUnavailableError,
)

__all__ = [
    "MAX_IMAGE_BYTES",
    "ImageError",
    "ImageFormat",
    "ImageMetadata",
    "ImageTooLargeError",
    "InspectedImage",
    "NullOcrEngine",
    "OcrEngine",
    "OcrResult",
    "OcrTextBlock",
    "OcrUnavailableError",
    "average_hash",
    "detect_format",
    "hamming_distance",
    "inspect_image",
    "perceptual_similarity",
]
