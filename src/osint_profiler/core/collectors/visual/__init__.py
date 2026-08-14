"""Image collection: reading supplied images into evidence."""

from __future__ import annotations

from osint_profiler.core.collectors.visual.collector import (
    MAX_IMAGES_BY_DEPTH,
    ImageCandidate,
    ImagePathError,
    ImageReading,
    VisualCollector,
    resolve_local_image,
)

__all__ = [
    "MAX_IMAGES_BY_DEPTH",
    "ImageCandidate",
    "ImagePathError",
    "ImageReading",
    "VisualCollector",
    "resolve_local_image",
]
