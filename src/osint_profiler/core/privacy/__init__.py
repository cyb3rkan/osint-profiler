"""Where the subject's data goes, and how to make it go away (§6, §52)."""

from osint_profiler.core.privacy.disclosure import (
    Destination,
    Disclosure,
    DisclosureReport,
    describe_disclosures,
)
from osint_profiler.core.privacy.erasure import ErasureResult, erase_investigation

__all__ = [
    "Destination",
    "Disclosure",
    "DisclosureReport",
    "ErasureResult",
    "describe_disclosures",
    "erase_investigation",
]
