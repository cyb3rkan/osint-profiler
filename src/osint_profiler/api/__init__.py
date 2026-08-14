"""HTTP adapter over the core engine (§56).

The same rule that governs `cli/`: this package parses requests and renders
responses. It holds no investigation logic. Anything it appears to decide is
either a call into `core/` or an HTTP concern — a status code, a content type,
a pagination window.

The test for whether a change belongs here: if deleting `api/` and `cli/`
would lose the behaviour, the behaviour is in the wrong place.
"""

from osint_profiler.api.app import create_app

__all__ = ["create_app"]
