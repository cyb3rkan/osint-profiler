"""Unit tests for the OSINT Profiler package bootstrap."""

from __future__ import annotations

from osint_profiler import __app_name__, __version__


class TestPackageMetadata:
    """Verify package-level constants are set correctly."""

    def test_version_is_string(self) -> None:
        assert isinstance(__version__, str)

    def test_version_is_semver(self) -> None:
        parts = __version__.split(".")
        assert len(parts) == 3, f"Expected semver (x.y.z), got {__version__}"
        for part in parts:
            assert part.isdigit(), f"Non-numeric semver component: {part}"

    def test_app_name(self) -> None:
        assert __app_name__ == "osint-profiler"

    def test_version_value(self) -> None:
        assert __version__ == "0.1.0"
