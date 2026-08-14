"""Unit tests for CLI entry point."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from osint_profiler import __version__
from osint_profiler.cli.main import app

runner = CliRunner()


class TestCLIVersion:
    """Verify --version flag works correctly."""

    def test_version_flag_long(self) -> None:
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_version_flag_short(self) -> None:
        result = runner.invoke(app, ["-V"])
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_no_args_shows_help(self) -> None:
        result = runner.invoke(app, [])
        assert result.exit_code == 2
        assert "OSINT Profiler" in result.output or "Usage" in result.output


class TestCLIStatus:
    """Verify the status command reports real configuration, not placeholder data."""

    @pytest.fixture(autouse=True)
    def no_ambient_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A developer's real key must not change what these tests see."""
        monkeypatch.delenv("BRAVE_API_KEY", raising=False)

    def test_status_reports_configured_defaults(self) -> None:
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "strict_local" in result.output
        assert "standard" in result.output

    def test_status_marks_unconfigured_providers(self) -> None:
        """BYOK: with no keys supplied, providers must read as unconfigured."""
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "not configured" in result.output

    def test_status_does_not_fabricate_findings(self) -> None:
        """`status` reports configuration, never results.

        It runs no investigation, so any finding count on this screen would be
        invented — and a fabricated score is worse here than anywhere else,
        because it is the first thing an operator sees.
        """
        result = runner.invoke(app, ["status"])
        assert "94/100" not in result.output
        assert "Confirmed facts" not in result.output

    def test_status_says_findings_are_evidence_only_without_a_model(self) -> None:
        """BYOK: no key is the normal state, and the run still works.

        Says what an operator gets rather than only what is missing — a run
        with no model reports what was collected, and that must not read like
        a run whose model found nothing.
        """
        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "evidence only" in " ".join(result.output.split())

    def test_status_does_not_claim_an_unavailable_ai_provider_is_ready(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Naming a provider in config must not make it read as enabled."""
        monkeypatch.setenv("OSINT_AI_PROVIDER", "openai")

        result = runner.invoke(app, ["status"])
        flat = " ".join(result.output.split())

        assert result.exit_code == 0
        assert "ready" not in flat.split("Search provider")[0]

    def test_status_names_the_missing_ai_requirement(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A key without its SDK is a fixable state; say which half is absent."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

        result = runner.invoke(app, ["status"])
        flat = " ".join(result.output.split())

        assert result.exit_code == 0
        # Either the SDK is absent and status says so, or it is installed and
        # the provider reads as ready. Both are correct; silence is not.
        assert "package is not installed" in flat or "anthropic" in flat

    def test_status_reports_a_ready_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "test-key")

        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "brave" in result.output
        assert "ready" in result.output

    def test_status_flags_a_provider_missing_its_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Named in config but keyless must not read as enabled."""
        monkeypatch.setenv("OSINT_SEARCH_PROVIDER", "brave")

        result = runner.invoke(app, ["status"])

        assert result.exit_code == 0
        assert "no API key" in result.output
