"""Unit tests for CLI entry point."""

from __future__ import annotations

import pytest
from rich.table import Table
from typer.testing import CliRunner

from osint_profiler import __version__
from osint_profiler.cli._context import make_console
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

    @pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "GROQ_API_KEY"])
    def test_status_says_when_the_privacy_mode_is_what_refuses(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """A key is set and nothing runs: the reason has to be on this screen."""
        monkeypatch.setenv(name, "test-key")
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "strict_local")

        flat = " ".join(runner.invoke(app, ["status"]).output.split())

        assert "strict_local refuses cloud models" in flat
        assert "OSINT_PRIVACY_MODE=cloud_assisted" in flat

    def test_status_reports_a_ready_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")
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


class TestConsolesSurviveBeingPiped:
    """Found at the §55 gate (§54's walkthrough, run through `| head`).

    On Windows, Rich reports `legacy_windows=True` from the OS version alone
    and renders through the Win32 console API — SetConsoleTextAttribute and
    direct handle writes. Against a pipe those calls are meaningless, and they
    raised `OSError: [Errno 22]` as a full traceback, printing the
    installation's own source paths onto a terminal that may be shared.

    What remains after the fix is Rich's documented broken-pipe exit, which is
    not ours to change. What must not come back is the traceback.
    """

    def test_a_non_tty_console_avoids_the_legacy_renderer(self) -> None:
        console = make_console()

        # Under pytest, stdout is captured and is not a terminal.
        assert console.legacy_windows is False

    def test_the_stderr_console_is_built_the_same_way(self) -> None:
        console = make_console(stderr=True)

        assert console.legacy_windows is False
        assert console.stderr is True

    def test_a_table_renders_to_a_non_tty_without_raising(self) -> None:
        """The operation that crashed: a table, wide enough to buffer."""
        console = make_console()
        table = Table("Field", "Value")
        for index in range(60):
            table.add_row(f"row{index}", "x" * 40)

        console.print(table)  # must not raise
