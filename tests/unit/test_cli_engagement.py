"""CLI tests for engagement commands.

Each test points the CLI at a throwaway database so no state leaks between
runs or into the developer's working directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the CLI at a temporary SQLite file."""
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")


class TestEngagementCreate:
    def test_creates_self_assessment(self) -> None:
        result = runner.invoke(
            app,
            ["engagement", "create", "--name", "My footprint"],
        )
        assert result.exit_code == 0
        assert "Created engagement" in result.output
        assert "self_assessment" in result.output

    def test_red_team_without_authorization_is_rejected(self) -> None:
        result = runner.invoke(
            app,
            ["engagement", "create", "--name", "RT", "--type", "authorized_red_team"],
        )
        assert result.exit_code == 1
        assert "authorization_reference" in result.output

    def test_red_team_with_authorization_succeeds(self) -> None:
        result = runner.invoke(
            app,
            [
                "engagement",
                "create",
                "--name",
                "RT",
                "--type",
                "authorized_red_team",
                "--authorization",
                "SOW-2026-014",
            ],
        )
        assert result.exit_code == 0
        assert "SOW-2026-014" in result.output

    def test_scope_is_recorded(self) -> None:
        result = runner.invoke(
            app,
            [
                "engagement",
                "create",
                "--name",
                "Scoped",
                "--type",
                "synthetic_lab",
                "--scope",
                "example.com",
                "--scope",
                "example.org",
            ],
        )
        assert result.exit_code == 0
        assert "example.com" in result.output
        assert "example.org" in result.output

    def test_empty_name_is_rejected(self) -> None:
        result = runner.invoke(app, ["engagement", "create", "--name", "   "])
        assert result.exit_code == 1


class TestEngagementList:
    def test_empty_listing_is_reported(self) -> None:
        result = runner.invoke(app, ["engagement", "list"])
        assert result.exit_code == 0
        assert "No engagements yet" in result.output

    def test_created_engagement_appears_in_listing(self) -> None:
        runner.invoke(app, ["engagement", "create", "--name", "Listed one"])
        result = runner.invoke(app, ["engagement", "list"])
        assert result.exit_code == 0
        assert "Listed one" in result.output

    def test_red_team_authorization_is_visible_in_listing(self) -> None:
        """Authorization must survive the write/read cycle, not just creation."""
        runner.invoke(
            app,
            [
                "engagement",
                "create",
                "--name",
                "RT",
                "--type",
                "authorized_red_team",
                "--authorization",
                "SOW-2026-014",
            ],
        )
        result = runner.invoke(app, ["engagement", "list"])
        assert result.exit_code == 0
        assert "SOW-2026-014" in result.output
