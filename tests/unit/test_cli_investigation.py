"""CLI tests for investigation commands."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{tmp_path / 'cli.db'}")


def _create_engagement() -> str:
    """Create an engagement and return its ID."""
    result = runner.invoke(app, ["engagement", "create", "--name", "Host engagement"])
    assert result.exit_code == 0
    match = re.search(r"Created engagement\s+(\S+)", result.output)
    assert match, result.output
    return match.group(1)


def _create_investigation(engagement_id: str, title: str = "Case") -> str:
    result = runner.invoke(
        app,
        ["investigation", "create", "--engagement", engagement_id, "--title", title],
    )
    assert result.exit_code == 0, result.output
    match = re.search(r"Created investigation\s+(\S+)", result.output)
    assert match, result.output
    return match.group(1)


class TestInvestigationCreate:
    def test_creates_inside_existing_engagement(self) -> None:
        engagement_id = _create_engagement()
        result = runner.invoke(
            app,
            ["investigation", "create", "--engagement", engagement_id, "--title", "Case A"],
        )
        assert result.exit_code == 0
        assert "Created investigation" in result.output
        assert "created" in result.output

    def test_unknown_engagement_is_rejected(self) -> None:
        """An investigation must not exist outside an authorized engagement."""
        result = runner.invoke(
            app,
            ["investigation", "create", "--engagement", "eng-ghost", "--title", "Ghost"],
        )
        assert result.exit_code == 1
        assert "Unknown engagement" in result.output

    def test_depth_is_recorded(self) -> None:
        engagement_id = _create_engagement()
        result = runner.invoke(
            app,
            [
                "investigation",
                "create",
                "--engagement",
                engagement_id,
                "--title",
                "Deep case",
                "--depth",
                "deep",
            ],
        )
        assert result.exit_code == 0
        assert "deep" in result.output


class TestInvestigationStatus:
    def test_reports_state_for_known_investigation(self) -> None:
        engagement_id = _create_engagement()
        investigation_id = _create_investigation(engagement_id)

        result = runner.invoke(app, ["investigation", "status", investigation_id])
        assert result.exit_code == 0
        assert "created" in result.output
        assert "No transitions recorded yet" in result.output

    def test_missing_investigation_exits_nonzero(self) -> None:
        result = runner.invoke(app, ["investigation", "status", "nope"])
        assert result.exit_code == 1
        assert "No investigation" in result.output


class TestInvestigationTransition:
    def test_legal_transition_is_persisted(self) -> None:
        engagement_id = _create_engagement()
        investigation_id = _create_investigation(engagement_id)

        result = runner.invoke(
            app,
            ["investigation", "transition", investigation_id, "--to", "seed_resolution"],
        )
        assert result.exit_code == 0

        status = runner.invoke(app, ["investigation", "status", investigation_id])
        assert "seed_resolution" in status.output

    def test_illegal_transition_is_refused(self) -> None:
        engagement_id = _create_engagement()
        investigation_id = _create_investigation(engagement_id)

        result = runner.invoke(
            app,
            ["investigation", "transition", investigation_id, "--to", "completed"],
        )
        assert result.exit_code == 1
        assert "Illegal transition" in result.output

    def test_history_is_visible_after_transition(self) -> None:
        engagement_id = _create_engagement()
        investigation_id = _create_investigation(engagement_id)

        runner.invoke(
            app,
            [
                "investigation",
                "transition",
                investigation_id,
                "--to",
                "seed_resolution",
                "--reason",
                "seeds ready",
            ],
        )
        result = runner.invoke(app, ["investigation", "status", investigation_id])
        assert result.exit_code == 0
        assert "seeds ready" in result.output


class TestInvestigationList:
    def test_empty_listing(self) -> None:
        result = runner.invoke(app, ["investigation", "list"])
        assert result.exit_code == 0
        assert "No investigations found" in result.output

    def test_created_investigation_is_listed(self) -> None:
        engagement_id = _create_engagement()
        _create_investigation(engagement_id, title="Listed case")

        result = runner.invoke(app, ["investigation", "list"])
        assert result.exit_code == 0
        assert "Listed case" in result.output

    def test_filter_by_engagement(self) -> None:
        engagement_id = _create_engagement()
        _create_investigation(engagement_id, title="Mine")

        result = runner.invoke(app, ["investigation", "list", "--engagement", engagement_id])
        assert result.exit_code == 0
        assert "Mine" in result.output

        other = runner.invoke(app, ["investigation", "list", "--engagement", "eng-other"])
        assert "No investigations found" in other.output
