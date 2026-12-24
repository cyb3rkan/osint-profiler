"""CLI tests for the intelligence gate command."""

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


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Gate host"])
    engagement_id = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert engagement_id

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", engagement_id.group(1), "--title", "Case"],
    )
    match = re.search(r"Created investigation\s+(\S+)", created.output)
    assert match, created.output
    return match.group(1)


def _add(investigation_id: str, seed_type: str, value: str) -> None:
    result = runner.invoke(
        app,
        ["seed", "add", "--investigation", investigation_id, "--type", seed_type, "--value", value],
    )
    assert result.exit_code == 0, result.output


class TestGateCheck:
    def test_no_seeds_reports_locked(self, investigation_id: str) -> None:
        result = runner.invoke(app, ["gate", "check", "--investigation", investigation_id])

        assert result.exit_code == 2
        assert "INSUFFICIENT_SEED" in result.output
        assert "LOCKED" in result.output

    def test_weak_seeds_stay_locked(self, investigation_id: str) -> None:
        _add(investigation_id, "full_name", "Mehmet Yılmaz")
        _add(investigation_id, "city", "İstanbul")

        result = runner.invoke(app, ["gate", "check", "--investigation", investigation_id])

        assert result.exit_code == 2
        assert "LOCKED" in result.output

    def test_strong_seeds_open_the_gate(self, investigation_id: str) -> None:
        _add(investigation_id, "full_name", "Erkan Şahin")
        _add(investigation_id, "username", "erkansahin")
        _add(investigation_id, "public_social_profile", "https://github.com/erkansahin")

        result = runner.invoke(app, ["gate", "check", "--investigation", investigation_id])

        assert result.exit_code == 2, "a handle and a name are not two independent seeds"
        assert "corroborates no one" in " ".join(result.output.split())

        _add(investigation_id, "email", "erkan@example.org")
        result = runner.invoke(app, ["gate", "check", "--investigation", investigation_id])

        assert result.exit_code == 0
        assert "STRONG" in result.output
        assert "AVAILABLE" in result.output

    def test_reasons_are_shown(self, investigation_id: str) -> None:
        """An operator has to be able to argue with the verdict."""
        _add(investigation_id, "full_name", "Mehmet Yılmaz")

        result = runner.invoke(app, ["gate", "check", "--investigation", investigation_id])

        assert "Why" in result.output
        assert "full name, which other people can share" in " ".join(result.output.split())

    def test_missing_seeds_are_suggested(self, investigation_id: str) -> None:
        _add(investigation_id, "full_name", "Mehmet Yılmaz")

        result = runner.invoke(app, ["gate", "check", "--investigation", investigation_id])

        assert "Would help most" in result.output
        assert "username" in result.output

    def test_unknown_investigation_exits_nonzero(self) -> None:
        result = runner.invoke(app, ["gate", "check", "--investigation", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in result.output


class TestGateBlocksIdentityConfirmation:
    """The gate is a hard stop in the lifecycle, not just a report."""

    def test_weak_seeds_block_the_transition(self, investigation_id: str) -> None:
        _add(investigation_id, "full_name", "Mehmet Yılmaz")

        for state in ("seed_resolution", "identity_resolution"):
            runner.invoke(app, ["investigation", "transition", investigation_id, "--to", state])

        result = runner.invoke(
            app, ["investigation", "transition", investigation_id, "--to", "identity_confirmed"]
        )

        assert result.exit_code == 1
        # Rich wraps at terminal width, so compare on collapsed whitespace.
        assert "below the threshold" in " ".join(result.output.split())

    def test_strong_seeds_allow_the_transition(self, investigation_id: str) -> None:
        _add(investigation_id, "username", "erkansahin")
        _add(investigation_id, "public_social_profile", "https://github.com/erkansahin")
        _add(investigation_id, "domain", "erkansahin.example")

        for state in ("seed_resolution", "identity_resolution", "identity_confirmed"):
            result = runner.invoke(
                app, ["investigation", "transition", investigation_id, "--to", state]
            )
            assert result.exit_code == 0, result.output
