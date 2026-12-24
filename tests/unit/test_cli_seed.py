"""CLI tests for seed commands."""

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
    """An investigation inside a real engagement, ready for seeds."""
    result = runner.invoke(app, ["engagement", "create", "--name", "Seed host"])
    engagement_id = re.search(r"Created engagement\s+(\S+)", result.output)
    assert engagement_id

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", engagement_id.group(1), "--title", "Case"],
    )
    match = re.search(r"Created investigation\s+(\S+)", created.output)
    assert match, created.output
    return match.group(1)


def _add(investigation_id: str, seed_type: str, value: str) -> object:
    return runner.invoke(
        app,
        ["seed", "add", "--investigation", investigation_id, "--type", seed_type, "--value", value],
    )


class TestSeedAdd:
    def test_adds_and_normalizes(self, investigation_id: str) -> None:
        result = _add(investigation_id, "username", "  ERKAN  ")
        assert result.exit_code == 0
        assert "erkan" in result.output
        assert "Normalized" in result.output

    def test_seed_persists_to_the_investigation(self, investigation_id: str) -> None:
        _add(investigation_id, "city", "Elazığ")
        listed = runner.invoke(app, ["seed", "list", "--investigation", investigation_id])
        assert "Elazığ" in listed.output

    def test_turkish_name_is_cased_correctly(self, investigation_id: str) -> None:
        result = _add(investigation_id, "full_name", "ERKAN ŞAHİN")
        assert result.exit_code == 0
        assert "Erkan Şahin" in result.output

    @pytest.mark.parametrize(
        ("seed_type", "value"),
        [
            ("website", "javascript:alert(1)"),
            ("website", "file:///etc/passwd"),
            ("email", "not-an-email"),
            ("domain", "not a domain!!"),
            ("username", "../../etc/passwd"),
        ],
    )
    def test_malformed_values_are_rejected(
        self, investigation_id: str, seed_type: str, value: str
    ) -> None:
        result = _add(investigation_id, seed_type, value)
        assert result.exit_code == 1
        assert "Seed rejected" in result.output

    def test_a_placeholder_is_refused_and_not_stored(self, investigation_id: str) -> None:
        result = _add(investigation_id, "city", "<şehrin>")
        listed = runner.invoke(app, ["seed", "list", "--investigation", investigation_id])

        assert result.exit_code == 1
        assert "'<şehrin>' still contains a placeholder" in " ".join(result.output.split())
        assert "No seeds yet" in listed.output

    def test_duplicate_is_rejected(self, investigation_id: str) -> None:
        _add(investigation_id, "username", "erkan")
        result = _add(investigation_id, "username", "ERKAN")

        assert result.exit_code == 1
        assert "already supplied" in result.output

    def test_unknown_investigation_is_rejected(self) -> None:
        result = _add("nope", "username", "erkan")
        assert result.exit_code == 1
        assert "No investigation" in result.output

    def test_seeds_are_frozen_after_identity_confirmed(self, investigation_id: str) -> None:
        """The lifecycle, not the CLI, decides when seeds close."""
        # Seeds strong enough to pass the intelligence gate.
        _add(investigation_id, "username", "erkansahin")
        _add(investigation_id, "public_social_profile", "https://github.com/erkansahin")
        _add(investigation_id, "domain", "erkansahin.example")

        for state in ("seed_resolution", "identity_resolution", "identity_confirmed"):
            moved = runner.invoke(
                app, ["investigation", "transition", investigation_id, "--to", state]
            )
            assert moved.exit_code == 0, moved.output

        result = _add(investigation_id, "username", "late")
        assert result.exit_code == 1
        assert "frozen" in result.output


class TestSeedList:
    def test_empty_listing(self, investigation_id: str) -> None:
        result = runner.invoke(app, ["seed", "list", "--investigation", investigation_id])
        assert result.exit_code == 0
        assert "No seeds yet" in result.output

    def test_filter_by_type(self, investigation_id: str) -> None:
        _add(investigation_id, "username", "erkan")
        _add(investigation_id, "city", "Elazığ")

        result = runner.invoke(
            app,
            ["seed", "list", "--investigation", investigation_id, "--type", "city"],
        )
        assert "Elazığ" in result.output
        assert "erkan" not in result.output

    def test_counts_are_reported(self, investigation_id: str) -> None:
        _add(investigation_id, "username", "erkan")
        _add(investigation_id, "city", "Elazığ")

        result = runner.invoke(app, ["seed", "list", "--investigation", investigation_id])
        assert "2 seed(s)" in result.output


class TestSeedRemove:
    def test_removes_seed(self, investigation_id: str) -> None:
        _add(investigation_id, "username", "erkan")

        # Read the ID from storage rather than parsing a wrapped Rich table.
        from osint_profiler.cli._context import open_store

        investigation = open_store().get_investigation(investigation_id)
        assert investigation is not None
        seed_id = investigation.seeds[0].id

        result = runner.invoke(
            app, ["seed", "remove", "--investigation", investigation_id, seed_id]
        )
        assert result.exit_code == 0

        after = runner.invoke(app, ["seed", "list", "--investigation", investigation_id])
        assert "No seeds yet" in after.output

    def test_unknown_seed_is_reported(self, investigation_id: str) -> None:
        result = runner.invoke(
            app, ["seed", "remove", "--investigation", investigation_id, "nope"]
        )
        assert result.exit_code == 1
        assert "No seed with ID" in result.output
