"""CLI tests for the investigation tree (§48).

The tree exists so an operator can vouch for a route. These check that what it
shows them is complete enough to vouch for: nothing quietly omitted, nothing
truncated without saying so, and the parts that spoil the shape printed anyway.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.models import (
    Confidence,
    Entity,
    Evidence,
    EvidenceType,
    SourceReliability,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()


def flat(text: str) -> str:
    """Rich wraps at the terminal width; joins make assertions readable."""
    return " ".join(text.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Tree host"])
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", match.group(1), "--title", "Case"],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


def _add_seed(investigation_id: str, value: str, seed_type: str) -> None:
    result = runner.invoke(
        app,
        ["seed", "add", "-i", investigation_id, "--type", seed_type, "--value", value],
    )
    assert result.exit_code == 0, result.output


def _add_evidence(
    investigation_id: str,
    database: Path,
    *,
    collector: str = "username",
    identifier: str = "ev-1",
    value: str = "handle: someone",
    reliability: SourceReliability = SourceReliability.MEDIUM,
) -> None:
    SQLiteStore(database).evidence.save(
        investigation_id,
        Evidence(
            id=identifier,
            source_type=collector,
            source_url=f"https://{collector}.test/someone",
            collector=collector,
            data_type=EvidenceType.OBSERVATION,
            raw_value=value,
            normalized_value=value,
            confidence=Confidence(score=0.7),
            source_reliability=reliability,
        ),
    )


def _add_entity(
    investigation_id: str, database: Path, *, evidence_ids: list[str]
) -> None:
    SQLiteStore(database).entities.save(
        investigation_id,
        Entity(
            id="e1",
            entity_type="person",
            name="Erkan Şahin",
            confidence=Confidence(score=0.8),
            evidence_ids=evidence_ids,
        ),
    )


class TestTree:
    def test_an_unknown_investigation_is_refused(self) -> None:
        result = runner.invoke(app, ["tree", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_an_investigation_with_no_seeds_says_it_has_no_route(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["tree", "-i", investigation_id])

        output = flat(result.output)
        assert "no route to show" in output
        assert "nothing was supplied" in output

    def test_the_chain_is_rendered_from_seed_to_entity(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_seed(investigation_id, "someone", "username")
        _add_evidence(investigation_id, isolated_database)
        _add_entity(investigation_id, isolated_database, evidence_ids=["ev-1"])

        result = runner.invoke(app, ["tree", "-i", investigation_id])

        output = flat(result.output)
        assert "someone" in output
        assert "username" in output
        assert "handle: someone" in output
        assert "Erkan Şahin" in output

    def test_unattributed_evidence_is_printed_rather_than_omitted(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The section a route diagram most wants to leave out."""
        _add_seed(investigation_id, "someone", "username")
        _add_evidence(
            investigation_id, isolated_database, collector="domain", identifier="ev-9"
        )

        result = runner.invoke(app, ["tree", "-i", investigation_id])

        output = flat(result.output)
        assert "Not traceable to a seed" in output
        assert "domain: 1 observation(s)" in output
        assert "only their path is unknown" in output

    def test_a_barren_seed_is_named(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """Nothing found and nothing asked are different facts."""
        _add_seed(investigation_id, "photo.jpg", "image")
        _add_evidence(investigation_id, isolated_database, collector="username")

        result = runner.invoke(app, ["tree", "-i", investigation_id])

        output = flat(result.output)
        assert "Nothing acted on: photo.jpg" in output
        assert "no collector in this investigation could start" in output

    def test_the_caveat_is_always_printed(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_seed(investigation_id, "someone", "username")
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(app, ["tree", "-i", investigation_id])

        assert "not that it was right" in flat(result.output)

    def test_a_low_reliability_step_is_marked_on_the_route(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_seed(investigation_id, "someone", "username")
        _add_evidence(
            investigation_id,
            isolated_database,
            reliability=SourceReliability.LOW,
        )

        result = runner.invoke(app, ["tree", "-i", investigation_id])

        assert "low-reliability source" in flat(result.output)

    def test_the_summary_counts_seeds_and_steps(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_seed(investigation_id, "someone", "username")
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(app, ["tree", "-i", investigation_id])

        assert "1 seed(s)" in flat(result.output)
        assert "step(s)" in flat(result.output)


class TestDepthLimit:
    def test_a_truncated_branch_says_how_much_it_hides(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """A tree that stops silently looks like one that reached the end."""
        _add_seed(investigation_id, "someone", "username")
        _add_evidence(investigation_id, isolated_database)
        _add_entity(investigation_id, isolated_database, evidence_ids=["ev-1"])

        result = runner.invoke(
            app, ["tree", "-i", investigation_id, "--max-depth", "1"]
        )

        output = flat(result.output)
        assert "more step(s) below" in output
        assert "Erkan Şahin" not in output

    def test_no_limit_shows_everything(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_seed(investigation_id, "someone", "username")
        _add_evidence(investigation_id, isolated_database)
        _add_entity(investigation_id, isolated_database, evidence_ids=["ev-1"])

        result = runner.invoke(app, ["tree", "-i", investigation_id])

        output = flat(result.output)
        assert "Erkan Şahin" in output
        assert "more step(s) below" not in output

    def test_a_negative_depth_is_refused(self, investigation_id: str) -> None:
        result = runner.invoke(
            app, ["tree", "-i", investigation_id, "--max-depth", "-1"]
        )

        assert result.exit_code != 0
