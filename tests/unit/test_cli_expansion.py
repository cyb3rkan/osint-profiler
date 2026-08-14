"""What the expansion plan must show an operator.

The pruned half is the one that catches mistakes. A plan showing only what it
chose to follow looks the same whether the judgement was good or whether it
discarded the one lead that mattered, so the reasons have to be visible and
countable.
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
    Relation,
    SourceReliability,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match content, not width."""
    return " ".join(output.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Expansion host"])
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", match.group(1), "--title", "Case"],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


@pytest.fixture
def seeded(investigation_id: str) -> str:
    """An investigation with a name and a handle to work from."""
    runner.invoke(
        app,
        ["seed", "add", "-i", investigation_id, "--type", "full_name", "--value", "Erkan Şahin"],
    )
    runner.invoke(
        app,
        ["seed", "add", "-i", investigation_id, "--type", "username", "--value", "erkanx"],
    )
    return investigation_id


def _add_website(investigation_id: str, database: Path) -> None:
    """Store a website the graph can produce a fetch lead from."""
    store = SQLiteStore(database)
    store.evidence.save(
        investigation_id,
        Evidence(
            id="ev-1",
            source_type="web",
            source_url="https://source.example",
            collector="web",
            data_type=EvidenceType.OBSERVATION,
            raw_value="site",
            normalized_value="site",
            confidence=Confidence(score=0.85),
            source_reliability=SourceReliability.HIGH,
        ),
    )
    for entity_id, name, kind in [
        ("e1", "Erkan Şahin", "person"),
        ("e2", "https://erkan.example", "website"),
    ]:
        store.entities.save(
            investigation_id,
            Entity(
                id=entity_id,
                entity_type=kind,
                name=name,
                confidence=Confidence(score=0.85),
                evidence_ids=["ev-1"],
            ),
        )
    store.relations.save(
        investigation_id,
        Relation(
            id="r1",
            source="e1",
            target="e2",
            relation_type="owns_website",
            confidence=Confidence(score=0.85),
            evidence_ids=["ev-1"],
        ),
    )


class TestPlan:
    def test_a_seeded_investigation_has_somewhere_to_go(
        self, seeded: str
    ) -> None:
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded])

        assert "erkanx" in flat(result.output)

    def test_a_website_in_the_graph_becomes_a_fetch_lead(
        self, seeded: str, isolated_database: Path
    ) -> None:
        _add_website(seeded, isolated_database)

        result = runner.invoke(app, ["expansion", "plan", "-i", seeded])

        assert "https://erkan.example" in flat(result.output)

    def test_an_empty_investigation_has_nowhere_to_go(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["expansion", "plan", "-i", investigation_id])

        assert "Nothing is worth following" in flat(result.output)

    def test_every_lead_is_accounted_for(self, seeded: str) -> None:
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded])

        assert "lead(s) considered" in flat(result.output)

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["expansion", "plan", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)


class TestPruning:
    def test_set_aside_leads_are_summarised_by_reason(self, seeded: str) -> None:
        """A count of discards is what lets an operator spot bad judgement."""
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded])

        assert "Set aside" in flat(result.output)

    def test_pruned_shows_them_with_their_grounds(self, seeded: str) -> None:
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded, "--pruned"])

        assert "Set aside" in flat(result.output)

    def test_reasons_read_as_prose_not_storage_keys(self, seeded: str) -> None:
        """An operator should not have to translate 'weak_identity_link'."""
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded, "--pruned"])

        assert "weak_identity_link" not in flat(result.output)

    def test_the_breakdown_survives_showing_the_table(self, seeded: str) -> None:
        """Counting reasons off a long table by hand is the work this saves."""
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded, "--pruned"])

        assert "Set aside:" in flat(result.output)

    def test_the_hint_is_dropped_once_the_table_is_shown(self, seeded: str) -> None:
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded, "--pruned"])

        assert "Use --pruned" not in flat(result.output)


class TestExplain:
    def test_the_full_arithmetic_is_available_for_one_lead(
        self, seeded: str
    ) -> None:
        result = runner.invoke(
            app, ["expansion", "plan", "-i", seeded, "--explain", "erkanx"]
        )

        output = flat(result.output)
        assert "identity relevance" in output
        assert "cost" in output

    def test_an_unknown_target_fails_clearly(self, seeded: str) -> None:
        result = runner.invoke(
            app, ["expansion", "plan", "-i", seeded, "--explain", "nothing"]
        )

        assert result.exit_code == 1
        assert "No lead for" in flat(result.output)


class TestEngineWiring:
    def test_the_plan_comes_from_the_graph_and_the_gaps(
        self, seeded: str, isolated_database: Path
    ) -> None:
        from osint_profiler.cli.expansion import _build

        _add_website(seeded, isolated_database)
        plan = _build(seeded)

        targets = {item.lead.target for item in plan.expand + plan.pruned}
        # From the graph.
        assert "https://erkan.example" in targets
        # From the gaps — a search aimed at an area with nothing in it.
        assert any("Erkan Şahin" in target for target in targets)

    def test_the_subject_comes_from_the_seed_not_the_title(
        self, seeded: str
    ) -> None:
        """Searching for whatever the operator called the case helps nobody."""
        from osint_profiler.cli.expansion import _build

        plan = _build(seeded)

        targets = " ".join(item.lead.target for item in plan.expand + plan.pruned)
        assert "Case" not in targets

    def test_internal_node_ids_never_reach_the_operator(
        self, seeded: str
    ) -> None:
        result = runner.invoke(app, ["expansion", "plan", "-i", seeded, "--pruned"])

        output = flat(result.output)
        assert "::" not in output
        assert not re.search(r"\bn-[0-9a-f]{8,}", output)
