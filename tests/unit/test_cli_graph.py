"""CLI tests for graph inspection.

The point of these commands is that a graph can be interrogated. The tests
that matter are the ones checking an operator can get from a node to the
evidence behind its relations.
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
    Seed,
    SeedType,
    SourceReliability,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match on content, not width."""
    return " ".join(output.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Graph host"])
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        [
            "investigation",
            "create",
            "--engagement",
            match.group(1),
            "--title",
            "Case",
        ],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


@pytest.fixture
def populated(investigation_id: str, isolated_database: Path) -> tuple[str, str]:
    """A seeded person, two things they are related to, one source behind both.

    Deliberately single-sourced: the audit's most useful warning is the one
    about a graph that looks broad and leans on one site, and it needs more
    than a single relation to be worth issuing.
    """
    store = SQLiteStore(isolated_database)

    investigation = store.investigations.get(investigation_id)
    assert investigation is not None
    investigation.seeds.append(
        Seed(id="s1", seed_type=SeedType.FULL_NAME, value="Erkan Şahin")
    )
    store.investigations.save(investigation)

    store.evidence.save(
        investigation_id,
        Evidence(
            id="ev-1",
            source_type="github",
            source_url="https://github.com/erkan",
            collector="github",
            data_type=EvidenceType.PROFILE,
            raw_value="erkan.example",
            normalized_value="erkan.example",
            confidence=Confidence(score=0.8),
            source_reliability=SourceReliability.MEDIUM,
        ),
    )

    person = Entity(
        id="e1",
        entity_type="person",
        name="Erkan Şahin",
        confidence=Confidence(score=0.8),
        evidence_ids=["ev-1"],
    )
    domain = Entity(
        id="e2",
        entity_type="domain",
        name="erkan.example",
        confidence=Confidence(score=0.7),
        evidence_ids=["ev-1"],
    )
    university = Entity(
        id="e3",
        entity_type="organization",
        name="Example University",
        confidence=Confidence(score=0.6),
        evidence_ids=["ev-1"],
    )
    store.entities.save(investigation_id, person)
    store.entities.save(investigation_id, domain)
    store.entities.save(investigation_id, university)

    for relation_id, target, kind in [
        ("r1", "e2", "owns_domain"),
        ("r2", "e3", "claims_education"),
    ]:
        store.relations.save(
            investigation_id,
            Relation(
                id=relation_id,
                source="e1",
                target=target,
                relation_type=kind,
                confidence=Confidence(score=0.75),
                evidence_ids=["ev-1"],
            ),
        )

    return investigation_id, "Erkan Şahin"


class TestSummary:
    def test_reports_node_and_relation_counts(self, populated: tuple[str, str]) -> None:
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "summary", "-i", investigation_id])

        assert result.exit_code == 0
        assert "Nodes" in flat(result.output)
        assert "Relations" in flat(result.output)

    def test_breaks_nodes_down_by_type(self, populated: tuple[str, str]) -> None:
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "summary", "-i", investigation_id])

        assert "domain" in flat(result.output)
        assert "person" in flat(result.output)

    def test_states_that_the_graph_is_not_established_fact(
        self, populated: tuple[str, str]
    ) -> None:
        """An operator must not read a claims_* relation as verified."""
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "summary", "-i", investigation_id])

        assert "not a record of established fact" in flat(result.output)

    def test_reports_unverified_relations(self, populated: tuple[str, str]) -> None:
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "summary", "-i", investigation_id])

        assert "Unverified relations" in flat(result.output)

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["graph", "summary", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_an_empty_investigation_summarizes_without_error(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["graph", "summary", "-i", investigation_id])

        assert result.exit_code == 0


class TestEntity:
    def _node_id(self, label: str) -> str:
        """Derive the id the same way the graph does.

        Deterministic, which is the point: an id computed here has to be the
        one the CLI produces on a fresh rebuild, or the commands would not
        compose for an operator either.
        """
        from osint_profiler.core.graph.model import NodeType, node_id_for

        return node_id_for(NodeType.PERSON, label)

    def test_an_id_survives_between_commands(
        self, populated: tuple[str, str]
    ) -> None:
        """The graph is rebuilt per command; a node must keep its identity."""
        investigation_id, label = populated

        first = runner.invoke(app, ["graph", "summary", "-i", investigation_id])
        second = runner.invoke(
            app, ["graph", "entity", self._node_id(label), "-i", investigation_id]
        )

        assert first.exit_code == 0
        assert second.exit_code == 0

    def test_describes_a_node_and_its_relations(
        self, populated: tuple[str, str]
    ) -> None:
        investigation_id, label = populated
        node_id = self._node_id(label)

        result = runner.invoke(
            app, ["graph", "entity", node_id, "-i", investigation_id]
        )

        assert result.exit_code == 0
        assert "owns_domain" in flat(result.output)
        assert "erkan.example" in flat(result.output)

    def test_why_shows_the_evidence_behind_a_relation(
        self, populated: tuple[str, str]
    ) -> None:
        """The question a provenance-carrying graph exists to answer."""
        investigation_id, label = populated
        node_id = self._node_id(label)

        result = runner.invoke(
            app, ["graph", "entity", node_id, "-i", investigation_id, "--why"]
        )

        assert "github observed" in flat(result.output)
        assert "https://github.com/erkan" in flat(result.output)

    def test_without_why_the_evidence_is_not_printed(
        self, populated: tuple[str, str]
    ) -> None:
        investigation_id, label = populated
        node_id = self._node_id(label)

        result = runner.invoke(
            app, ["graph", "entity", node_id, "-i", investigation_id]
        )

        assert "github observed" not in flat(result.output)

    def test_an_unknown_node_fails_clearly(self, populated: tuple[str, str]) -> None:
        investigation_id, _ = populated

        result = runner.invoke(
            app, ["graph", "entity", "not-a-node", "-i", investigation_id]
        )

        assert result.exit_code == 1
        assert "No node" in flat(result.output)


class TestProvenance:
    def _person_id(self, label: str) -> str:
        from osint_profiler.core.graph.model import NodeType, node_id_for

        return node_id_for(NodeType.PERSON, label)

    def test_traces_a_node_back_to_its_sources(
        self, populated: tuple[str, str]
    ) -> None:
        investigation_id, label = populated

        result = runner.invoke(
            app,
            ["graph", "provenance", self._person_id(label), "-i", investigation_id],
        )

        assert result.exit_code == 0
        assert "github observed" in flat(result.output)

    def test_marks_a_seed_as_operator_supplied(
        self, populated: tuple[str, str]
    ) -> None:
        """A seed is the investigation's premise, not an unsupported claim."""
        investigation_id, label = populated

        result = runner.invoke(
            app,
            ["graph", "provenance", self._person_id(label), "-i", investigation_id],
        )

        assert "supplied as a seed" in flat(result.output)

    def test_reports_a_single_sourced_claim_as_such(
        self, populated: tuple[str, str]
    ) -> None:
        investigation_id, label = populated

        result = runner.invoke(
            app,
            ["graph", "provenance", self._person_id(label), "-i", investigation_id],
        )

        assert "single source" in flat(result.output)

    def test_an_unknown_node_fails_clearly(self, populated: tuple[str, str]) -> None:
        investigation_id, _ = populated

        result = runner.invoke(
            app, ["graph", "provenance", "not-a-node", "-i", investigation_id]
        )

        assert result.exit_code == 1


class TestAudit:
    def test_a_sound_graph_audits_cleanly(self, populated: tuple[str, str]) -> None:
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "audit", "-i", investigation_id])

        assert result.exit_code == 0
        assert "SOUND" in flat(result.output)

    def test_reports_the_corroboration_rate(
        self, populated: tuple[str, str]
    ) -> None:
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "audit", "-i", investigation_id])

        assert "Corroboration rate" in flat(result.output)

    def test_warns_when_the_whole_graph_rests_on_one_source(
        self, populated: tuple[str, str]
    ) -> None:
        """Breadth without independence is not corroboration."""
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "audit", "-i", investigation_id])

        assert "rests on one source" in flat(result.output)

    def test_flags_single_sourced_relations_for_verification(
        self, populated: tuple[str, str]
    ) -> None:
        investigation_id, _ = populated

        result = runner.invoke(app, ["graph", "audit", "-i", investigation_id])

        assert "verification pass" in flat(result.output)

    def test_a_graph_citing_missing_evidence_exits_non_zero(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """A pipeline must be able to refuse to publish on a broken graph."""
        store = SQLiteStore(isolated_database)
        for entity_id, name, kind in [
            ("e1", "Erkan Şahin", "person"),
            ("e2", "erkan.example", "domain"),
        ]:
            store.entities.save(
                investigation_id,
                Entity(
                    id=entity_id,
                    entity_type=kind,
                    name=name,
                    confidence=Confidence(score=0.7),
                    evidence_ids=["ev-never-stored"],
                ),
            )
        store.relations.save(
            investigation_id,
            Relation(
                id="r1",
                source="e1",
                target="e2",
                relation_type="owns_domain",
                confidence=Confidence(score=0.7),
                evidence_ids=["ev-never-stored"],
            ),
        )

        result = runner.invoke(app, ["graph", "audit", "-i", investigation_id])

        assert result.exit_code == 2
        assert "DEFECTS FOUND" in flat(result.output)
        assert "dangling citation" in flat(result.output)
