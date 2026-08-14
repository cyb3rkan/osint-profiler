"""Contradiction extraction and CLI tests.

The extraction layer must not invent the inputs the engine reasons over, and
the CLI must not let an operator mistake the engine's reading for something a
source reported.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.contradiction.model import ConflictKind
from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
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
    """Collapse Rich's line wrapping so assertions match on content, not width."""
    return " ".join(output.split())


class TestExtraction:
    """Reads what the graph recorded; computes nothing."""

    def _graph_with_locations(
        self, *, dated: bool = True
    ) -> KnowledgeGraph:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        elazig = graph.add_node(NodeType.LOCATION, "Elazığ", evidence_ids=["ev-1"])
        istanbul = graph.add_node(NodeType.LOCATION, "İstanbul", evidence_ids=["ev-2"])

        graph.add_edge(
            person,
            elazig,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-1"],
            valid_from=datetime(2022, 1, 1, tzinfo=UTC) if dated else None,
            valid_to=datetime(2023, 6, 1, tzinfo=UTC) if dated else None,
        )
        graph.add_edge(
            person,
            istanbul,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-2"],
            valid_from=datetime(2023, 7, 1, tzinfo=UTC) if dated else None,
        )
        return graph

    def test_location_relations_become_claims(self) -> None:
        claims = claims_from_graph(self._graph_with_locations())

        assert len(claims) == 2
        assert {c.value for c in claims} == {"Elazığ", "İstanbul"}

    def test_validity_windows_are_carried_across(self) -> None:
        claims = claims_from_graph(self._graph_with_locations())

        dated = next(c for c in claims if c.value == "Elazığ")
        assert dated.valid_from is not None
        assert dated.valid_to is not None

    def test_evidence_is_carried_across(self) -> None:
        claims = claims_from_graph(self._graph_with_locations())

        assert all(c.is_supported for c in claims)

    def test_nothing_is_invented_for_undated_relations(self) -> None:
        """Inferring a date here would make the engine's reasoning circular."""
        claims = claims_from_graph(self._graph_with_locations(dated=False))

        assert all(not c.is_dated for c in claims)

    def test_relations_that_cannot_conflict_are_not_extracted(self) -> None:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        profile = graph.add_node(
            NodeType.PROFILE, "https://github.com/erkan", evidence_ids=["ev-1"]
        )
        graph.add_edge(
            person, profile, RelationType.OWNS_PROFILE, evidence_ids=["ev-1"]
        )

        assert claims_from_graph(graph) == []

    def test_claims_about_two_people_are_never_compared(self) -> None:
        """Otherwise every two-person graph looks riddled with contradictions."""
        graph = KnowledgeGraph("inv-1")
        first = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        second = graph.add_node(
            NodeType.PERSON, "Ayşe Demir", evidence_ids=["ev-1"]
        )
        elazig = graph.add_node(NodeType.LOCATION, "Elazığ", evidence_ids=["ev-1"])
        istanbul = graph.add_node(NodeType.LOCATION, "İstanbul", evidence_ids=["ev-2"])

        graph.add_edge(
            first, elazig, RelationType.CLAIMS_LOCATION, evidence_ids=["ev-1"]
        )
        graph.add_edge(
            second, istanbul, RelationType.CLAIMS_LOCATION, evidence_ids=["ev-2"]
        )

        report = ContradictionEngine().analyse(claims_from_graph(graph))

        assert report.conflicts == []

    def test_a_relocation_extracted_from_a_graph_reads_as_succession(self) -> None:
        report = ContradictionEngine().analyse(
            claims_from_graph(self._graph_with_locations())
        )

        assert len(report.successions) == 1
        assert report.is_consistent is True

    def test_extracted_claims_display_without_their_namespace(self) -> None:
        claims = claims_from_graph(self._graph_with_locations())

        assert all(c.display_attribute == "location" for c in claims)


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Conflict host"])
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", match.group(1), "--title", "Case"],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


def _seed(
    investigation_id: str, database: Path, *, dated: bool
) -> str:
    """Store a person claimed to be in two cities, dated or not."""
    store = SQLiteStore(database)

    for index in (1, 2):
        store.evidence.save(
            investigation_id,
            Evidence(
                id=f"ev-{index}",
                source_type="github",
                source_url=f"https://source{index}.example",
                collector="github",
                data_type=EvidenceType.OBSERVATION,
                raw_value=f"observation {index}",
                normalized_value=f"observation {index}",
                confidence=Confidence(score=0.8),
                source_reliability=SourceReliability.MEDIUM,
            ),
        )

    for entity_id, name, kind in [
        ("e1", "Erkan Şahin", "person"),
        ("e2", "Elazığ", "location"),
        ("e3", "İstanbul", "location"),
    ]:
        store.entities.save(
            investigation_id,
            Entity(
                id=entity_id,
                entity_type=kind,
                name=name,
                confidence=Confidence(score=0.8),
                evidence_ids=["ev-1"],
            ),
        )

    windows = (
        [
            (datetime(2022, 1, 1, tzinfo=UTC), datetime(2023, 6, 1, tzinfo=UTC)),
            (datetime(2023, 7, 1, tzinfo=UTC), None),
        ]
        if dated
        else [(None, None), (None, None)]
    )

    for index, (target, (valid_from, valid_to)) in enumerate(
        zip(["e2", "e3"], windows, strict=True), start=1
    ):
        store.relations.save(
            investigation_id,
            Relation(
                id=f"r{index}",
                source="e1",
                target=target,
                relation_type="claims_location",
                confidence=Confidence(score=0.8),
                evidence_ids=[f"ev-{index}"],
                valid_from=valid_from,
                valid_to=valid_to,
            ),
        )

    return investigation_id


class TestCli:
    def test_a_relocation_needs_no_attention(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _seed(investigation_id, isolated_database, dated=True)

        result = runner.invoke(app, ["contradictions", "-i", investigation_id])

        assert result.exit_code == 0
        assert "genuinely competes" in flat(result.output)

    def test_an_undated_disagreement_is_surfaced(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _seed(investigation_id, isolated_database, dated=False)

        result = runner.invoke(app, ["contradictions", "-i", investigation_id])

        assert result.exit_code == 2
        assert "unresolved" in flat(result.output)

    def test_explanations_are_labelled_as_inferences(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """An operator must not mistake the engine's reading for a source's."""
        _seed(investigation_id, isolated_database, dated=False)

        result = runner.invoke(app, ["contradictions", "-i", investigation_id])

        assert "not something the evidence states" in flat(result.output)

    def test_explained_disagreements_are_hidden_by_default(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """Filling the section with career moves buries the real conflicts."""
        _seed(investigation_id, isolated_database, dated=True)

        result = runner.invoke(app, ["contradictions", "-i", investigation_id])

        assert "Use --all to see them" in flat(result.output)

    def test_all_reveals_the_explained_ones(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _seed(investigation_id, isolated_database, dated=True)

        result = runner.invoke(
            app, ["contradictions", "-i", investigation_id, "--all"]
        )

        assert "change over time" in flat(result.output)

    def test_the_summary_counts_each_outcome(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _seed(investigation_id, isolated_database, dated=True)

        result = runner.invoke(app, ["contradictions", "-i", investigation_id])

        output = flat(result.output)
        assert "contradiction(s)" in output
        assert "change(s) over time" in output

    def test_internal_node_ids_never_reach_the_operator(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The subject namespace is an implementation detail, not a label."""
        _seed(investigation_id, isolated_database, dated=False)

        result = runner.invoke(
            app, ["contradictions", "-i", investigation_id, "--all"]
        )

        assert "::" not in flat(result.output)
        assert "n-" not in flat(result.output)

    def test_an_empty_investigation_is_consistent(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["contradictions", "-i", investigation_id])

        assert result.exit_code == 0
        assert "genuinely competes" in flat(result.output)

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["contradictions", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_an_open_question_exits_non_zero(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """So a pipeline can hold a report with unsettled intelligence in it."""
        _seed(investigation_id, isolated_database, dated=False)

        result = runner.invoke(app, ["contradictions", "-i", investigation_id])

        assert result.exit_code == 2

    def test_the_engine_reaches_the_expected_kind_through_the_cli_path(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        from osint_profiler.cli.contradictions import _analyse

        _seed(investigation_id, isolated_database, dated=True)
        report = _analyse(investigation_id)

        assert [c.kind for c in report.conflicts] == [ConflictKind.SUCCESSION]
