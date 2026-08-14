"""What the gap engine must get right.

Two properties carry most of the weight here. The engine must never state an
absence as a fact about the subject, and it must keep *weak* and *unverified*
apart — collapsing them tells an operator to spend the same effort on a claim
that might be wrong and one that is probably right.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.gaps.areas import DEFAULT_AREAS, area_for_relation
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.gaps.model import (
    Gap,
    GapKind,
    GapPriority,
    GapReport,
    IntelligenceArea,
)
from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
    VerificationState,
)


def evidence(
    identifier: str,
    *,
    reliability: SourceReliability = SourceReliability.MEDIUM,
) -> Evidence:
    return Evidence(
        id=identifier,
        source_type="web",
        source_url=f"https://{identifier}.example",
        collector="web",
        data_type=EvidenceType.OBSERVATION,
        raw_value=identifier,
        normalized_value=identifier,
        confidence=Confidence(score=0.8),
        source_reliability=reliability,
    )


def person_graph() -> tuple[KnowledgeGraph, str]:
    graph = KnowledgeGraph("inv-1")
    person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
    return graph, person.id


class TestUnknowns:
    """An area nobody reached is a gap; an area nobody declared cannot be."""

    def test_an_empty_graph_reports_every_declared_area_as_unknown(self) -> None:
        graph, _ = person_graph()

        report = GapEngine().analyse(graph)

        assert len(report.unknown) == len(DEFAULT_AREAS)

    def test_an_unknown_never_names_an_absence_about_the_subject(self) -> None:
        """'Nothing found' is about our collection; 'has none' would not be."""
        graph, _ = person_graph()

        report = GapEngine().analyse(graph)

        assert all(gap.detail == "nothing found" for gap in report.unknown)
        assert all(gap.value == "" for gap in report.unknown)

    def test_an_area_with_a_solid_claim_is_not_unknown(self) -> None:
        graph, person = person_graph()
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1", "ev-2"]
        )
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1", "ev-2"],
            confidence=0.85,
            verification_state=VerificationState.VERIFIED,
        )

        report = GapEngine().analyse(
            graph, evidence=[evidence("ev-1"), evidence("ev-2")]
        )

        assert "employment" not in {gap.area for gap in report.unknown}

    def test_unknowns_carry_the_area_priority(self) -> None:
        graph, _ = person_graph()

        report = GapEngine().analyse(graph)

        identity = next(g for g in report.unknown if g.area == "identity")
        assert identity.priority is GapPriority.HIGH

    def test_every_unknown_suggests_something_to_do(self) -> None:
        graph, _ = person_graph()

        report = GapEngine().analyse(graph)

        assert all(gap.is_actionable for gap in report.unknown)

    def test_structural_relations_do_not_create_or_close_areas(self) -> None:
        """LINKS_TO says nothing about a person, so it is neither."""
        graph, person = person_graph()
        site = graph.add_node(
            NodeType.WEBSITE, "https://a.example", evidence_ids=["ev-1"]
        )
        other = graph.add_node(
            NodeType.WEBSITE, "https://b.example", evidence_ids=["ev-1"]
        )
        graph.add_edge(site, other, RelationType.LINKS_TO, evidence_ids=["ev-1"])
        del person

        report = GapEngine().analyse(graph, evidence=[evidence("ev-1")])

        assert len(report.unknown) == len(DEFAULT_AREAS)


class TestWeakVersusUnverified:
    """The distinction the engine exists to hold."""

    def _edge_with(
        self,
        *,
        reliability: SourceReliability,
        confidence: float,
        evidence_ids: list[str],
    ) -> GapReport:
        graph, person = person_graph()
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example Corp", evidence_ids=evidence_ids
        )
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=evidence_ids,
            confidence=confidence,
        )
        return GapEngine().analyse(
            graph,
            evidence=[
                evidence(eid, reliability=reliability) for eid in evidence_ids
            ],
        )

    def test_one_low_reliability_source_is_weak(self) -> None:
        report = self._edge_with(
            reliability=SourceReliability.LOW,
            confidence=0.8,
            evidence_ids=["ev-1"],
        )

        assert [g.kind for g in report.gaps if g.area == "employment"] == [
            GapKind.WEAK
        ]

    def test_one_high_reliability_source_is_unverified_not_weak(self) -> None:
        """A single good source is unconfirmed, not unreliable."""
        report = self._edge_with(
            reliability=SourceReliability.HIGH,
            confidence=0.65,
            evidence_ids=["ev-1"],
        )

        assert [g.kind for g in report.gaps if g.area == "employment"] == [
            GapKind.UNVERIFIED
        ]

    def test_many_low_reliability_sources_stay_weak(self) -> None:
        """Five reposts of one rumour is still one rumour."""
        report = self._edge_with(
            reliability=SourceReliability.LOW,
            confidence=0.9,
            evidence_ids=["ev-1", "ev-2", "ev-3"],
        )

        assert [g.kind for g in report.gaps if g.area == "employment"] == [
            GapKind.WEAK
        ]

    def test_two_independent_sources_close_the_gap(self) -> None:
        report = self._edge_with(
            reliability=SourceReliability.HIGH,
            confidence=0.8,
            evidence_ids=["ev-1", "ev-2"],
        )

        assert [g for g in report.gaps if g.area == "employment"] == []

    def test_low_confidence_is_weak_whatever_the_source(self) -> None:
        report = self._edge_with(
            reliability=SourceReliability.HIGH,
            confidence=0.3,
            evidence_ids=["ev-1"],
        )

        assert [g.kind for g in report.gaps if g.area == "employment"] == [
            GapKind.WEAK
        ]

    def test_a_claim_marked_weak_at_collection_stays_weak(self) -> None:
        graph, person = person_graph()
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1", "ev-2"]
        )
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1", "ev-2"],
            confidence=0.9,
            verification_state=VerificationState.WEAK,
        )

        report = GapEngine().analyse(
            graph,
            evidence=[
                evidence("ev-1", reliability=SourceReliability.HIGH),
                evidence("ev-2", reliability=SourceReliability.HIGH),
            ],
        )

        gap = next(g for g in report.gaps if g.area == "employment")
        assert gap.kind is GapKind.WEAK
        assert "marked weak" in gap.detail

    def test_a_verified_claim_needs_no_second_source(self) -> None:
        graph, person = person_graph()
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"]
        )
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1"],
            confidence=0.8,
            verification_state=VerificationState.VERIFIED,
        )

        report = GapEngine().analyse(
            graph, evidence=[evidence("ev-1", reliability=SourceReliability.HIGH)]
        )

        assert [g for g in report.gaps if g.area == "employment"] == []

    def test_evidence_the_store_cannot_produce_is_reported(self) -> None:
        """A claim citing a basis nobody can inspect is worse than a thin one."""
        graph, person = person_graph()
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1", "ev-2"]
        )
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1", "ev-2"],
            confidence=0.9,
            verification_state=VerificationState.VERIFIED,
        )

        report = GapEngine().analyse(graph, evidence=[evidence("ev-1")])

        gap = next(g for g in report.gaps if g.area == "employment")
        assert gap.kind is GapKind.WEAK
        assert "no longer in the evidence store" in gap.detail

    def test_a_weak_claim_keeps_its_evidence_for_inspection(self) -> None:
        report = self._edge_with(
            reliability=SourceReliability.LOW,
            confidence=0.8,
            evidence_ids=["ev-1"],
        )

        gap = next(g for g in report.gaps if g.area == "employment")
        assert gap.evidence_ids == ["ev-1"]

    def test_an_unverified_gap_ranks_below_the_areas_unknown_priority(self) -> None:
        """A found-but-unconfirmed claim is a smaller problem than a blind spot."""
        report = self._edge_with(
            reliability=SourceReliability.HIGH,
            confidence=0.65,
            evidence_ids=["ev-1"],
        )

        gap = next(g for g in report.gaps if g.area == "employment")
        assert gap.priority is GapPriority.LOW


class TestConflicts:
    """Read from the contradiction engine, never re-derived."""

    def _conflicting_graph(self, *, dated: bool) -> KnowledgeGraph:
        graph, person = person_graph()
        elazig = graph.add_node(NodeType.LOCATION, "Elazığ", evidence_ids=["ev-1"])
        istanbul = graph.add_node(
            NodeType.LOCATION, "İstanbul", evidence_ids=["ev-2"]
        )

        graph.add_edge(
            person,
            elazig,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-1"],
            confidence=0.8,
            valid_from=datetime(2022, 1, 1, tzinfo=UTC) if dated else None,
            valid_to=datetime(2023, 6, 1, tzinfo=UTC) if dated else None,
        )
        graph.add_edge(
            person,
            istanbul,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-2"],
            confidence=0.8,
            valid_from=datetime(2023, 7, 1, tzinfo=UTC) if dated else None,
        )
        return graph

    def _analyse(self, graph: KnowledgeGraph) -> GapReport:
        contradictions = ContradictionEngine().analyse(claims_from_graph(graph))
        return GapEngine().analyse(
            graph,
            evidence=[evidence("ev-1"), evidence("ev-2")],
            contradictions=contradictions,
        )

    def test_an_unresolved_disagreement_becomes_a_conflicting_gap(self) -> None:
        report = self._analyse(self._conflicting_graph(dated=False))

        assert len(report.conflicting) == 1

    def test_a_relocation_is_not_reported_as_a_gap(self) -> None:
        """A settled question must not be sent back to the operator."""
        report = self._analyse(self._conflicting_graph(dated=True))

        assert report.conflicting == []

    def test_a_conflict_lands_in_the_area_a_reader_would_look_in(self) -> None:
        report = self._analyse(self._conflicting_graph(dated=False))

        assert report.conflicting[0].area == "location"

    def test_an_undated_conflict_suggests_finding_a_date(self) -> None:
        report = self._analyse(self._conflicting_graph(dated=False))

        assert "date" in report.conflicting[0].suggestion.lower()

    def test_a_conflict_carries_the_evidence_from_both_sides(self) -> None:
        report = self._analyse(self._conflicting_graph(dated=False))

        assert set(report.conflicting[0].evidence_ids) == {"ev-1", "ev-2"}

    def test_conflicts_are_absent_when_none_were_supplied(self) -> None:
        """The engine reads verdicts; it does not make its own."""
        report = GapEngine().analyse(
            self._conflicting_graph(dated=False),
            evidence=[evidence("ev-1"), evidence("ev-2")],
        )

        assert report.conflicting == []

    def test_a_disputed_claim_is_not_also_reported_as_unverified(self) -> None:
        """The same problem in two rows is the same instruction twice."""
        report = self._analyse(self._conflicting_graph(dated=False))

        assert report.unverified == []
        assert len(report.conflicting) == 1

    def test_the_unverified_row_returns_once_the_dispute_is_settled(self) -> None:
        """Nothing is suppressed permanently; it is subsumed while it conflicts."""
        report = self._analyse(self._conflicting_graph(dated=True))

        assert {g.value for g in report.unverified} == {"Elazığ", "İstanbul"}

    def test_a_weak_side_of_a_dispute_is_still_reported(self) -> None:
        """It is what might settle the dispute, so hiding it costs the operator."""
        graph, person = person_graph()
        elazig = graph.add_node(NodeType.LOCATION, "Elazığ", evidence_ids=["ev-1"])
        istanbul = graph.add_node(
            NodeType.LOCATION, "İstanbul", evidence_ids=["ev-2"]
        )
        graph.add_edge(
            person,
            elazig,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-1"],
            confidence=0.8,
        )
        graph.add_edge(
            person,
            istanbul,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-2"],
            confidence=0.8,
        )

        sources = [
            evidence("ev-1", reliability=SourceReliability.HIGH),
            evidence("ev-2", reliability=SourceReliability.LOW),
        ]
        contradictions = ContradictionEngine().analyse(claims_from_graph(graph))
        report = GapEngine().analyse(
            graph, evidence=sources, contradictions=contradictions
        )

        assert [g.value for g in report.weak] == ["İstanbul"]


class TestReportShape:
    def test_gaps_are_ordered_worst_first(self) -> None:
        graph, _ = person_graph()

        report = GapEngine().analyse(graph)

        priorities = [g.priority for g in report.gaps]
        assert priorities == sorted(
            priorities,
            key=lambda p: {
                GapPriority.HIGH: 0,
                GapPriority.MEDIUM: 1,
                GapPriority.LOW: 2,
            }[p],
        )

    def test_coverage_is_zero_when_nothing_was_found(self) -> None:
        graph, _ = person_graph()

        assert GapEngine().analyse(graph).coverage == 0.0

    def test_coverage_counts_areas_not_findings(self) -> None:
        """Fifty repositories is breadth in one area, not a covered picture."""
        graph, person = person_graph()
        for index in range(5):
            project = graph.add_node(
                NodeType.PROJECT, f"repo-{index}", evidence_ids=["ev-1", "ev-2"]
            )
            graph.add_edge(
                person,
                project,
                RelationType.CREATED,
                evidence_ids=["ev-1", "ev-2"],
                confidence=0.85,
                verification_state=VerificationState.VERIFIED,
            )

        report = GapEngine().analyse(
            graph, evidence=[evidence("ev-1"), evidence("ev-2")]
        )

        assert report.covered_areas == ["technical_footprint"]
        assert report.coverage == round(1 / len(DEFAULT_AREAS), 3)

    def test_an_area_of_only_weak_claims_does_not_count_as_covered(self) -> None:
        graph, person = person_graph()
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"]
        )
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1"],
            confidence=0.2,
        )

        report = GapEngine().analyse(
            graph, evidence=[evidence("ev-1", reliability=SourceReliability.LOW)]
        )

        assert "employment" not in report.covered_areas

    def test_gaps_group_by_area(self) -> None:
        graph, _ = person_graph()

        grouped = GapEngine().analyse(graph).by_area()

        assert grouped["identity"][0].kind is GapKind.UNKNOWN

    def test_high_priority_selects_what_most_affects_the_picture(self) -> None:
        graph, _ = person_graph()

        report = GapEngine().analyse(graph)

        assert {g.area for g in report.high_priority} == {
            "identity",
            "digital_presence",
        }

    def test_a_gap_describes_itself_readably(self) -> None:
        gap = Gap(
            area="employment",
            kind=GapKind.WEAK,
            priority=GapPriority.MEDIUM,
            detail="rests on 1 low-reliability source(s)",
            value="Example Corp",
        )

        assert gap.describe() == (
            "employment (Example Corp): rests on 1 low-reliability source(s)"
        )

    def test_report_length_counts_its_gaps(self) -> None:
        graph, _ = person_graph()

        report = GapEngine().analyse(graph)

        assert len(report) == len(report.gaps)


class TestAreas:
    def test_a_known_relation_maps_to_its_area(self) -> None:
        area = area_for_relation(RelationType.CLAIMS_EMPLOYER.value)

        assert area is not None
        assert area.name == "employment"

    def test_a_structural_relation_belongs_to_no_area(self) -> None:
        assert area_for_relation(RelationType.SAME_AS.value) is None

    def test_relation_lookup_is_case_insensitive(self) -> None:
        assert area_for_relation("  CLAIMS_LOCATION  ") is not None

    def test_a_custom_catalogue_replaces_the_default(self) -> None:
        """So a narrower engagement is not judged against areas nobody wanted."""
        graph, _ = person_graph()
        areas = (
            IntelligenceArea(
                name="identity",
                relations=frozenset({RelationType.USES_ALIAS.value}),
                priority=GapPriority.HIGH,
            ),
        )

        report = GapEngine(areas=areas).analyse(graph)

        assert [g.area for g in report.gaps] == ["identity"]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (GapKind.UNKNOWN, "unknown"),
        (GapKind.WEAK, "weak"),
        (GapKind.CONFLICTING, "conflicting"),
        (GapKind.UNVERIFIED, "unverified"),
    ],
)
def test_gap_kinds_serialize_to_their_report_names(
    kind: GapKind, expected: str
) -> None:
    assert kind.value == expected
