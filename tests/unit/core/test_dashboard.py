"""Tests for the dashboard assembly (§47).

Two things are being protected here. The first is agreement: every number on
the dashboard comes from an engine that also has its own command, and a
dashboard that recomputed any of them could disagree with the command an
operator ran to check it. The second is the honesty of low numbers — a thin
run's dashboard looks like a clean one's, and the properties below are what
keep the difference visible.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.exposure.engine import score_exposure
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.models import (
    Confidence,
    Entity,
    Evidence,
    EvidenceType,
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Relation,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.reporting import build_dashboard
from osint_profiler.core.reporting.dashboard import (
    Dashboard,
    EvidenceBreakdown,
    IdentityStanding,
)


def investigation(
    status: InvestigationStatus = InvestigationStatus.COMPLETED,
) -> Investigation:
    return Investigation(
        id="inv-1",
        engagement_id="eng-1",
        title="Case",
        depth=InvestigationDepth.STANDARD,
        status=status,
    )


def evidence(
    identifier: str,
    *,
    collector: str = "github",
    state: VerificationState = VerificationState.UNVERIFIED,
) -> Evidence:
    return Evidence(
        id=identifier,
        source_type=collector,
        source_url=f"https://{collector}.test/x",
        collector=collector,
        data_type=EvidenceType.OBSERVATION,
        raw_value="value",
        normalized_value="value",
        confidence=Confidence(score=0.6),
        source_reliability=SourceReliability.MEDIUM,
        verification_state=state,
    )


def entity(
    identifier: str,
    name: str,
    kind: str,
    *,
    evidence_ids: list[str] | None = None,
    confidence: float = 0.6,
) -> Entity:
    return Entity(
        id=identifier,
        entity_type=kind,
        name=name,
        confidence=Confidence(score=confidence),
        evidence_ids=evidence_ids or ["ev-1"],
    )


def dashboard_of(
    *,
    status: InvestigationStatus = InvestigationStatus.COMPLETED,
    evidence_items: list[Evidence] | None = None,
    entities: list[Entity] | None = None,
    relations: list[Relation] | None = None,
    known_collectors: list[str] | None = None,
) -> Dashboard:
    return build_dashboard(
        investigation(status),
        evidence=evidence_items if evidence_items is not None else [evidence("ev-1")],
        entities=entities or [],
        relations=relations or [],
        known_collectors=known_collectors,
    )


class TestNothingIsComputedTwice:
    """A dashboard that disagrees with the command an operator ran to check
    it leaves them with no way to know which number to believe."""

    def test_the_graph_summary_matches_a_directly_built_graph(self) -> None:
        items = [evidence("ev-1")]
        entities = [entity("e1", "Someone", "person")]

        view = dashboard_of(evidence_items=items, entities=entities)
        direct = build_graph(
            investigation(), evidence=items, entities=entities, relations=[]
        ).summary()

        assert view.graph.node_count == direct.node_count
        assert view.graph.edge_count == direct.edge_count

    def test_exposure_matches_the_exposure_engine(self) -> None:
        items = [evidence("ev-1")]
        entities = [entity("e1", "Someone", "person")]

        view = dashboard_of(evidence_items=items, entities=entities)
        graph = build_graph(
            investigation(), evidence=items, entities=entities, relations=[]
        )
        direct = score_exposure(graph, evidence_count=len(items))

        assert view.exposure.score == direct.score
        assert view.exposure.level is direct.level

    def test_gaps_match_the_gap_engine_reading_the_same_conflicts(self) -> None:
        """§25 must read §24's verdict, not form a second one."""
        items = [evidence("ev-1")]
        entities = [entity("e1", "Someone", "person")]

        view = dashboard_of(evidence_items=items, entities=entities)

        graph = build_graph(
            investigation(), evidence=items, entities=entities, relations=[]
        )
        conflicts = ContradictionEngine().analyse(claims_from_graph(graph))
        direct = GapEngine().analyse(
            graph, evidence=items, contradictions=conflicts
        )

        assert len(view.gaps) == len(direct)
        assert len(view.contradictions.contradictions) == len(
            conflicts.contradictions
        )


class TestLowNumbersStayHonest:
    """A thin run's dashboard looks identical to a thorough run's."""

    def test_an_empty_investigation_is_thin(self) -> None:
        view = dashboard_of(evidence_items=[])

        assert view.is_thin
        assert "collected nothing" in view.caveat()

    def test_an_unfinished_investigation_says_its_findings_are_partial(
        self,
    ) -> None:
        view = dashboard_of(status=InvestigationStatus.DISCOVERY)

        assert not view.is_complete
        assert "has not finished" in view.caveat()

    def test_a_thin_but_complete_run_says_it_examined_too_little(self) -> None:
        view = dashboard_of(
            evidence_items=[evidence("ev-1")],
            entities=[entity("e1", "Someone", "person")],
        )

        assert view.is_thin
        assert "too little" in view.caveat()

    def test_a_caveat_exists_for_every_state(self) -> None:
        """An empty caveat would teach an operator to skip reading it."""
        for status in InvestigationStatus:
            assert dashboard_of(status=status).caveat()

    def test_the_caveat_never_claims_certainty(self) -> None:
        view = dashboard_of(
            evidence_items=[evidence("ev-1"), evidence("ev-2")],
            entities=[
                entity("e1", "Someone", "person"),
                entity("e2", "Somewhere", "location", evidence_ids=["ev-2"]),
                entity("e3", "a/b", "project"),
            ],
        )

        assert "never certainty" in view.caveat()


class TestIdentityStanding:
    """A wrong identity makes every other panel wrong at once (§20)."""

    def test_no_person_is_not_low_confidence(self) -> None:
        """Different facts: one has no subject, the other has a shaky one."""
        view = dashboard_of(entities=[entity("e1", "a/b", "project")])

        assert not view.identity.is_resolved
        assert view.identity.confidence == 0.0

    def test_confidence_comes_from_the_best_supported_person(self) -> None:
        """Averaging would let a namesake drag down an established subject."""
        view = dashboard_of(
            entities=[
                entity("e1", "Someone", "person", confidence=0.9),
                entity("e2", "Someone Else", "person", confidence=0.2),
            ]
        )

        assert view.identity.confidence == 0.9

    def test_multiple_candidates_are_reported_not_averaged(self) -> None:
        view = dashboard_of(
            entities=[
                entity("e1", "Someone", "person", confidence=0.9),
                entity("e2", "Someone Else", "person", confidence=0.2),
            ]
        )

        assert view.identity.is_ambiguous
        assert view.identity.candidates == 2

    def test_one_candidate_is_not_ambiguous(self) -> None:
        view = dashboard_of(entities=[entity("e1", "Someone", "person")])

        assert not view.identity.is_ambiguous

    @pytest.mark.parametrize(
        "status",
        [
            InvestigationStatus.CREATED,
            InvestigationStatus.SEED_RESOLUTION,
            InvestigationStatus.INSUFFICIENT_SEED,
            InvestigationStatus.AMBIGUOUS_IDENTITY,
        ],
    )
    def test_a_gate_that_never_opened_is_not_a_confirmed_identity(
        self, status: InvestigationStatus
    ) -> None:
        """High confidence means one source was sure, not that we agreed."""
        standing = IdentityStanding(status=status, confidence=0.95, is_resolved=True)

        assert not standing.is_confirmed

    def test_a_completed_run_confirms(self) -> None:
        standing = IdentityStanding(
            status=InvestigationStatus.COMPLETED, confidence=0.8, is_resolved=True
        )

        assert standing.is_confirmed


class TestEvidenceBreakdown:
    def test_evidence_is_split_by_how_firmly_it_is_held(self) -> None:
        view = dashboard_of(
            evidence_items=[
                evidence("ev-1", state=VerificationState.VERIFIED),
                evidence("ev-2", state=VerificationState.UNVERIFIED),
                evidence("ev-3", state=VerificationState.CONFLICTING),
                evidence("ev-4", state=VerificationState.WEAK),
            ]
        )

        assert view.evidence.total == 4
        assert view.evidence.verified == 1
        assert view.evidence.unverified == 1
        assert view.evidence.conflicting == 1
        assert view.evidence.weak == 1

    def test_the_verified_fraction_is_what_a_total_cannot_show(self) -> None:
        """A hundred uncorroborated observations is a smaller result than
        twenty several sources agreed on."""
        breakdown = EvidenceBreakdown(total=4, verified=1)

        assert breakdown.verified_fraction == 0.25

    def test_nothing_collected_does_not_divide_by_zero(self) -> None:
        assert EvidenceBreakdown().verified_fraction == 0.0


class TestSilentCollectors:
    """A source nobody ran and a source that found nothing leave the same
    absence in every count above (§24)."""

    def test_a_collector_that_produced_nothing_is_named(self) -> None:
        view = dashboard_of(
            evidence_items=[evidence("ev-1", collector="github")],
            known_collectors=["github", "domain", "website"],
        )

        assert view.silent_collectors == ["domain", "website"]

    def test_a_collector_that_spoke_is_not_named(self) -> None:
        view = dashboard_of(
            evidence_items=[evidence("ev-1", collector="github")],
            known_collectors=["github"],
        )

        assert view.silent_collectors == []

    def test_without_a_roster_nothing_is_called_silent(self) -> None:
        """An empty list means "we do not know what was expected"."""
        view = dashboard_of(evidence_items=[evidence("ev-1")])

        assert view.silent_collectors == []


class TestNeedsAttention:
    def test_high_priority_gaps_count_toward_attention(self) -> None:
        view = dashboard_of(evidence_items=[])

        assert view.needs_attention == len(view.gaps.high_priority) + len(
            view.contradictions.needs_attention
        )
