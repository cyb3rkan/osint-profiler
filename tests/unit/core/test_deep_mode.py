"""Tests for what DEEP actually changes (§43).

The bug these exist to prevent recurring: before this phase, DEEP and STANDARD
produced byte-identical results on the same seeds. The budget ceilings differed
and nothing ever reached them, because the expansion phase planned a hop and
then returned without taking one. A depth setting that changes only unreachable
limits is a setting that does nothing.
"""

from __future__ import annotations

from osint_profiler.core.expansion.derive import (
    DERIVED_RELEVANCE,
    DERIVED_SEED_RELEVANCE,
    SEED_RELEVANCE,
    leads_from_graph,
)
from osint_profiler.core.expansion.model import Lead, LeadKind
from osint_profiler.core.expansion.scorer import (
    DEEP_EXPAND_THRESHOLD,
    EXPAND_THRESHOLD,
    MAX_AMBIGUITY,
    MIN_IDENTITY_RELEVANCE,
    LeadScorer,
)
from osint_profiler.core.graph.model import NodeType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import SourceReliability


def collected_lead(**kwargs: object) -> Lead:
    """A lead shaped like one a real collector produces.

    These numbers are taken from an actual run: a GitHub profile found by
    handle alone is reported at 0.30 confidence and low reliability, and that
    is correct — a matching handle is not a matching person.
    """
    defaults: dict[str, object] = {
        "kind": LeadKind.PROFILE,
        "target": "github.com/someone",
        "evidence_ids": ["ev-1"],
        "evidence_confidence": 0.30,
        "identity_relevance": DERIVED_SEED_RELEVANCE,
        "information_gain": 0.8,
        "source_reliability": SourceReliability.MEDIUM,
        "cost": 0.1,
        "depth": 1,
    }
    defaults.update(kwargs)
    return Lead(**defaults)  # type: ignore[arg-type]


class TestDeepFollowsWhatStandardWillNot:
    def test_a_real_collected_lead_is_pruned_at_the_standard_threshold(self) -> None:
        """The state of the world before this phase, pinned so it stays fixed."""
        scored = LeadScorer(expand_threshold=EXPAND_THRESHOLD).score(collected_lead())

        assert scored.decision.value == "prune"

    def test_the_same_lead_is_followed_at_the_deep_threshold(self) -> None:
        scored = LeadScorer(expand_threshold=DEEP_EXPAND_THRESHOLD).score(
            collected_lead()
        )

        assert scored.decision.value == "expand"

    def test_deep_is_a_lower_bar_not_a_removed_one(self) -> None:
        assert 0.0 < DEEP_EXPAND_THRESHOLD < EXPAND_THRESHOLD


class TestDeepDoesNotRelaxTheSafetyChecks:
    """§43 lowers a threshold. It must not lower a disqualification.

    The distinction is the whole safety property: DEEP follows weaker leads,
    never leads it cannot establish are about the subject.
    """

    def test_deep_still_refuses_a_lead_it_cannot_tie_to_the_subject(self) -> None:
        lead = collected_lead(identity_relevance=MIN_IDENTITY_RELEVANCE - 0.01)

        scored = LeadScorer(expand_threshold=DEEP_EXPAND_THRESHOLD).score(lead)

        assert scored.decision.value == "prune"
        assert scored.prune_reason is not None
        assert scored.prune_reason.value == "weak_identity_link"

    def test_deep_still_refuses_a_probably_different_person(self) -> None:
        """The wrong merge is the platform's worst failure at every depth."""
        lead = collected_lead(ambiguity=MAX_AMBIGUITY)

        scored = LeadScorer(expand_threshold=DEEP_EXPAND_THRESHOLD).score(lead)

        assert scored.decision.value == "prune"
        assert scored.prune_reason is not None
        assert scored.prune_reason.value == "ambiguous"

    def test_deep_still_respects_its_own_depth_ceiling(self) -> None:
        """DEEP is bounded, not unlimited."""
        lead = collected_lead(depth=5)

        scored = LeadScorer(
            expand_threshold=DEEP_EXPAND_THRESHOLD, max_depth=4
        ).score(lead)

        assert scored.decision.value == "prune"
        assert scored.prune_reason is not None
        assert scored.prune_reason.value == "too_deep"

    def test_depth_decay_still_applies(self) -> None:
        """A lead further from a seed still scores lower than a nearer one."""
        scorer = LeadScorer(expand_threshold=DEEP_EXPAND_THRESHOLD)

        near = scorer.score(collected_lead(depth=1)).score
        far = scorer.score(collected_lead(depth=3)).score

        assert far < near


class TestRelevanceIsNotConfidence:
    """The two answer different questions, and one number for both squares it."""

    def test_a_node_carrying_a_seed_value_is_more_relevant_than_one_that_is_not(
        self,
    ) -> None:
        assert DERIVED_SEED_RELEVANCE > DERIVED_RELEVANCE

    def test_a_derived_node_never_outranks_the_operators_own_assertion(self) -> None:
        assert DERIVED_SEED_RELEVANCE < SEED_RELEVANCE

    def test_an_unrelated_node_stays_above_the_disqualifying_floor(self) -> None:
        """It should be weighed and usually pruned, not refused unexamined."""
        assert DERIVED_RELEVANCE >= MIN_IDENTITY_RELEVANCE

    def test_a_low_confidence_node_can_still_be_firmly_relevant(self) -> None:
        """The case that motivated this: a profile at the operator's handle."""
        lead = collected_lead(evidence_confidence=0.30)

        assert lead.identity_relevance > lead.evidence_confidence


class TestRelevanceFromTheGraph:
    """`leads_from_graph` reads relevance from seed values, not from scores."""

    def test_a_thin_unrelated_node_is_floored_not_squared(self) -> None:
        """0.3 confidence must not also become 0.3 relevance — that squares it."""
        graph = KnowledgeGraph()
        graph.add_node(
            NodeType.DOMAIN, "example.org", evidence_ids=["ev-1"], confidence=0.3
        )

        leads = leads_from_graph(graph)

        assert len(leads) == 1
        assert leads[0].identity_relevance == DERIVED_RELEVANCE
        assert leads[0].identity_relevance > leads[0].evidence_confidence

    def test_a_confident_node_keeps_its_confidence_as_relevance(self) -> None:
        """The floor lifts thin nodes; it must not flatten well-supported ones."""
        graph = KnowledgeGraph()
        graph.add_node(
            NodeType.WEBSITE,
            "https://erkan.example",
            evidence_ids=["ev-1"],
            confidence=0.85,
        )

        leads = leads_from_graph(graph)

        assert leads[0].identity_relevance == 0.85

    def test_a_node_containing_a_seed_value_scores_higher(self) -> None:
        graph = KnowledgeGraph()
        graph.add_node(NodeType.USERNAME, "cyb3rkan", confidence=0.9, is_seed=True)
        graph.add_node(
            NodeType.PROFILE,
            "github.com/cyb3rkan",
            evidence_ids=["ev-1"],
            confidence=0.3,
        )

        by_target = {lead.target: lead for lead in leads_from_graph(graph)}

        assert by_target["github.com/cyb3rkan"].identity_relevance == (
            DERIVED_SEED_RELEVANCE
        )
        assert by_target["cyb3rkan"].identity_relevance == SEED_RELEVANCE

    def test_an_unrelated_node_is_not_lifted_by_a_seed_elsewhere(self) -> None:
        graph = KnowledgeGraph()
        graph.add_node(NodeType.USERNAME, "cyb3rkan", confidence=0.9, is_seed=True)
        graph.add_node(
            NodeType.DOMAIN,
            "unrelated.example",
            evidence_ids=["ev-1"],
            confidence=0.3,
        )

        by_target = {lead.target: lead for lead in leads_from_graph(graph)}

        assert by_target["unrelated.example"].identity_relevance == DERIVED_RELEVANCE
