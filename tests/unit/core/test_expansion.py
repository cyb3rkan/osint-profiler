"""What adaptive expansion must get right.

One property dominates: a lead that cannot be tied to the subject must not be
followed however attractive it looks otherwise. That is the difference between
an investigation and a tour of the open web, and it is why identity relevance
is checked as a floor rather than merely weighted.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits
from osint_profiler.core.expansion.derive import (
    leads_from_gaps,
    leads_from_graph,
)
from osint_profiler.core.expansion.engine import ExpansionEngine
from osint_profiler.core.expansion.model import (
    Decision,
    Lead,
    LeadKind,
    PruneReason,
)
from osint_profiler.core.expansion.scorer import LeadScorer
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import SourceReliability


def lead(**kwargs: object) -> Lead:
    """A lead that would ordinarily be followed, unless a test weakens it."""
    defaults: dict[str, object] = {
        "kind": LeadKind.FETCH_URL,
        "target": "https://example.com/page",
        "evidence_ids": ["ev-1"],
        "evidence_confidence": 0.8,
        "identity_relevance": 0.8,
        "information_gain": 0.8,
        "source_reliability": SourceReliability.HIGH,
        "cost": 0.1,
        "ambiguity": 0.0,
    }
    defaults.update(kwargs)
    return Lead(**defaults)  # type: ignore[arg-type]


class TestDisqualification:
    """Grounds no other factor may overrule."""

    def test_a_lead_not_tied_to_the_subject_is_refused(self) -> None:
        """The drift that turns an investigation into a tour of the web."""
        scored = LeadScorer().score(
            lead(identity_relevance=0.1, information_gain=1.0, cost=0.0)
        )

        assert scored.decision is Decision.PRUNE
        assert scored.prune_reason is PruneReason.WEAK_IDENTITY_LINK

    def test_high_gain_cannot_rescue_a_weak_identity_link(self) -> None:
        """A fascinating fact about a stranger is still about a stranger."""
        scored = LeadScorer().score(
            lead(
                identity_relevance=0.2,
                information_gain=1.0,
                evidence_confidence=1.0,
                cost=0.0,
            )
        )

        assert scored.decision is Decision.PRUNE

    def test_a_probable_different_person_is_refused(self) -> None:
        """The direct input to a wrong merge, this platform's worst failure."""
        scored = LeadScorer().score(lead(ambiguity=0.7))

        assert scored.prune_reason is PruneReason.AMBIGUOUS

    def test_a_lead_telling_us_nothing_new_is_refused(self) -> None:
        scored = LeadScorer().score(lead(information_gain=0.05))

        assert scored.prune_reason is PruneReason.NO_INFORMATION_GAIN

    def test_a_lead_past_the_depth_limit_is_refused(self) -> None:
        scored = LeadScorer(max_depth=2).score(lead(depth=3))

        assert scored.prune_reason is PruneReason.TOO_DEEP

    def test_a_disqualified_lead_carries_no_score_to_argue_with(self) -> None:
        """Numbers on a refusal suggest the decision was close. It was not."""
        scored = LeadScorer().score(lead(identity_relevance=0.1))

        assert scored.score == 0.0
        assert scored.factors == []


class TestScoring:
    def test_a_strong_lead_is_followed(self) -> None:
        scored = LeadScorer().score(lead())

        assert scored.decision is Decision.EXPAND
        assert scored.should_expand is True

    def test_the_score_is_multiplicative_not_additive(self) -> None:
        """A sum would let a lead compensate for being about a stranger."""
        strong = LeadScorer().score(lead())
        halved = LeadScorer().score(lead(information_gain=0.4))

        assert halved.score < strong.score / 1.5

    def test_cost_counts_against_a_lead(self) -> None:
        cheap = LeadScorer().score(lead(cost=0.0))
        dear = LeadScorer().score(lead(cost=1.0))

        assert dear.score < cheap.score

    def test_a_free_lead_is_not_infinitely_attractive(self) -> None:
        """Cost is subtracted, not divided; zero cost must not blow up."""
        scored = LeadScorer().score(lead(cost=0.0))

        assert scored.score <= 1.0

    def test_low_reliability_discounts_a_lead(self) -> None:
        high = LeadScorer().score(lead(source_reliability=SourceReliability.HIGH))
        low = LeadScorer().score(lead(source_reliability=SourceReliability.LOW))

        assert low.score < high.score

    def test_an_ai_suggestion_carries_no_support_of_its_own(self) -> None:
        """Still a lead — a model may propose where to look — but it earns
        its place from the other factors rather than from being suggested."""
        suggested = LeadScorer().score(
            lead(source_reliability=SourceReliability.NOT_A_SOURCE)
        )
        observed = LeadScorer().score(lead(source_reliability=SourceReliability.HIGH))

        assert suggested.score < observed.score

    def test_an_unsupported_lead_is_penalised(self) -> None:
        """A lead with no evidence behind it is a guess."""
        supported = LeadScorer().score(lead(evidence_ids=["ev-1"]))
        guessed = LeadScorer().score(lead(evidence_ids=[]))

        assert guessed.score < supported.score

    def test_a_seed_is_not_penalised_for_citing_no_evidence(self) -> None:
        """Its lack of citations is what a seed is, not a weakness in it."""
        seeded = LeadScorer().score(lead(evidence_ids=[], is_seed=True))
        guessed = LeadScorer().score(lead(evidence_ids=[], is_seed=False))

        assert seeded.score > guessed.score
        assert "unsupported" not in {name for name, _ in seeded.factors}

    def test_depth_compounds_against_a_lead(self) -> None:
        """Each hop multiplies the chance an earlier wrong step carried us off."""
        near = LeadScorer().score(lead(depth=1))
        far = LeadScorer().score(lead(depth=3))

        assert far.score < near.score

    def test_every_term_is_named_in_the_result(self) -> None:
        """A decision an operator cannot argue with is one they must accept."""
        scored = LeadScorer().score(lead(depth=1, evidence_ids=[]))

        names = {name for name, _ in scored.factors}
        assert "identity relevance" in names
        assert "cost" in names
        assert "unsupported" in names
        assert "depth 1" in names

    def test_factors_out_of_range_are_clamped_rather_than_rejected(self) -> None:
        """Losing an observation over an arithmetic detail helps nobody."""
        scored = LeadScorer().score(lead(information_gain=1.8))

        assert 0.0 <= scored.score <= 1.0

    def test_the_explanation_names_what_carried_the_lead(self) -> None:
        scored = LeadScorer().score(
            lead(identity_relevance=0.95, evidence_confidence=0.7, information_gain=0.7)
        )

        assert scored.decision is Decision.EXPAND
        assert "tied to the subject" in scored.explanation

    def test_a_firm_identity_link_alone_does_not_carry_a_weak_lead(self) -> None:
        """Being certainly about the subject is not a reason to fetch something
        thinly supported that would tell us little."""
        scored = LeadScorer().score(
            lead(identity_relevance=0.95, evidence_confidence=0.5, information_gain=0.5)
        )

        assert scored.decision is Decision.PRUNE
        assert scored.prune_reason is PruneReason.LOW_SCORE


class TestPlanning:
    def test_leads_are_ordered_best_first(self) -> None:
        """Taking them as they arrive spends the budget on whatever came first."""
        plan = ExpansionEngine().plan(
            [
                lead(target="https://weak.example", information_gain=0.3),
                lead(target="https://strong.example", information_gain=0.95),
            ]
        )

        assert plan.expand[0].lead.target == "https://strong.example"

    def test_the_same_target_is_followed_once(self) -> None:
        plan = ExpansionEngine().plan(
            [lead(target="https://a.example"), lead(target="https://a.example")]
        )

        assert len(plan.expand) == 1

    def test_deduplication_keeps_the_firmer_link(self) -> None:
        plan = ExpansionEngine().plan(
            [
                lead(target="https://a.example", identity_relevance=0.4),
                lead(target="https://a.example", identity_relevance=0.95),
            ]
        )

        assert plan.expand[0].lead.identity_relevance == 0.95

    def test_deduplication_merges_the_evidence_behind_both(self) -> None:
        """Two collectors reaching one page independently is corroboration."""
        plan = ExpansionEngine().plan(
            [
                lead(
                    target="https://a.example",
                    identity_relevance=0.95,
                    evidence_ids=["ev-1"],
                ),
                lead(
                    target="https://a.example",
                    identity_relevance=0.4,
                    evidence_ids=["ev-2"],
                ),
            ]
        )

        assert set(plan.expand[0].lead.evidence_ids) == {"ev-1", "ev-2"}

    def test_an_out_of_scope_lead_is_refused_before_scoring(self) -> None:
        """A tidy number for something nobody authorized invites weighing it."""
        engine = ExpansionEngine(in_scope=lambda target: "allowed" in target)

        plan = engine.plan([lead(target="https://forbidden.example")])

        assert plan.pruned[0].prune_reason is PruneReason.OUT_OF_SCOPE
        assert plan.pruned[0].score == 0.0

    def test_an_already_followed_lead_is_not_followed_again(self) -> None:
        engine = ExpansionEngine(seen={"fetch_url:https://a.example"})

        plan = engine.plan([lead(target="https://a.example")])

        assert plan.pruned[0].prune_reason is PruneReason.ALREADY_SEEN

    def test_following_a_lead_marks_it_seen(self) -> None:
        """So a second round does not rediscover and redo the same work."""
        engine = ExpansionEngine()
        engine.plan([lead(target="https://a.example")])

        second = engine.plan([lead(target="https://a.example")])

        assert second.pruned[0].prune_reason is PruneReason.ALREADY_SEEN

    def test_every_lead_lands_in_exactly_one_bucket(self) -> None:
        """A lead that vanished is one nobody can ask about later."""
        plan = ExpansionEngine().plan(
            [
                lead(target="https://good.example"),
                lead(target="https://weak.example", identity_relevance=0.1),
            ]
        )

        assert plan.considered == 2


class TestBudgetInteraction:
    def test_an_unaffordable_lead_is_deferred_not_pruned(self) -> None:
        """Pruned means judged not worth it. Deferred means we ran out."""
        engine = ExpansionEngine(budget=BudgetEngine(BudgetLimits(max_fetches=0)))

        plan = engine.plan([lead()])

        assert plan.deferred[0].decision is Decision.DEFER
        assert plan.pruned == []

    def test_a_deferred_lead_keeps_the_score_it_earned(self) -> None:
        engine = ExpansionEngine(budget=BudgetEngine(BudgetLimits(max_fetches=0)))

        plan = engine.plan([lead()])

        assert plan.deferred[0].score > 0

    def test_a_deferred_lead_is_counted_as_a_refusal(self) -> None:
        budget = BudgetEngine(BudgetLimits(max_fetches=0))
        ExpansionEngine(budget=budget).plan([lead()])

        assert budget.report().refusals == 1

    def test_a_search_lead_is_charged_against_searches(self) -> None:
        """Asked in the currency it would actually be paid in."""
        engine = ExpansionEngine(
            budget=BudgetEngine(BudgetLimits(max_searches=0, max_fetches=10))
        )

        plan = engine.plan(
            [lead(kind=LeadKind.SEARCH, target="erkan şahin employer")]
        )

        assert len(plan.deferred) == 1

    def test_an_unmetered_run_follows_everything_worth_following(self) -> None:
        plan = ExpansionEngine().plan([lead()])

        assert len(plan.expand) == 1
        assert plan.deferred == []


class TestDerivation:
    """Leads are read from what the investigation holds, never invented."""

    def _graph(self) -> KnowledgeGraph:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        handle = graph.add_node(NodeType.USERNAME, "erkan", is_seed=True)
        site = graph.add_node(
            NodeType.WEBSITE, "https://erkan.example", evidence_ids=["ev-1"]
        )
        graph.add_edge(person, site, RelationType.OWNS_WEBSITE, evidence_ids=["ev-1"])
        del handle
        return graph

    def test_actionable_nodes_become_leads(self) -> None:
        leads = leads_from_graph(self._graph())

        kinds = {item.kind for item in leads}
        assert LeadKind.USERNAME in kinds
        assert LeadKind.FETCH_URL in kinds

    def test_a_node_nothing_can_act_on_produces_no_lead(self) -> None:
        """An organization is a fact about the subject, not somewhere to go."""
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])

        assert leads_from_graph(graph) == []

    def test_a_leads_confidence_is_read_from_the_node(self) -> None:
        """Inflating it here would let a thin observation licence a firm hop."""
        graph = KnowledgeGraph("inv-1")
        graph.add_node(
            NodeType.WEBSITE,
            "https://weak.example",
            evidence_ids=["ev-1"],
            confidence=0.3,
        )

        assert leads_from_graph(graph)[0].evidence_confidence == 0.3

    def test_a_seed_node_is_trusted_to_be_the_subject(self) -> None:
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.USERNAME, "erkan", is_seed=True)

        assert leads_from_graph(graph)[0].identity_relevance > 0.9

    def test_a_seed_node_sits_at_depth_zero(self) -> None:
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.USERNAME, "erkan", is_seed=True)

        assert leads_from_graph(graph)[0].depth == 0

    def test_a_seed_counts_as_supported_despite_citing_nothing(self) -> None:
        """A seed has no evidence because the operator asserted it. Treating
        that absence as weakness would penalise the firmest link we have."""
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.USERNAME, "erkan", is_seed=True)

        derived = leads_from_graph(graph)[0]
        assert derived.evidence_ids == []
        assert derived.is_supported is True

    def test_a_seed_the_operator_supplied_is_actually_followed(self) -> None:
        """The regression that motivated the seed carve-out: a handle the
        operator typed in was being pruned as not worth the cost."""
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.USERNAME, "erkanx", is_seed=True)

        scored = LeadScorer().score(leads_from_graph(graph)[0])

        assert scored.decision is Decision.EXPAND

    def test_a_seed_outranks_a_derived_lead(self) -> None:
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.USERNAME, "erkanx", is_seed=True)
        graph.add_node(
            NodeType.WEBSITE,
            "https://erkan.example",
            evidence_ids=["ev-1"],
            confidence=0.85,
        )

        plan = ExpansionEngine().plan(leads_from_graph(graph))

        assert plan.expand[0].lead.is_seed is True

    def test_an_already_worked_node_produces_no_lead(self) -> None:
        """A node followed and found empty must not be redone every round."""
        graph = self._graph()
        worked = {node.key for node in graph.nodes(node_type=NodeType.USERNAME)}

        leads = leads_from_graph(graph, worked=worked)

        assert LeadKind.USERNAME not in {item.kind for item in leads}

    def test_unknown_gaps_become_searches(self) -> None:
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        report = GapEngine().analyse(graph)

        leads = leads_from_gaps(report, subject="Erkan Şahin")

        assert leads
        assert all(item.kind is LeadKind.SEARCH for item in leads)

    def test_a_gap_derived_lead_cites_no_evidence(self) -> None:
        """A gap is the absence of evidence; a lead from one is a guess."""
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        report = GapEngine().analyse(graph)

        leads = leads_from_gaps(report, subject="Erkan Şahin")

        assert all(not item.is_supported for item in leads)

    def test_a_gap_search_carries_real_ambiguity(self) -> None:
        """A query returns whoever matches it, including other people."""
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        report = GapEngine().analyse(graph)

        leads = leads_from_gaps(report, subject="Erkan Şahin")

        assert all(item.ambiguity > 0 for item in leads)

    def test_no_subject_produces_no_searches(self) -> None:
        """A search for nothing is worse than not searching."""
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        report = GapEngine().analyse(graph)

        assert leads_from_gaps(report, subject="  ") == []

    def test_only_unknown_gaps_produce_expansion_leads(self) -> None:
        """A weak finding wants verification, which is not an expansion."""
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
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
        report = GapEngine().analyse(graph)

        areas = {item.origin for item in leads_from_gaps(report, subject="Erkan")}

        assert not any("employment" in origin for origin in areas)


class TestPlanReporting:
    def test_prune_reasons_are_counted(self) -> None:
        plan = ExpansionEngine().plan(
            [
                lead(target="https://a.example", identity_relevance=0.1),
                lead(target="https://b.example", identity_relevance=0.1),
                lead(target="https://c.example", ambiguity=0.9),
            ]
        )

        counts = plan.pruned_by_reason()
        assert counts[PruneReason.WEAK_IDENTITY_LINK] == 2
        assert counts[PruneReason.AMBIGUOUS] == 1

    def test_an_empty_plan_reports_itself_as_empty(self) -> None:
        plan = ExpansionEngine().plan([lead(identity_relevance=0.1)])

        assert plan.is_empty is True
        assert len(plan) == 0

    def test_a_scored_lead_describes_its_full_reasoning(self) -> None:
        described = LeadScorer().score(lead()).describe()

        assert any("identity relevance" in line for line in described)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (LeadKind.FETCH_URL, "fetch_url"),
        (LeadKind.SEARCH, "search"),
        (LeadKind.USERNAME, "username"),
    ],
)
def test_lead_kinds_serialize_to_their_report_names(
    kind: LeadKind, expected: str
) -> None:
    assert kind.value == expected
