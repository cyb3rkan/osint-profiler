"""What the investigation planner must get right.

The planner exists to catch what the expansion engine cannot: an investigation
following cheap attractive leads into an area it already understands, while the
area that would change the picture sits blank because nothing cheap points at
it. So the ordering rules — value over cost, identity over everything, conflicts
over gaps — are what these tests hold.
"""

from __future__ import annotations

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits
from osint_profiler.core.expansion.model import LeadKind
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.gaps.model import Gap, GapKind, GapPriority, GapReport
from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.planner.engine import InvestigationPlanner
from osint_profiler.core.planner.model import ActionKind, Blocker

SUBJECT = "Erkan Şahin"


def gap(
    area: str,
    kind: GapKind = GapKind.UNKNOWN,
    priority: GapPriority = GapPriority.MEDIUM,
    **kwargs: object,
) -> Gap:
    return Gap(
        area=area,
        kind=kind,
        priority=priority,
        detail=kwargs.pop("detail", "nothing found"),  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


def report(*gaps: Gap, covered: list[str] | None = None) -> GapReport:
    return GapReport(gaps=list(gaps), covered_areas=covered or [])


class TestActionKinds:
    """The work a gap calls for depends on what kind of gap it is."""

    def test_an_unknown_calls_for_discovery(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("employment")), subject=SUBJECT
        )

        assert plan.actions[0].action.kind is ActionKind.DISCOVER

    def test_a_weak_claim_calls_for_verification_not_more_searching(self) -> None:
        """More searching in the same direction does not shore up a claim."""
        plan = InvestigationPlanner().plan(
            report(gap("employment", GapKind.WEAK, value="Example Corp")),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.kind is ActionKind.VERIFY

    def test_an_unverified_claim_also_calls_for_verification(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("employment", GapKind.UNVERIFIED, value="Example Corp")),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.kind is ActionKind.VERIFY

    def test_a_conflict_calls_for_resolution(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("location", GapKind.CONFLICTING, value="location")),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.kind is ActionKind.RESOLVE

    def test_a_verification_searches_for_the_claim_itself(self) -> None:
        """So a second source can corroborate or contradict the actual value."""
        plan = InvestigationPlanner().plan(
            report(gap("employment", GapKind.WEAK, value="Example Corp")),
            subject=SUBJECT,
        )

        assert "Example Corp" in plan.actions[0].action.leads[0].target


class TestOrdering:
    def test_a_conflict_outranks_an_unknown_of_the_same_area(self) -> None:
        """A wrong fact in a report is worse than a missing one."""
        plan = InvestigationPlanner().plan(
            report(
                gap("location", GapKind.UNKNOWN),
                gap("employment", GapKind.CONFLICTING, value="employer"),
            ),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.kind is ActionKind.RESOLVE

    def test_identity_work_outranks_an_equal_gap_elsewhere(self) -> None:
        """Everything else is worthless attached to the wrong person."""
        plan = InvestigationPlanner().plan(
            report(
                gap("publications", GapKind.UNKNOWN, GapPriority.HIGH),
                gap("identity", GapKind.UNKNOWN, GapPriority.HIGH),
            ),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.area == "identity"

    def test_identity_outranks_digital_presence_rather_than_tying(self) -> None:
        """A plan whose top two lines score identically tells an operator
        nothing about which to do first."""
        plan = InvestigationPlanner().plan(
            report(
                gap("digital_presence", GapKind.UNKNOWN, GapPriority.HIGH),
                gap("identity", GapKind.UNKNOWN, GapPriority.HIGH),
            ),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.area == "identity"
        assert plan.actions[0].priority > plan.actions[1].priority

    def test_an_overridden_lift_applies_to_every_identity_area(self) -> None:
        """A caller who set one weight did not ask for a per-area split."""
        planner = InvestigationPlanner(identity_lift=1.5)

        plan = planner.plan(
            report(
                gap("digital_presence", GapKind.UNKNOWN, GapPriority.HIGH),
                gap("identity", GapKind.UNKNOWN, GapPriority.HIGH),
            ),
            subject=SUBJECT,
        )

        lifts = {
            value
            for item in plan.actions
            for name, value in item.factors
            if name == "identity work"
        }
        assert lifts == {1.5}

    def test_a_high_priority_gap_outranks_a_low_one(self) -> None:
        plan = InvestigationPlanner().plan(
            report(
                gap("publications", GapKind.UNKNOWN, GapPriority.LOW),
                gap("employment", GapKind.UNKNOWN, GapPriority.HIGH),
            ),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.area == "employment"

    def test_cost_does_not_dominate_the_ranking(self) -> None:
        """A planner ranked by cost is an expansion engine with extra steps."""
        planner = InvestigationPlanner()
        valuable = planner.plan(
            report(gap("employment", GapKind.CONFLICTING, GapPriority.HIGH,
                       value="employer")),
            subject=SUBJECT,
        )
        cheap = planner.plan(
            report(gap("publications", GapKind.UNVERIFIED, GapPriority.LOW)),
            subject=SUBJECT,
        )

        assert valuable.actions[0].priority > cheap.actions[0].priority

    def test_an_unverified_gap_ranks_below_an_unknown(self) -> None:
        plan = InvestigationPlanner().plan(
            report(
                gap("employment", GapKind.UNVERIFIED, GapPriority.MEDIUM,
                    value="Example Corp"),
                gap("education", GapKind.UNKNOWN, GapPriority.MEDIUM),
            ),
            subject=SUBJECT,
        )

        assert plan.actions[0].action.area == "education"

    def test_every_ranking_names_its_terms(self) -> None:
        """A ranking an operator cannot argue with is one they must accept."""
        plan = InvestigationPlanner().plan(
            report(gap("identity")), subject=SUBJECT
        )

        names = {name for name, _ in plan.actions[0].factors}
        assert "value" in names
        assert "feasibility" in names
        assert "cost" in names


class TestBlocking:
    def test_no_subject_blocks_every_gap_action(self) -> None:
        """An area with no way in is one the operator has to unstick."""
        plan = InvestigationPlanner().plan(report(gap("employment")), subject="")

        assert plan.actions[0].action.blocker is Blocker.NO_STARTING_POINT

    def test_a_blocked_action_is_still_ranked_and_shown(self) -> None:
        """Filtering it out hides the most useful instruction in the plan."""
        plan = InvestigationPlanner().plan(report(gap("identity")), subject="")

        assert len(plan) == 1
        assert plan.next_actions == []
        assert len(plan.blocked) == 1

    def test_a_blocked_action_carries_a_remedy(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("employment", suggestion="Check public profiles.")),
            subject="",
        )

        assert plan.blocked[0].action.remedy == "Check public profiles."

    def test_a_blocked_action_falls_back_to_a_generic_remedy(self) -> None:
        plan = InvestigationPlanner().plan(report(gap("employment")), subject="")

        assert "seed" in plan.blocked[0].action.remedy

    def test_an_unaffordable_action_is_blocked_on_budget(self) -> None:
        planner = InvestigationPlanner(
            budget=BudgetEngine(BudgetLimits(max_searches=0))
        )

        plan = planner.plan(report(gap("employment")), subject=SUBJECT)

        assert plan.actions[0].action.blocker is Blocker.BUDGET

    def test_a_budget_block_suggests_raising_it(self) -> None:
        planner = InvestigationPlanner(
            budget=BudgetEngine(BudgetLimits(max_searches=0))
        )

        plan = planner.plan(report(gap("employment")), subject=SUBJECT)

        assert "budget" in plan.blocked[0].action.remedy.lower()

    def test_an_affordable_action_is_not_blocked(self) -> None:
        planner = InvestigationPlanner(
            budget=BudgetEngine(BudgetLimits(max_searches=10))
        )

        plan = planner.plan(report(gap("employment")), subject=SUBJECT)

        assert plan.actions[0].action.blocker is None

    def test_blockers_are_counted_by_reason(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("employment"), gap("education")), subject=""
        )

        assert plan.blockers()[Blocker.NO_STARTING_POINT] == 2


class TestExpansionActions:
    def _graph(self) -> KnowledgeGraph:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, SUBJECT, is_seed=True)
        graph.add_node(NodeType.USERNAME, "erkanx", is_seed=True)
        site = graph.add_node(
            NodeType.WEBSITE, "https://erkan.example", evidence_ids=["ev-1"]
        )
        graph.add_edge(person, site, RelationType.OWNS_WEBSITE, evidence_ids=["ev-1"])
        return graph

    def test_known_nodes_produce_expansion_work(self) -> None:
        plan = InvestigationPlanner().plan(
            report(), graph=self._graph(), subject=SUBJECT
        )

        assert any(
            item.action.kind is ActionKind.EXPAND for item in plan.actions
        )

    def test_nodes_of_one_type_are_batched_into_one_action(self) -> None:
        """An operator wants 'look up the three handles', not three lines."""
        graph = KnowledgeGraph("inv-1")
        for handle in ("erkanx", "erkan_s", "esahin"):
            graph.add_node(NodeType.USERNAME, handle, is_seed=True)

        plan = InvestigationPlanner().plan(report(), graph=graph, subject=SUBJECT)

        handles = [
            item
            for item in plan.actions
            if item.action.leads
            and item.action.leads[0].kind is LeadKind.USERNAME
        ]
        assert len(handles) == 1
        assert len(handles[0].action.leads) == 3

    def test_a_batched_objective_counts_what_it_covers(self) -> None:
        graph = KnowledgeGraph("inv-1")
        for handle in ("erkanx", "erkan_s"):
            graph.add_node(NodeType.USERNAME, handle, is_seed=True)

        plan = InvestigationPlanner().plan(report(), graph=graph, subject=SUBJECT)

        assert "2 known handles" in plan.actions[0].action.objective

    def test_a_single_node_reads_as_singular(self) -> None:
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.USERNAME, "erkanx", is_seed=True)

        plan = InvestigationPlanner().plan(report(), graph=graph, subject=SUBJECT)

        assert "1 known handle" in plan.actions[0].action.objective

    def test_already_worked_nodes_produce_no_action(self) -> None:
        graph = self._graph()
        worked = {node.key for node in graph.nodes()}

        plan = InvestigationPlanner().plan(
            report(), graph=graph, subject=SUBJECT, worked=worked
        )

        assert plan.actions == []

    def test_expansion_from_a_firm_anchor_outranks_a_weak_one(self) -> None:
        firm = KnowledgeGraph("inv-1")
        firm.add_node(NodeType.USERNAME, "erkanx", is_seed=True)

        weak = KnowledgeGraph("inv-2")
        weak.add_node(
            NodeType.USERNAME, "erkanx", evidence_ids=["ev-1"], confidence=0.35
        )

        planner = InvestigationPlanner()
        strong_plan = planner.plan(report(), graph=firm, subject=SUBJECT)
        weak_plan = planner.plan(report(), graph=weak, subject=SUBJECT)

        assert strong_plan.actions[0].priority > weak_plan.actions[0].priority


class TestPlanShape:
    def test_a_covered_investigation_has_nothing_left_to_do(self) -> None:
        plan = InvestigationPlanner().plan(
            report(covered=["identity", "employment"]), subject=SUBJECT
        )

        assert plan.is_complete is True
        assert plan.settled_areas == ["identity", "employment"]

    def test_an_investigation_that_cannot_start_is_stuck_not_finished(self) -> None:
        """Waiting on an operator is a different state from being done."""
        plan = InvestigationPlanner().plan(report(gap("identity")), subject="")

        assert plan.is_stuck is True
        assert plan.is_complete is False

    def test_an_investigation_with_work_to_do_is_not_stuck(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("identity")), subject=SUBJECT
        )

        assert plan.is_stuck is False

    def test_actions_group_by_kind(self) -> None:
        plan = InvestigationPlanner().plan(
            report(
                gap("employment", GapKind.UNKNOWN),
                gap("location", GapKind.CONFLICTING, value="location"),
            ),
            subject=SUBJECT,
        )

        grouped = plan.by_kind()
        assert ActionKind.DISCOVER in grouped
        assert ActionKind.RESOLVE in grouped

    def test_an_action_describes_its_full_reasoning(self) -> None:
        plan = InvestigationPlanner().plan(report(gap("identity")), subject="")

        described = plan.actions[0].describe()
        assert any("blocked" in line for line in described)
        assert any("remedy" in line for line in described)


class TestObjectiveWording:
    """An action names what it would establish, not what it would find."""

    def test_an_objective_does_not_promise_a_result(self) -> None:
        """'Find the employer' reads its own failure as the subject hiding."""
        plan = InvestigationPlanner().plan(
            report(gap("employment")), subject=SUBJECT
        )

        objective = plan.actions[0].action.objective
        assert objective.startswith("search for")
        assert "find" not in objective.lower()

    def test_a_verification_says_it_wants_a_second_source(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("employment", GapKind.WEAK, value="Example Corp")),
            subject=SUBJECT,
        )

        assert "second, independent source" in plan.actions[0].action.objective

    def test_a_resolution_says_it_wants_a_third_source(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("location", GapKind.CONFLICTING, value="location")),
            subject=SUBJECT,
        )

        assert "third source" in plan.actions[0].action.objective

    def test_objectives_read_as_prose_not_storage_keys(self) -> None:
        plan = InvestigationPlanner().plan(
            report(gap("technical_footprint")), subject=SUBJECT
        )

        assert "technical_footprint" not in plan.actions[0].action.objective


class TestEndToEnd:
    def test_a_real_gap_report_produces_a_usable_plan(self) -> None:
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.PERSON, SUBJECT, is_seed=True)
        graph.add_node(NodeType.USERNAME, "erkanx", is_seed=True)

        gaps = GapEngine().analyse(graph)
        plan = InvestigationPlanner().plan(gaps, graph=graph, subject=SUBJECT)

        assert plan.next_actions
        assert plan.next_actions[0].action.area in {"identity", "digital_presence"}

    def test_the_plan_traces_back_to_the_gaps_that_produced_it(self) -> None:
        graph = KnowledgeGraph("inv-1")
        graph.add_node(NodeType.PERSON, SUBJECT, is_seed=True)
        gaps = GapEngine().analyse(graph)

        plan = InvestigationPlanner().plan(gaps, subject=SUBJECT)

        areas = {item.action.area for item in plan.actions}
        assert areas <= {g.area for g in gaps.gaps}
