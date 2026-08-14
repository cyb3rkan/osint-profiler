"""Turning the state of an investigation into an ordered list of next actions.

The engine reads three things — the gaps, the graph, and what the run can
afford — and produces actions ranked by what closing them would do to the
picture. It invents no intelligence: every action traces back to a gap the gap
engine found or a node the graph already holds.

The ranking is deliberately **not** the expansion engine's arithmetic reused.
Expansion asks "is this lead worth its cost?", which is the right question about
an option already on the table. The planner asks "what is this investigation
missing?", and cost is close to irrelevant to that: an area with no cheap way in
is not less important for being expensive, it is just harder.

So the terms are weighted the other way round. Value dominates, feasibility
scales it — an important question nothing can answer is still unanswerable —
and cost applies a light touch at the end to separate otherwise-equal actions.

Three ordering rules follow from that and are worth stating outright:

**A conflict outranks a gap of the same area.** Sources disagreeing is a
positive signal that something is wrong, and a wrong fact in a report is worse
than a missing one.

**Identity work outranks everything.** Not because identity is interesting, but
because everything else is worthless if it is attached to the wrong person.

**A blocked action still gets ranked.** An operator needs to know that the most
valuable thing they could do is blocked for want of a seed — filtering it out
would hide the single most useful instruction the plan contains.
"""

from __future__ import annotations

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.expansion.derive import leads_from_graph
from osint_profiler.core.expansion.engine import RESOURCE_BY_KIND
from osint_profiler.core.expansion.model import Lead, LeadKind
from osint_profiler.core.gaps.model import Gap, GapKind, GapPriority, GapReport
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import SourceReliability
from osint_profiler.core.planner.model import (
    Action,
    ActionKind,
    Blocker,
    Plan,
    RankedAction,
)

#: How much each gap kind is worth closing. A conflict outranks an unknown of
#: the same priority: sources disagreeing is positive evidence that something
#: is wrong, and a wrong fact in a report is worse than a missing one.
VALUE_BY_KIND: dict[GapKind, float] = {
    GapKind.CONFLICTING: 0.95,
    GapKind.UNKNOWN: 0.75,
    GapKind.WEAK: 0.60,
    GapKind.UNVERIFIED: 0.35,
}

#: How much a gap's own priority scales its value.
PRIORITY_FACTOR: dict[GapPriority, float] = {
    GapPriority.HIGH: 1.0,
    GapPriority.MEDIUM: 0.75,
    GapPriority.LOW: 0.5,
}

#: What kind of work each gap kind calls for. A weak claim wants a second
#: source, not more searching in the same direction — the distinction is what
#: keeps the planner from proposing discovery for a problem verification solves.
ACTION_BY_GAP: dict[GapKind, ActionKind] = {
    GapKind.UNKNOWN: ActionKind.DISCOVER,
    GapKind.WEAK: ActionKind.VERIFY,
    GapKind.UNVERIFIED: ActionKind.VERIFY,
    GapKind.CONFLICTING: ActionKind.RESOLVE,
}

#: Areas whose failure invalidates everything else, and how much each is
#: lifted above its nominal value. Intelligence attached to the wrong person
#: is not intelligence, so anchoring work outranks the rest.
#:
#: The two are lifted differently on purpose. Identity is what an anchor *is*;
#: digital presence is where anchors are usually found. Lifting both equally
#: made them tie, and a plan whose top two lines score identically tells an
#: operator nothing about which to do first.
IDENTITY_LIFT_BY_AREA: dict[str, float] = {
    "identity": 1.25,
    "digital_presence": 1.1,
}

#: Default lift for identity work, used when a caller overrides it wholesale.
IDENTITY_LIFT = 1.25

#: How lightly cost counts. Deliberately small: a planner that ranked by cost
#: would be an expansion engine with extra steps.
COST_WEIGHT = 0.15

#: Feasibility for an action with concrete leads behind it.
FEASIBLE = 0.85

#: Feasibility for one that needs a search built from what we know. Lower
#: because a query returns whoever matches it, not necessarily the subject.
SEARCHABLE = 0.55

#: Feasibility for an action nothing can currently start.
BLOCKED = 0.1


class InvestigationPlanner:
    """Decides what an investigation should do next, and in what order."""

    def __init__(
        self,
        *,
        budget: BudgetEngine | None = None,
        identity_lift: float = IDENTITY_LIFT,
        cost_weight: float = COST_WEIGHT,
    ) -> None:
        self.budget = budget
        self.identity_lift = identity_lift
        self.cost_weight = cost_weight

    def plan(
        self,
        gaps: GapReport,
        *,
        graph: KnowledgeGraph | None = None,
        subject: str = "",
        worked: set[str] | None = None,
    ) -> Plan:
        """Rank what this investigation should do next.

        `worked` names graph nodes already followed, so an expansion action is
        not proposed for work the investigation has already done.
        """
        actions = [self._action_for(gap, subject=subject) for gap in gaps.gaps]

        if graph is not None:
            actions.extend(self._expansion_actions(graph, worked or set()))

        ranked = sorted(
            (self._rank(action) for action in actions),
            key=lambda item: item.priority,
            reverse=True,
        )

        return Plan(actions=ranked, settled_areas=list(gaps.covered_areas))

    # -- building actions --------------------------------------------------

    def _action_for(self, gap: Gap, *, subject: str) -> Action:
        """The work that would close one gap."""
        kind = ACTION_BY_GAP[gap.kind]
        leads = self._leads_for(gap, subject=subject)

        action = Action(
            kind=kind,
            objective=_objective(gap, kind),
            area=gap.area,
            leads=leads,
            value=VALUE_BY_KIND[gap.kind] * PRIORITY_FACTOR[gap.priority],
            feasibility=FEASIBLE if leads else BLOCKED,
            cost=max((lead.cost for lead in leads), default=0.0),
        )

        if not leads:
            action.blocker = Blocker.NO_STARTING_POINT
            action.remedy = gap.suggestion or (
                "Add a seed the investigation can work from."
            )
            return action

        if self.budget is not None:
            unaffordable = [
                lead
                for lead in leads
                if not self.budget.can_afford(RESOURCE_BY_KIND[lead.kind]).allowed
            ]
            if len(unaffordable) == len(leads):
                action.blocker = Blocker.BUDGET
                action.feasibility = BLOCKED
                action.remedy = "Raise the budget, or narrow the investigation."

        return action

    def _leads_for(self, gap: Gap, *, subject: str) -> list[Lead]:
        """Concrete work that would close a gap, or nothing if none exists.

        Returning nothing is a real answer. An area with no way in is one the
        operator has to unstick, and inventing a lead that cannot work would
        hide that from them.
        """
        if not subject.strip():
            return []

        area = gap.area.replace("_", " ")

        if gap.kind is GapKind.CONFLICTING:
            # A conflict wants a third source on the disputed attribute, not a
            # broad sweep of the area — the disagreement is already located.
            target = f"{subject} {gap.value or area}"
        elif gap.kind in (GapKind.WEAK, GapKind.UNVERIFIED):
            # Verification searches for the claim itself, so a second source
            # can corroborate or contradict the specific value.
            target = f"{subject} {gap.value}" if gap.value else f"{subject} {area}"
        else:
            target = f"{subject} {area}"

        return [
            Lead(
                kind=LeadKind.SEARCH,
                target=target,
                origin=gap.describe(),
                # Carries the gap's own evidence, so a verification action can
                # be traced to the claim it is meant to shore up.
                evidence_ids=list(gap.evidence_ids),
                evidence_confidence=PRIORITY_FACTOR[gap.priority],
                identity_relevance=SEARCHABLE,
                information_gain=VALUE_BY_KIND[gap.kind],
                source_reliability=SourceReliability.MEDIUM,
                cost=0.3,
                ambiguity=0.3,
                depth=1,
            )
        ]

    def _expansion_actions(
        self, graph: KnowledgeGraph, worked: set[str]
    ) -> list[Action]:
        """Work outward from what the graph already holds.

        One action per node type rather than per node: an operator deciding
        what to do next wants "look up the three handles we have", not three
        separate lines that differ only in a string.
        """
        by_kind: dict[LeadKind, list[Lead]] = {}
        for lead in leads_from_graph(graph, worked=worked):
            by_kind.setdefault(lead.kind, []).append(lead)

        actions: list[Action] = []
        for lead_kind, leads in by_kind.items():
            best = max(lead.identity_relevance for lead in leads)
            actions.append(
                Action(
                    kind=ActionKind.EXPAND,
                    objective=_expansion_objective(lead_kind, len(leads)),
                    area=_area_for(lead_kind),
                    leads=leads,
                    # Value from how firmly the strongest of them is tied to
                    # the subject: working outward from a firm anchor is worth
                    # more than working outward from a guess.
                    value=best * 0.7,
                    feasibility=FEASIBLE,
                    cost=min(lead.cost for lead in leads),
                )
            )

        return actions

    # -- ranking -----------------------------------------------------------

    def _rank(self, action: Action) -> RankedAction:
        """Score an action by what closing it would do to the picture."""
        factors: list[tuple[str, float]] = [
            ("value", action.value),
            ("feasibility", action.feasibility),
        ]

        priority = action.value * action.feasibility

        lift = self._lift_for(action.area)
        if lift is not None:
            # Not because identity is interesting: everything else is
            # worthless attached to the wrong person.
            priority *= lift
            factors.append(("identity work", lift))

        penalty = action.cost * self.cost_weight
        priority = max(0.0, priority - penalty)
        factors.append(("cost", -penalty))

        return RankedAction(
            action=action,
            priority=round(min(1.0, priority), 3),
            factors=factors,
            rationale=self._rationale(action),
        )

    def _lift_for(self, area: str) -> float | None:
        """How much this area's work is lifted, or None if it is not.

        A caller that overrode `identity_lift` gets their number applied to
        every identity area: they asked for one weight, so honouring the
        per-area split would silently ignore half of what they set.
        """
        if area not in IDENTITY_LIFT_BY_AREA:
            return None
        if self.identity_lift != IDENTITY_LIFT:
            return self.identity_lift
        return IDENTITY_LIFT_BY_AREA[area]

    def _rationale(self, action: Action) -> str:
        """One sentence saying why this ranks where it does."""
        if action.blocker is Blocker.NO_STARTING_POINT:
            return "worth doing, but nothing here gives it a starting point"
        if action.blocker is Blocker.BUDGET:
            return "worth doing, but the run cannot afford it"
        if action.area in IDENTITY_LIFT_BY_AREA:
            return "identity work; everything else depends on getting it right"
        if action.kind is ActionKind.RESOLVE:
            return "sources disagree, and a wrong fact is worse than a missing one"
        if action.kind is ActionKind.VERIFY:
            return "a claim resting on one source needs a second"
        return f"would fill a gap in {action.area.replace('_', ' ')}"


def _objective(gap: Gap, kind: ActionKind) -> str:
    """Say what an action would establish, not what it would find.

    The distinction is not pedantry. "Find the subject's employer" promises a
    result no search can guarantee, and an operator reading a plan of promises
    reads its failures as the subject having something to hide.
    """
    area = gap.area.replace("_", " ")

    if kind is ActionKind.RESOLVE:
        return f"look for a third source to settle the {area} disagreement"
    if kind is ActionKind.VERIFY:
        subject = gap.value or area
        return f"look for a second, independent source for {subject}"
    return f"search for public {area} evidence"


def _expansion_objective(kind: LeadKind, count: int) -> str:
    """Name a batch of expansion work in the operator's terms."""
    noun = {
        LeadKind.USERNAME: "handle",
        LeadKind.DOMAIN: "domain",
        LeadKind.FETCH_URL: "page",
        LeadKind.PROFILE: "profile",
        LeadKind.DOCUMENT: "document",
    }.get(kind, kind.value)
    plural = noun if count == 1 else f"{noun}s"
    return f"work outward from {count} known {plural}"


#: Which intelligence area each kind of expansion serves, so an expansion
#: action and a gap in the same area rank against each other rather than
#: appearing in the plan as unrelated work.
_AREA_BY_LEAD_KIND: dict[LeadKind, str] = {
    LeadKind.USERNAME: "identity",
    LeadKind.PROFILE: "digital_presence",
    LeadKind.FETCH_URL: "digital_presence",
    LeadKind.DOMAIN: "domains",
    LeadKind.DOCUMENT: "publications",
    LeadKind.SEARCH: "identity",
    LeadKind.IMAGE: "identity",
}


def _area_for(kind: LeadKind) -> str:
    return _AREA_BY_LEAD_KIND.get(kind, "identity")
