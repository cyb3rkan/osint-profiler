"""What an investigation should do next, and why that rather than something else.

The expansion engine answers a narrower question than this one. It takes leads
that already exist and decides which are worth following — good judgement about
options someone else assembled. The planner decides what the investigation is
*trying to find out*, which is what determines whether those options were the
right ones to have.

The distinction matters because the two can disagree productively. An
investigation with a firmly-established employer and nothing at all on the
subject's technical footprint has cheap, attractive leads pointing at the
employer — more pages about a company we already understand — and nothing
cheap pointing at the gap. Expansion alone follows the cheap leads and the
report comes back deep in one area and blank in another. The planner is what
notices that the blank area is the one worth spending on.

So actions are ranked by **what closing them would do to the picture**, not by
what they cost. Three things go into that:

**Value.** How much the investigation improves if this succeeds. A missing
identity anchor is worth more than a missing hobby, because everything
downstream depends on the first and nothing depends on the second.

**Feasibility.** How likely it is to work at all. An area with no handle to
search from is not made findable by wanting it more.

**Cost.** What it consumes. Present, but deliberately the weakest of the three:
a planner that ranked by cost would be an expansion engine with extra steps.

One rule governs the output: **an action names what it would establish, not
what it would find.** "Search for the subject's employer" is honest; "find the
subject's employer" promises a result no search can guarantee, and an operator
reading a plan of promises will read its failures as the subject having
something to hide.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.expansion.model import Lead


class ActionKind(StrEnum):
    """What kind of work an action represents.

    The split is by *purpose* rather than by mechanism: two searches can be a
    discovery and a verification, and an operator deciding where to spend
    needs to know which.
    """

    #: Look for something the investigation has nothing on.
    DISCOVER = "discover"
    #: Find a second, independent source for something already claimed.
    VERIFY = "verify"
    #: Settle a disagreement between sources.
    RESOLVE = "resolve"
    #: Work outward from something already established.
    EXPAND = "expand"


class Blocker(StrEnum):
    """Why an otherwise sensible action cannot be taken.

    Named rather than left as prose so a plan can say "this investigation is
    stuck for want of a seed" instead of quietly returning a shorter list.
    """

    #: Nothing in the investigation gives this action something to work from.
    NO_STARTING_POINT = "no_starting_point"
    #: No collector or provider registered that could do it.
    NO_CAPABILITY = "no_capability"
    #: The run cannot afford it.
    BUDGET = "budget"
    #: Outside what the engagement authorizes.
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(slots=True)
class Action:
    """One thing the investigation could do next.

    `leads` holds the concrete work — the searches, fetches and lookups that
    would carry the action out. An action with none is a question the
    investigation cannot currently ask, which is worth reporting rather than
    hiding: it tells an operator what seed would unstick the run.
    """

    kind: ActionKind
    #: What this would establish, phrased as work rather than as a result.
    objective: str
    #: The intelligence area it serves.
    area: str
    #: Concrete work that would carry it out.
    leads: list[Lead] = field(default_factory=list)

    #: How much the picture improves if this succeeds, 0.0–1.0.
    value: float = 0.5
    #: How likely it is to work at all, 0.0–1.0.
    feasibility: float = 0.5
    #: What it would consume, 0.0–1.0 in budget terms.
    cost: float = 0.1

    #: What stops this, if anything does.
    blocker: Blocker | None = None
    #: What would unblock it, in a line an operator can act on.
    remedy: str = ""

    @property
    def is_actionable(self) -> bool:
        """Whether the investigation can actually carry this out now."""
        return self.blocker is None and bool(self.leads)

    def describe(self) -> str:
        return f"{self.kind.value}: {self.objective}"


@dataclass(frozen=True, slots=True)
class RankedAction:
    """An action with its priority and the arithmetic behind it."""

    action: Action
    priority: float
    #: Named contributions, so a ranking can be argued with rather than
    #: merely accepted.
    factors: list[tuple[str, float]] = field(default_factory=list)
    #: One sentence saying why this ranks where it does.
    rationale: str = ""

    @property
    def is_actionable(self) -> bool:
        return self.action.is_actionable

    def describe(self) -> list[str]:
        lines = [
            self.action.describe(),
            f"  priority {self.priority:.2f} — {self.rationale}",
        ]
        lines.extend(f"    {name}: {value:+.2f}" for name, value in self.factors)
        if self.action.blocker is not None:
            lines.append(f"    blocked: {self.action.blocker.value}")
            if self.action.remedy:
                lines.append(f"    remedy: {self.action.remedy}")
        return lines


@dataclass(slots=True)
class Plan:
    """What the investigation should do next, in order.

    Blocked actions are carried alongside the actionable ones rather than
    filtered out. A plan that silently omits what it cannot do looks like a
    complete plan for a smaller investigation, and the operator never learns
    that one more seed would open four more lines of enquiry.
    """

    actions: list[RankedAction] = field(default_factory=list)
    #: Areas already covered well enough to need nothing. Kept so a short plan
    #: reads as "little left to do" rather than "the planner found nothing".
    settled_areas: list[str] = field(default_factory=list)

    @property
    def next_actions(self) -> list[RankedAction]:
        """What can actually be done now, best first."""
        return [item for item in self.actions if item.is_actionable]

    @property
    def blocked(self) -> list[RankedAction]:
        """What is worth doing but cannot currently be done."""
        return [item for item in self.actions if not item.is_actionable]

    @property
    def is_stuck(self) -> bool:
        """Whether there is work worth doing that nothing can currently start.

        Distinct from an empty plan: an investigation with nothing left to do
        is finished, and one that is blocked is waiting for an operator.
        """
        return not self.next_actions and bool(self.blocked)

    @property
    def is_complete(self) -> bool:
        """Whether the planner found nothing left worth doing."""
        return not self.actions

    def by_kind(self) -> dict[ActionKind, list[RankedAction]]:
        grouped: dict[ActionKind, list[RankedAction]] = {}
        for item in self.actions:
            grouped.setdefault(item.action.kind, []).append(item)
        return grouped

    def blockers(self) -> dict[Blocker, int]:
        """How many actions each blocker accounts for."""
        counts: dict[Blocker, int] = {}
        for item in self.blocked:
            blocker = item.action.blocker
            if blocker is not None:
                counts[blocker] = counts.get(blocker, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self.actions)
