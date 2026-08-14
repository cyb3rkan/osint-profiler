"""What each investigation depth is allowed to spend by default.

Depth and budget are two names for nearly the same thing, and this module is
where that becomes concrete. QUICK is not "the same investigation, hurried" —
it is one with tighter ceilings, and the ceilings are what make it quick.

The prompt is explicit that **DEEP is bounded, not unlimited**. That constraint
is enforced here rather than left to an operator's judgement: DEEP's limits are
generous and they exist, which is the whole difference between an adaptive
investigation and one that runs until someone notices.

Numbers below are starting points, not measurements. They are deliberately
conservative — a ceiling that is too low produces a visible refusal an operator
can raise, while one that is too high produces a bill they discover afterwards.
The asymmetry is the reason for every value here.
"""

from __future__ import annotations

from osint_profiler.core.budget.model import BudgetLimits
from osint_profiler.core.models import InvestigationDepth

#: Per-depth defaults. Cost is left unset: money is the operator's ceiling to
#: choose, and a default dollar limit would either block a free local run or
#: silently authorize spending nobody asked for.
DEPTH_LIMITS: dict[InvestigationDepth, BudgetLimits] = {
    InvestigationDepth.QUICK: BudgetLimits(
        max_searches=10,
        max_fetches=20,
        max_ai_tokens=0,
        max_images=0,
        max_expansions=0,
        max_seconds=120.0,
        max_depth=1,
    ),
    InvestigationDepth.STANDARD: BudgetLimits(
        max_searches=50,
        max_fetches=100,
        max_ai_tokens=100_000,
        max_images=10,
        max_expansions=20,
        max_seconds=900.0,
        max_depth=2,
    ),
    InvestigationDepth.DEEP: BudgetLimits(
        max_searches=200,
        max_fetches=400,
        max_ai_tokens=500_000,
        max_images=40,
        max_expansions=100,
        max_seconds=3600.0,
        max_depth=4,
    ),
}


def limits_for(
    depth: InvestigationDepth, *, max_cost: float | None = None
) -> BudgetLimits:
    """The default ceilings for a depth, with the operator's cost limit applied.

    Cost is layered on separately because it is the one ceiling the operator
    sets directly (`--max-cost`), and it applies whatever depth they chose.
    """
    base = DEPTH_LIMITS[depth]
    if max_cost is None:
        return base

    return BudgetLimits(
        max_searches=base.max_searches,
        max_fetches=base.max_fetches,
        max_ai_tokens=base.max_ai_tokens,
        max_images=base.max_images,
        max_expansions=base.max_expansions,
        max_seconds=base.max_seconds,
        max_cost=max_cost,
        max_depth=base.max_depth,
    )


def describe(depth: InvestigationDepth) -> list[str]:
    """The depth's ceilings, in lines an operator can read.

    Used by the CLI to answer "what will this actually do?" before a run
    rather than after one.
    """
    limits = DEPTH_LIMITS[depth]
    return [
        f"searches      {_ceiling(limits.max_searches)}",
        f"fetches       {_ceiling(limits.max_fetches)}",
        f"AI tokens     {_ceiling(limits.max_ai_tokens)}",
        f"images        {_ceiling(limits.max_images)}",
        f"expansions    {_ceiling(limits.max_expansions)}",
        f"time          {_seconds(limits.max_seconds)}",
        f"max depth     {_ceiling(limits.max_depth)}",
    ]


def _ceiling(value: int | None) -> str:
    """Render a limit, keeping 'none allowed' distinct from 'unlimited'."""
    if value is None:
        return "unlimited"
    return f"{value:,}"


def _seconds(value: float | None) -> str:
    if value is None:
        return "unlimited"
    if value >= 60:
        return f"{value / 60:g} min"
    return f"{value:g}s"
