"""Enforcing what an investigation may spend.

The engine has one operation that matters and several that support it: ask
before the work, not after. `can_afford` is answered against an estimate of
what the proposed work will cost; `record` corrects that estimate once the work
is done. A design that only recorded would be an audit log with a budget's
name on it — every ceiling would be discovered one call too late.

Three decisions shape the rest:

**Cache hits are free and are not counted.** The cache exists so several
collectors arrive at one query and the provider is paid once. Charging each
consumer would make the cache invisible in the numbers and would exhaust a
budget on work nobody performed.

**Refusals are counted, not swallowed.** A run that stopped early because it
ran out of searches is a different object from one that finished. The count is
what lets a report say which it was, and an investigation that hits a ceiling
should end in BUDGET_EXHAUSTED rather than quietly returning less.

**Time is read, never accumulated.** Elapsed seconds come from the clock rather
than from summing durations, because work that runs concurrently would
otherwise appear to consume several seconds per second.

The engine holds no lock. Collectors run concurrently under asyncio, which is
single-threaded: a check and its record cannot be interleaved by another task
unless something awaits between them, and nothing here awaits.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from osint_profiler.core.budget.model import (
    BudgetDecision,
    BudgetError,
    BudgetLimits,
    BudgetOutcome,
    BudgetReport,
    Prices,
    Resource,
    ResourceStatus,
    Spend,
    require_amount,
)

#: Resources shown in a report even when nothing has consumed them. An operator
#: reading a budget wants to see that no AI tokens were spent, not to wonder
#: whether the row is missing because the count is zero or because the feature
#: never ran.
REPORTED_RESOURCES: tuple[Resource, ...] = (
    Resource.SEARCH,
    Resource.FETCH,
    Resource.AI_TOKENS,
    Resource.IMAGES,
    Resource.EXPANSIONS,
    Resource.TIME,
)


class BudgetEngine:
    """Tracks and enforces one investigation's resource ceilings."""

    def __init__(
        self,
        limits: BudgetLimits | None = None,
        *,
        prices: Prices | None = None,
        clock: Callable[[], float] = time.monotonic,
        already_spent: float = 0.0,
    ) -> None:
        self.limits = limits or BudgetLimits.unlimited()
        self.prices = prices or Prices()
        # Money that earlier runs took from this same ceiling.
        require_amount(already_spent, "already_spent")
        self.spend = Spend(cost=already_spent)
        # Injected so tests can advance time without sleeping, and so the
        # source of elapsed time is one thing rather than scattered calls.
        self._clock = clock
        self._started = clock()

    # -- asking ------------------------------------------------------------

    def can_afford(
        self,
        resource: Resource,
        units: float = 1.0,
        *,
        estimated_cost: float | None = None,
    ) -> BudgetDecision:
        """Whether `units` of `resource` may be consumed.

        Time is checked on every request regardless of the resource asked
        about: an investigation that has run past its deadline should stop at
        the next thing it tries to do, not only when it next checks the clock.
        """
        expired = self._time_check()
        if expired is not None:
            return expired

        cost = (
            estimated_cost
            if estimated_cost is not None
            else self.prices.cost_of(resource, units)
        )
        try:
            require_amount(units, "units")
            require_amount(cost, "cost")
        except ValueError:
            # Work whose size is unknown cannot be shown to fit under anything.
            return BudgetDecision(
                outcome=BudgetOutcome.COST_EXCEEDED,
                reason=(
                    f"the estimate for this {_label(resource)} request is not an amount: "
                    f"{_number(units)} unit(s), ${cost}"
                ),
                resource=resource,
            )

        limit = self.limits.limit_for(resource)
        used = self._used(resource)

        if limit is not None and used + units > limit:
            return BudgetDecision(
                outcome=BudgetOutcome.RESOURCE_EXHAUSTED,
                reason=(
                    f"{_label(resource)} limit reached: "
                    f"{_number(used)} of {_number(limit)} used, "
                    f"{_number(units)} more requested"
                ),
                resource=resource,
                remaining=max(0.0, limit - used),
            )

        if self.limits.max_cost is not None and self.spend.cost + cost > self.limits.max_cost:
            return BudgetDecision(
                outcome=BudgetOutcome.COST_EXCEEDED,
                reason=(
                    f"cost ceiling reached: ${self.spend.cost:.4f} spent of "
                    f"${self.limits.max_cost:.2f}, ${cost:.4f} more requested"
                ),
                resource=resource,
                estimated_cost=cost,
                remaining=max(0.0, self.limits.max_cost - self.spend.cost),
            )

        return BudgetDecision(
            outcome=BudgetOutcome.ALLOWED,
            estimated_cost=cost,
            remaining=None if limit is None else limit - used - units,
        )

    def _time_check(self) -> BudgetDecision | None:
        """Refuse everything once the clock has run out."""
        if self.limits.max_seconds is None:
            return None

        elapsed = self.elapsed
        if elapsed < self.limits.max_seconds:
            return None

        return BudgetDecision(
            outcome=BudgetOutcome.TIME_EXPIRED,
            reason=(
                f"time limit reached: {elapsed:.1f}s of "
                f"{self.limits.max_seconds:.1f}s elapsed"
            ),
            resource=Resource.TIME,
            remaining=0.0,
        )

    # -- recording ---------------------------------------------------------

    def record(
        self,
        resource: Resource,
        units: float = 1.0,
        *,
        cost: float | None = None,
        from_cache: bool = False,
    ) -> None:
        """Record work that was actually performed.

        `from_cache` records nothing at all. The point of the cache is that the
        work did not happen; counting it would spend a budget on requests no
        provider ever saw and would make the cache invisible in the numbers.

        `cost` overrides the configured price when the provider reported what
        it actually charged — a real charge is better evidence than our
        multiplication of an estimate.

        Raises ValueError for a figure that is not an amount, and leaves the
        total as it was: once added, a NaN would switch the ceiling off.
        """
        if from_cache:
            return

        actual = cost if cost is not None else self.prices.cost_of(resource, units)
        require_amount(units, "units")
        require_amount(actual, "cost")
        self.spend.add(resource, units, actual)

    def refuse(self) -> None:
        """Note that a request was turned down.

        Counted so a report can distinguish an investigation that finished
        from one that stopped early, which the results alone cannot show.
        """
        self.spend.refusals += 1

    def spend_on(
        self,
        resource: Resource,
        units: float = 1.0,
        *,
        estimated_cost: float | None = None,
    ) -> BudgetDecision:
        """Check and record in one step, for work whose cost is known upfront.

        Returns the decision; on refusal nothing is recorded and the refusal
        is counted. Convenient for the common case, but callers whose actual
        cost differs from the estimate should check first and record after.
        """
        decision = self.can_afford(resource, units, estimated_cost=estimated_cost)
        if decision.allowed:
            self.record(resource, units, cost=decision.estimated_cost)
        else:
            self.refuse()
        return decision

    def require(
        self,
        resource: Resource,
        units: float = 1.0,
        *,
        estimated_cost: float | None = None,
    ) -> None:
        """Raise if the work is unaffordable, for callers that cannot continue.

        The raising form is deliberately not the primary one: a caller forced
        to handle exhaustion as an exception tends to handle it by catching and
        carrying on, which is how a ceiling stops binding.
        """
        decision = self.can_afford(resource, units, estimated_cost=estimated_cost)
        if not decision.allowed:
            self.refuse()
            raise BudgetError(decision.reason)

    # -- reading -----------------------------------------------------------

    @property
    def elapsed(self) -> float:
        """Seconds since this budget started.

        Read from the clock rather than summed from durations: concurrent work
        would otherwise consume several seconds of budget per second.
        """
        return self._clock() - self._started

    def remaining(self, resource: Resource) -> float | None:
        """How much of `resource` is left, or None when it is unlimited."""
        limit = self.limits.limit_for(resource)
        if limit is None:
            return None
        return max(0.0, limit - self._used(resource))

    def is_exhausted(self) -> bool:
        """Whether any ceiling has been reached.

        The signal for moving an investigation to BUDGET_EXHAUSTED.
        """
        return self.report().is_exhausted

    def report(self) -> BudgetReport:
        """Everything spent, against everything allowed."""
        return BudgetReport(
            statuses=[
                ResourceStatus(
                    resource=resource,
                    used=self._used(resource),
                    limit=self.limits.limit_for(resource),
                )
                for resource in REPORTED_RESOURCES
            ],
            cost=round(self.spend.cost, 6),
            max_cost=self.limits.max_cost,
            refusals=self.spend.refusals,
            # Stated so a $0.00 total reads as "nothing was priced" rather
            # than "nothing was spent" — the two look identical otherwise.
            unpriced=not self.prices.are_configured and bool(self.spend),
        )

    def _used(self, resource: Resource) -> float:
        """How much of `resource` has gone, with time read from the clock."""
        if resource is Resource.TIME:
            return self.elapsed
        return self.spend.of(resource)


#: How each resource is named in a message an operator reads. The enum values
#: are storage keys ("ai_tokens"); a refusal reason should not read like one.
_LABELS: dict[Resource, str] = {
    Resource.SEARCH: "search",
    Resource.FETCH: "fetch",
    Resource.AI_TOKENS: "AI token",
    Resource.IMAGES: "image",
    Resource.EXPANSIONS: "expansion",
    Resource.TIME: "time",
}


def _label(resource: Resource) -> str:
    return _LABELS.get(resource, resource.value)


def _number(value: float) -> str:
    """Format a count without a trailing '.0' on whole numbers."""
    return f"{value:g}"
