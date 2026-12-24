"""What an investigation is allowed to spend, and what it has spent.

An investigation that expands adaptively is one that can, in principle, run
until someone stops it. This module is what stops it. Two things make that
harder than a counter:

**Money and effort are not the same resource.** A thousand cached page reads
cost nothing and take an hour; a hundred AI calls cost real money and take a
minute. A single number cannot hold a ceiling on both, so every resource is
counted separately and each carries its own limit.

**A limit that is discovered after the fact is not a limit.** Asking "did we
overspend?" once the provider has been called is an audit, not a budget. So the
engine's primary operation is `can_afford` — asked *before* the work, answered
against what that work is estimated to cost. Recording actual spend afterwards
corrects the estimate; it is not what enforces the ceiling.

One consequence worth stating: **prices are configuration, never facts.**
Provider pricing changes and a hard-coded rate ages into a wrong answer that
looks authoritative. Every price here has a default of zero and is expected to
be supplied, so an unconfigured provider under-reports rather than inventing
charges that were never incurred.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from enum import StrEnum


class Resource(StrEnum):
    """A thing an investigation consumes.

    Kept separate rather than folded into one "cost" because they bind at
    different times: a run can be rich in cached fetches and out of AI tokens,
    and collapsing them would hide which ceiling was actually reached.
    """

    #: Queries sent to a search provider.
    SEARCH = "search_calls"
    #: Pages retrieved over HTTP. Cache hits are not counted — see the engine.
    FETCH = "fetch_calls"
    #: Tokens consumed by an AI provider, input and output combined.
    AI_TOKENS = "ai_tokens"
    #: Images run through visual analysis.
    IMAGES = "images"
    #: Graph expansions taken — how many times the investigation branched.
    EXPANSIONS = "expansions"
    #: Wall-clock seconds since the investigation started.
    TIME = "elapsed_seconds"


class BudgetOutcome(StrEnum):
    """Why a spend request was allowed or refused."""

    #: Within every applicable limit.
    ALLOWED = "allowed"
    #: A per-resource limit would be passed.
    RESOURCE_EXHAUSTED = "resource_exhausted"
    #: The monetary ceiling would be passed.
    COST_EXCEEDED = "cost_exceeded"
    #: The time limit has run out.
    TIME_EXPIRED = "time_expired"


class BudgetError(RuntimeError):
    """Raised when an operation is attempted that the budget forbids.

    Used only by the strict, raising API. The primary interface returns a
    decision rather than raising, because a caller that must handle exhaustion
    as an exception tends to handle it by catching and continuing.
    """


def require_amount(value: float, name: str) -> None:
    """Raise unless `value` is finite and not negative.

    NaN compares false with everything, so a ceiling of NaN is never reached
    and a NaN added to a total stops every later check from binding.
    """
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be a finite amount, 0 or more; got {value}")


def _require_amounts(amounts: Prices | BudgetLimits) -> None:
    for item in fields(amounts):
        value = getattr(amounts, item.name)
        if value is not None:
            require_amount(value, item.name)


@dataclass(frozen=True, slots=True)
class Prices:
    """What each unit of each resource costs, in USD.

    Every default is zero on purpose. An unconfigured provider is one whose
    price nobody supplied, and inventing a plausible rate would produce a cost
    report that reads as authoritative while being made up. Under-reporting is
    visible in the `unpriced` warning; over-reporting is not visible at all.
    """

    per_search: float = 0.0
    per_fetch: float = 0.0
    #: Priced per thousand tokens, which is how providers quote it. Dividing
    #: here rather than at each call site keeps the unit consistent.
    per_1k_ai_tokens: float = 0.0
    per_image: float = 0.0

    def __post_init__(self) -> None:
        _require_amounts(self)

    def cost_of(self, resource: Resource, units: float) -> float:
        """What `units` of `resource` costs at these prices."""
        rate = {
            Resource.SEARCH: self.per_search,
            Resource.FETCH: self.per_fetch,
            Resource.AI_TOKENS: self.per_1k_ai_tokens / 1000,
            Resource.IMAGES: self.per_image,
        }.get(resource, 0.0)
        return rate * units

    @property
    def are_configured(self) -> bool:
        """Whether any price was actually supplied.

        Reported to the operator so a $0.00 total is readable as "nothing was
        priced" rather than "nothing was spent".
        """
        return any(
            (
                self.per_search,
                self.per_fetch,
                self.per_1k_ai_tokens,
                self.per_image,
            )
        )


@dataclass(frozen=True, slots=True)
class BudgetLimits:
    """The ceilings an investigation runs under.

    `None` means unlimited for that resource, which is distinct from zero:
    zero forbids the resource outright, and an operator who wants a run with
    no searches at all should be able to say so.
    """

    max_searches: int | None = None
    max_fetches: int | None = None
    max_ai_tokens: int | None = None
    max_images: int | None = None
    max_expansions: int | None = None
    max_seconds: float | None = None
    #: The hard monetary ceiling. Checked against estimated cost before work
    #: runs, so it binds rather than merely reporting.
    max_cost: float | None = None
    #: How deep adaptive expansion may recurse. Enforced by the expansion
    #: engine; carried here so every ceiling lives in one place.
    max_depth: int | None = None

    def __post_init__(self) -> None:
        _require_amounts(self)

    def limit_for(self, resource: Resource) -> float | None:
        """The ceiling on one resource, or None if it is unlimited."""
        return {
            Resource.SEARCH: _as_float(self.max_searches),
            Resource.FETCH: _as_float(self.max_fetches),
            Resource.AI_TOKENS: _as_float(self.max_ai_tokens),
            Resource.IMAGES: _as_float(self.max_images),
            Resource.EXPANSIONS: _as_float(self.max_expansions),
            Resource.TIME: self.max_seconds,
        }[resource]

    @classmethod
    def unlimited(cls) -> BudgetLimits:
        """Limits that forbid nothing.

        For tests and for a local-only run where nothing is being paid for.
        Named rather than achieved by passing eight Nones, so an unlimited
        budget is a deliberate choice visible at the call site.
        """
        return cls()


@dataclass(slots=True)
class Spend:
    """What has actually been consumed so far."""

    counts: dict[Resource, float] = field(default_factory=dict)
    #: Money spent, accumulated as work completes rather than derived from the
    #: counts: a provider's reported charge is better evidence than our
    #: multiplication of an estimate.
    cost: float = 0.0
    #: Requests refused because a limit would have been passed. Reported so an
    #: operator can tell a thorough run from a truncated one.
    refusals: int = 0

    def of(self, resource: Resource) -> float:
        return self.counts.get(resource, 0.0)

    def add(self, resource: Resource, units: float, cost: float = 0.0) -> None:
        self.counts[resource] = self.of(resource) + units
        self.cost += cost

    def __bool__(self) -> bool:
        """Whether anything has been consumed at all."""
        return bool(self.cost) or any(self.counts.values())


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    """Whether a proposed piece of work may proceed, and why.

    Carries the reason in a form an operator can read, because "budget
    exhausted" without naming which ceiling was hit tells them nothing about
    what to raise.
    """

    outcome: BudgetOutcome
    reason: str = ""
    resource: Resource | None = None
    #: What the refused work was estimated to cost, in USD.
    estimated_cost: float = 0.0
    #: How much of the resource remained. None when unlimited.
    remaining: float | None = None

    @property
    def allowed(self) -> bool:
        return self.outcome is BudgetOutcome.ALLOWED

    def __bool__(self) -> bool:
        return self.allowed


@dataclass(slots=True)
class ResourceStatus:
    """One resource's usage against its ceiling, ready to display."""

    resource: Resource
    used: float
    limit: float | None

    @property
    def is_limited(self) -> bool:
        return self.limit is not None

    @property
    def remaining(self) -> float | None:
        if self.limit is None:
            return None
        return max(0.0, self.limit - self.used)

    @property
    def fraction(self) -> float | None:
        """How much of the ceiling is gone, 0.0–1.0."""
        if self.limit is None or self.limit <= 0:
            return None
        return min(1.0, self.used / self.limit)

    @property
    def is_forbidden(self) -> bool:
        """Whether this resource is disallowed outright rather than used up.

        A ceiling of zero is a configuration choice — QUICK permits no AI
        calls — not something the run consumed. Reporting it as exhaustion
        would tell an operator their budget ran out before anything started.
        """
        return self.limit == 0

    @property
    def is_exhausted(self) -> bool:
        """Whether this resource was used up.

        A forbidden resource is never exhausted: nothing was spent, so there
        is nothing to have run out.
        """
        if self.limit is None or self.is_forbidden:
            return False
        return self.used >= self.limit


@dataclass(slots=True)
class BudgetReport:
    """Everything spent, against everything allowed."""

    statuses: list[ResourceStatus] = field(default_factory=list)
    cost: float = 0.0
    max_cost: float | None = None
    refusals: int = 0
    #: True when no price was configured, so a low cost total means "unpriced"
    #: rather than "cheap".
    unpriced: bool = False

    @property
    def cost_fraction(self) -> float | None:
        if self.max_cost is None or self.max_cost <= 0:
            return None
        return min(1.0, self.cost / self.max_cost)

    @property
    def exhausted(self) -> list[ResourceStatus]:
        return [s for s in self.statuses if s.is_exhausted]

    @property
    def is_exhausted(self) -> bool:
        """Whether any ceiling has been reached."""
        if self.max_cost is not None and self.cost >= self.max_cost:
            return True
        return bool(self.exhausted)

    def status_of(self, resource: Resource) -> ResourceStatus | None:
        return next((s for s in self.statuses if s.resource is resource), None)


def _as_float(value: int | None) -> float | None:
    """Widen an integer limit, preserving 'unlimited'."""
    return None if value is None else float(value)
