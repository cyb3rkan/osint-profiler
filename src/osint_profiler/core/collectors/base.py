"""What a collector is, and what it is given to work with.

A collector is the only part of the platform that reaches outward. Everything
it needs to do that safely — the HTTP client with its SSRF guard, the search
service, the engagement whose authorization bounds the work — arrives through
`CollectorContext` rather than being constructed inside the collector. That is
what makes the guarantees enforceable: a collector cannot quietly build its own
unguarded client, and a test can hand it a fake one.

Two rules hold for every collector:

* **Nothing is fetched outside the engagement's scope.** The engagement is the
  authorization record; a target outside it is a target nobody agreed to.
* **A collector that fails costs its own results and nothing else.** One
  broken adapter must not end an investigation that a dozen others are
  contributing to.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetDecision, BudgetOutcome, Resource
from osint_profiler.core.engagement.service import (
    EngagementService,
    ScopeViolationError,
)
from osint_profiler.core.evidence.service import EvidenceService
from osint_profiler.core.models import (
    Engagement,
    Evidence,
    InvestigationDepth,
    Seed,
    SeedType,
)
from osint_profiler.core.providers.search.service import SearchService
from osint_profiler.core.security.http_client import SecureHttpClient


class CollectorError(RuntimeError):
    """Raised when a collector cannot complete its work."""


@dataclass(slots=True)
class CollectorContext:
    """Everything a collector may use, and nothing it may not.

    The services are injected rather than imported so that scope enforcement,
    budget accounting and caching cannot be bypassed by a collector that
    builds its own.
    """

    investigation_id: str
    engagement: Engagement
    seeds: list[Seed] = field(default_factory=list)
    depth: InvestigationDepth = InvestigationDepth.STANDARD

    http: SecureHttpClient | None = None
    search: SearchService | None = None
    evidence: EvidenceService = field(default_factory=EvidenceService)
    engagements: EngagementService = field(default_factory=EngagementService)
    #: The run's ceilings. Absent means unmetered — used in tests and in the
    #: collector-level CLI commands, where there is no investigation-wide
    #: budget to draw against.
    budget: BudgetEngine | None = None

    @property
    def engagement_id(self) -> str:
        return self.engagement.id

    def can_spend(self, resource: Resource, units: float = 1.0) -> BudgetDecision:
        """Whether the run can afford `units` of `resource`.

        Answered before the work, which is what makes a ceiling bind. With no
        budget attached everything is affordable, so a collector needs no
        special case for the unmetered path.
        """
        if self.budget is None:
            return BudgetDecision(outcome=BudgetOutcome.ALLOWED)
        return self.budget.can_afford(resource, units)

    def record_spend(
        self,
        resource: Resource,
        units: float = 1.0,
        *,
        cost: float | None = None,
        from_cache: bool = False,
    ) -> None:
        """Record work that was performed. Cache hits record nothing."""
        if self.budget is not None:
            self.budget.record(resource, units, cost=cost, from_cache=from_cache)

    def note_refusal(self) -> None:
        """Note that the budget turned a request down."""
        if self.budget is not None:
            self.budget.refuse()

    def seeds_of(self, *types: SeedType) -> list[Seed]:
        """Return the supplied seeds of the given types."""
        wanted = set(types)
        return [seed for seed in self.seeds if seed.seed_type in wanted]

    def seed_values(self, *types: SeedType) -> list[str]:
        """Return just the values of the supplied seeds of these types."""
        return [seed.value for seed in self.seeds_of(*types)]

    def check_scope(self, target: str) -> None:
        """Raise if `target` is outside what this engagement authorizes.

        Collectors call this before reaching for anything they derived rather
        than were given — a link found on a page, a domain seen in a search
        result — because those are exactly the targets nobody authorized.
        """
        self.engagements.assert_in_scope(self.engagement, target)

    def in_scope(self, target: str) -> bool:
        """Non-raising form of `check_scope`, for filtering candidates."""
        return self.engagements.is_in_scope(self.engagement, target)


@dataclass(slots=True)
class CollectorResult:
    """What one collector produced, including how it went.

    `error` is carried rather than raised so that a caller can tell a
    collector that found nothing from one that failed — reporting the second
    as the first turns a malfunction into a false negative.
    """

    collector_name: str
    evidence: list[Evidence] = field(default_factory=list)
    metadata: dict[str, object] = field(default_factory=dict)
    error: str | None = None
    skipped_reason: str | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    duration_seconds: float = 0.0
    #: Targets refused because they fell outside the engagement's scope.
    out_of_scope: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.error is None and self.skipped_reason is None

    @property
    def was_skipped(self) -> bool:
        return self.skipped_reason is not None

    @classmethod
    def failure(cls, name: str, message: str) -> CollectorResult:
        """A result recording that the collector could not run."""
        return cls(collector_name=name, error=message)

    @classmethod
    def skipped(cls, name: str, reason: str) -> CollectorResult:
        """A result recording that the collector had nothing to do."""
        return cls(collector_name=name, skipped_reason=reason)


class Collector(ABC):
    """Interface implemented by every collection adapter."""

    #: Short stable identifier, recorded on the evidence this collector
    #: produces so a finding can name what retrieved it.
    name: str = "collector"

    #: Seed types this collector can work from. Empty means it does not
    #: depend on any particular seed.
    required_seed_types: frozenset[SeedType] = frozenset()

    def supports(self, context: CollectorContext) -> bool:
        """Whether this collector has anything to work with.

        Checked before running so an inapplicable collector is skipped
        explicitly rather than quietly returning nothing.
        """
        if not self.required_seed_types:
            return True
        return bool(self.required_seed_types & {seed.seed_type for seed in context.seeds})

    @abstractmethod
    async def collect(self, context: CollectorContext) -> CollectorResult:
        """Gather evidence for this investigation.

        Implementations should let exceptions propagate: the registry converts
        them into a recorded failure, which keeps error handling in one place.
        """

    def _scoped(self, context: CollectorContext, targets: list[str]) -> tuple[list[str], list[str]]:
        """Split `targets` into those in scope and those refused.

        A helper for collectors that discover candidate targets and need to
        drop the unauthorized ones while still reporting that they did.
        """
        allowed: list[str] = []
        refused: list[str] = []
        for target in targets:
            try:
                context.check_scope(target)
            except ScopeViolationError:
                refused.append(target)
            else:
                allowed.append(target)
        return allowed, refused
