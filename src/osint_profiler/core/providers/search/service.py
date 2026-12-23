"""Search as the rest of the platform sees it.

Callers ask this service for results and never hold a provider directly. That
buys three things a raw provider call cannot:

* **Caching.** Several collectors independently arrive at the same query; the
  provider should be paid for it once.
* **Survivable failure.** A provider that is unconfigured or erroring degrades
  the investigation to fewer sources rather than ending it. The prompt is
  explicit that the core must not fall over when a provider is absent.
* **One place to swap engines.** Providers are registered by name and selected
  from configuration, so nothing in the core depends on which engine is in use.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import Resource
from osint_profiler.core.cache.service import CacheService
from osint_profiler.core.providers.search.base import (
    SearchProvider,
    SearchProviderError,
    SearchProviderUnavailableError,
    SearchQuery,
    SearchResponse,
)


class SearchProviderRegistry:
    """Maps provider names to implementations."""

    def __init__(self) -> None:
        self._providers: dict[str, SearchProvider] = {}

    def register(self, provider: SearchProvider) -> None:
        """Add a provider under its own name."""
        self._providers[provider.name.strip().lower()] = provider

    def get(self, name: str) -> SearchProvider | None:
        """Return a provider by name, or None if it is not registered."""
        return self._providers.get(name.strip().lower())

    def available(self) -> list[SearchProvider]:
        """Return every registered provider that can currently run."""
        return [p for p in self._providers.values() if p.is_available()]

    def names(self) -> list[str]:
        """Return the names of all registered providers."""
        return sorted(self._providers)

    def __len__(self) -> int:
        return len(self._providers)

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._providers


@dataclass(slots=True)
class SearchOutcome:
    """What a search attempt produced, including why it produced nothing.

    A caller that cannot tell "no results" from "no provider" will report an
    absence of evidence as evidence of absence.
    """

    response: SearchResponse | None
    error: str | None = None
    #: True when the budget refused the query rather than a provider failing.
    #: A caller that cannot tell the two apart will report a truncated run as
    #: a thorough one that found nothing.
    budget_refused: bool = False

    @property
    def succeeded(self) -> bool:
        return self.response is not None

    @property
    def results(self) -> list:  # type: ignore[type-arg]
        return list(self.response.results) if self.response else []


@dataclass(slots=True)
class SearchService:
    """Runs queries through a provider, with caching and failure isolation."""

    registry: SearchProviderRegistry = field(default_factory=SearchProviderRegistry)
    cache: CacheService[SearchResponse] | None = None
    #: Provider used when a caller does not name one.
    default_provider: str = ""
    #: The run's ceilings. Attached here rather than left to each collector
    #: because every paid query passes through this one method — a budget a
    #: caller could forget to consult is not a ceiling.
    budget: BudgetEngine | None = None

    async def search(
        self,
        query: SearchQuery,
        *,
        provider: str | None = None,
        use_cache: bool = True,
    ) -> SearchOutcome:
        """Run `query` and return the outcome, never raising for provider failure.

        Provider errors are reported in the outcome rather than propagated:
        one failing engine should cost the investigation that engine's
        results, not the run.
        """
        name = (provider or self.default_provider).strip().lower()

        backend = self.registry.get(name) if name else self._first_available()
        if backend is None:
            return SearchOutcome(
                response=None,
                error=(
                    f"No search provider named {name!r} is registered"
                    if name
                    else self._refusal() or "No search provider is configured"
                ),
            )

        if not backend.is_available():
            return SearchOutcome(
                response=None,
                error=(
                    backend.privacy_refusal()
                    or f"Search provider {backend.name!r} is not configured"
                ),
            )

        # Cache is consulted before the budget on purpose. A cached query costs
        # nothing, so charging for it would spend a ceiling on work no provider
        # ever performed — and would make the cache invisible in the numbers.
        if use_cache and self.cache is not None:
            cached = self.cache.get_search(
                query.text, provider=backend.name, limit=query.max_results
            )
            if cached is not None:
                return SearchOutcome(
                    response=SearchResponse(
                        query=cached.query,
                        results=cached.results,
                        provider=cached.provider,
                        retrieved_at=cached.retrieved_at,
                        from_cache=True,
                        rejected=cached.rejected,
                    )
                )

        if self.budget is not None:
            decision = self.budget.can_afford(
                Resource.SEARCH, estimated_cost=backend.estimated_cost(query)
            )
            if not decision.allowed:
                self.budget.refuse()
                return SearchOutcome(
                    response=None,
                    error=f"Search not run: {decision.reason}",
                    budget_refused=True,
                )

        try:
            response = await backend.search(query)
        except SearchProviderUnavailableError as exc:
            return SearchOutcome(response=None, error=str(exc))
        except SearchProviderError as exc:
            return SearchOutcome(
                response=None, error=f"{backend.name} search failed: {exc}"
            )
        except Exception as exc:
            # Deliberately broad: a bug inside a third-party provider must
            # cost this query, not the investigation.
            return SearchOutcome(
                response=None, error=f"{backend.name} raised {type(exc).__name__}: {exc}"
            )

        # Recorded only once the provider actually answered. A query that
        # failed cost the provider nothing to refuse, and charging for it
        # would let a broken backend drain the budget.
        if self.budget is not None:
            self.budget.record(
                Resource.SEARCH, cost=backend.estimated_cost(query)
            )

        if use_cache and self.cache is not None and response.results:
            self.cache.set_search(
                query.text,
                response,
                provider=backend.name,
                limit=query.max_results,
            )

        return SearchOutcome(response=response)

    def estimated_cost(self, query: SearchQuery, *, provider: str | None = None) -> float:
        """What running `query` would cost, before running it."""
        name = (provider or self.default_provider).strip().lower()
        backend = self.registry.get(name) if name else self._first_available()
        return backend.estimated_cost(query) if backend else 0.0

    def has_provider(self) -> bool:
        """Whether any usable provider is registered."""
        return self._first_available() is not None

    def _refusal(self) -> str:
        """The privacy mode's objection to a registered provider, if it has one."""
        providers = (self.registry.get(name) for name in self.registry.names())
        return next((r for p in providers if p and (r := p.privacy_refusal())), "")

    def _first_available(self) -> SearchProvider | None:
        """Return the first provider able to run, if any."""
        available = self.registry.available()
        return available[0] if available else None
