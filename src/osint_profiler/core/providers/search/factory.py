"""Builds the search service from configuration.

The one place that knows which concrete providers exist. Everything else asks
the registry by name, so adding an engine means adding it here and nowhere
else.

A provider is registered even when it has no key. It reports itself
unavailable, which is more useful than being absent: the operator can then be
told that Brave is configured-but-keyless rather than left wondering why
search did nothing.
"""

from __future__ import annotations

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.cache.service import CacheService
from osint_profiler.core.providers.search.base import SearchProvider, SearchResponse
from osint_profiler.core.providers.search.brave.provider import BraveSearchProvider
from osint_profiler.core.providers.search.service import (
    SearchProviderRegistry,
    SearchService,
)

#: Provider constructors by name. Each takes no arguments and reads its own
#: credentials from the environment.
PROVIDER_FACTORIES: dict[str, type[SearchProvider]] = {
    "brave": BraveSearchProvider,
}


def build_registry() -> SearchProviderRegistry:
    """Register every known provider."""
    registry = SearchProviderRegistry()
    for factory in PROVIDER_FACTORIES.values():
        registry.register(factory())
    return registry


def build_search_service(
    *,
    default_provider: str = "",
    cache: CacheService[SearchResponse] | None = None,
    budget: BudgetEngine | None = None,
) -> SearchService:
    """Construct the search service the rest of the platform uses.

    The budget is passed here rather than attached afterwards so a service
    built by this factory is metered by construction — a caller cannot end up
    with an unmetered one by forgetting a line.
    """
    return SearchService(
        registry=build_registry(),
        cache=cache,
        default_provider=default_provider,
        budget=budget,
    )


def available_provider_names() -> list[str]:
    """Names of providers that are configured and able to run."""
    return sorted(provider.name for provider in build_registry().available())
