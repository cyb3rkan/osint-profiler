"""Search service tests — registry, caching and failure isolation.

The rule under test: a missing or broken provider costs the investigation that
provider's results, never the run.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.cache.service import CacheService
from osint_profiler.core.providers.search.base import (
    SearchProviderError,
    SearchQuery,
    SearchResponse,
)
from osint_profiler.core.providers.search.mock import MockSearchProvider, result
from osint_profiler.core.providers.search.service import (
    SearchProviderRegistry,
    SearchService,
)

pytestmark = pytest.mark.asyncio


def service_with(*providers: MockSearchProvider, **kwargs: object) -> SearchService:
    """Build a service around the given providers."""
    registry = SearchProviderRegistry()
    for provider in providers:
        registry.register(provider)
    return SearchService(registry=registry, **kwargs)  # type: ignore[arg-type]


class TestRegistry:
    async def test_providers_are_found_by_name(self) -> None:
        registry = SearchProviderRegistry()
        registry.register(MockSearchProvider(name="alpha"))

        assert registry.get("alpha") is not None
        assert registry.get("ALPHA") is not None
        assert registry.get("missing") is None

    async def test_membership_and_listing(self) -> None:
        registry = SearchProviderRegistry()
        registry.register(MockSearchProvider(name="alpha"))
        registry.register(MockSearchProvider(name="beta"))

        assert "alpha" in registry
        assert registry.names() == ["alpha", "beta"]
        assert len(registry) == 2

    async def test_unavailable_providers_are_excluded(self) -> None:
        registry = SearchProviderRegistry()
        registry.register(MockSearchProvider(name="up"))
        registry.register(MockSearchProvider(name="down", available=False))

        assert [p.name for p in registry.available()] == ["up"]


class TestFailureIsolation:
    """The core must keep running when a provider cannot."""

    async def test_no_provider_reports_an_error_rather_than_raising(self) -> None:
        outcome = await SearchService().search(SearchQuery(text="erkan"))

        assert outcome.succeeded is False
        assert outcome.error is not None
        assert "No search provider" in outcome.error
        assert outcome.results == []

    async def test_unconfigured_provider_is_reported(self) -> None:
        service = service_with(MockSearchProvider(name="brave", available=False))

        outcome = await service.search(SearchQuery(text="erkan"), provider="brave")

        assert outcome.succeeded is False
        assert "not configured" in (outcome.error or "")

    async def test_provider_error_does_not_propagate(self) -> None:
        service = service_with(
            MockSearchProvider(name="flaky", failure=SearchProviderError("upstream 500"))
        )

        outcome = await service.search(SearchQuery(text="erkan"))

        assert outcome.succeeded is False
        assert "upstream 500" in (outcome.error or "")

    async def test_unexpected_provider_bug_does_not_propagate(self) -> None:
        """A provider raising something unforeseen must not end the run."""
        service = service_with(
            MockSearchProvider(name="buggy", failure=ValueError("bad parse"))
        )

        outcome = await service.search(SearchQuery(text="erkan"))

        assert outcome.succeeded is False
        assert "ValueError" in (outcome.error or "")

    async def test_unknown_provider_name_is_reported(self) -> None:
        service = service_with(MockSearchProvider(name="alpha"))

        outcome = await service.search(SearchQuery(text="q"), provider="nonexistent")

        assert outcome.succeeded is False
        assert "nonexistent" in (outcome.error or "")

    async def test_outcome_distinguishes_empty_from_failed(self) -> None:
        """'No results' and 'no provider' must not look the same.

        A caller that conflates them reports an absence of evidence as
        evidence of absence.
        """
        empty = await service_with(MockSearchProvider(name="m")).search(
            SearchQuery(text="q")
        )
        failed = await SearchService().search(SearchQuery(text="q"))

        assert empty.succeeded is True
        assert empty.results == []
        assert failed.succeeded is False


class TestProviderSelection:
    async def test_named_provider_is_used(self) -> None:
        alpha = MockSearchProvider(name="alpha", default_results=[result("https://a.com")])
        beta = MockSearchProvider(name="beta", default_results=[result("https://b.com")])
        service = service_with(alpha, beta)

        outcome = await service.search(SearchQuery(text="q"), provider="beta")

        assert outcome.results[0].url == "https://b.com"

    async def test_default_provider_is_used_when_unnamed(self) -> None:
        alpha = MockSearchProvider(name="alpha", default_results=[result("https://a.com")])
        beta = MockSearchProvider(name="beta", default_results=[result("https://b.com")])
        service = service_with(alpha, beta, default_provider="beta")

        outcome = await service.search(SearchQuery(text="q"))

        assert outcome.results[0].url == "https://b.com"

    async def test_falls_back_to_any_available_provider(self) -> None:
        service = service_with(
            MockSearchProvider(name="only", default_results=[result("https://only.com")])
        )

        outcome = await service.search(SearchQuery(text="q"))

        assert outcome.succeeded is True

    async def test_has_provider_reflects_availability(self) -> None:
        assert SearchService().has_provider() is False
        assert service_with(MockSearchProvider(name="m")).has_provider() is True
        assert (
            service_with(MockSearchProvider(name="m", available=False)).has_provider()
            is False
        )


class TestCaching:
    async def test_repeated_query_hits_the_cache(self) -> None:
        provider = MockSearchProvider(
            name="m", default_results=[result("https://example.com")]
        )
        cache: CacheService[SearchResponse] = CacheService()
        service = service_with(provider, cache=cache)

        await service.search(SearchQuery(text="erkan sahin"))
        second = await service.search(SearchQuery(text="erkan sahin"))

        assert len(provider.calls) == 1
        assert second.response is not None
        assert second.response.from_cache is True

    async def test_equivalent_query_hits_the_cache(self) -> None:
        provider = MockSearchProvider(
            name="m", default_results=[result("https://example.com")]
        )
        cache: CacheService[SearchResponse] = CacheService()
        service = service_with(provider, cache=cache)

        await service.search(SearchQuery(text="Erkan Sahin"))
        await service.search(SearchQuery(text="  sahin   erkan  "))

        assert len(provider.calls) == 1

    async def test_cache_is_scoped_per_provider(self) -> None:
        """One engine's results must never be attributed to another."""
        alpha = MockSearchProvider(name="alpha", default_results=[result("https://a.com")])
        beta = MockSearchProvider(name="beta", default_results=[result("https://b.com")])
        cache: CacheService[SearchResponse] = CacheService()
        service = service_with(alpha, beta, cache=cache)

        await service.search(SearchQuery(text="q"), provider="alpha")
        outcome = await service.search(SearchQuery(text="q"), provider="beta")

        assert outcome.results[0].url == "https://b.com"
        assert len(beta.calls) == 1

    async def test_cache_can_be_bypassed(self) -> None:
        provider = MockSearchProvider(
            name="m", default_results=[result("https://example.com")]
        )
        cache: CacheService[SearchResponse] = CacheService()
        service = service_with(provider, cache=cache)

        await service.search(SearchQuery(text="q"))
        await service.search(SearchQuery(text="q"), use_cache=False)

        assert len(provider.calls) == 2

    async def test_empty_results_are_not_cached(self) -> None:
        """An empty result may reflect a transient outage, not the web."""
        provider = MockSearchProvider(name="m", default_results=[])
        cache: CacheService[SearchResponse] = CacheService()
        service = service_with(provider, cache=cache)

        await service.search(SearchQuery(text="q"))
        await service.search(SearchQuery(text="q"))

        assert len(provider.calls) == 2

    async def test_service_works_without_a_cache(self) -> None:
        service = service_with(
            MockSearchProvider(name="m", default_results=[result("https://example.com")])
        )

        outcome = await service.search(SearchQuery(text="q"))

        assert outcome.succeeded is True


class TestCostEstimation:
    async def test_reports_the_selected_provider_cost(self) -> None:
        service = service_with(MockSearchProvider(name="m", cost_per_query=0.01))

        assert service.estimated_cost(SearchQuery(text="q")) == 0.01

    async def test_no_provider_costs_nothing(self) -> None:
        assert SearchService().estimated_cost(SearchQuery(text="q")) == 0.0
