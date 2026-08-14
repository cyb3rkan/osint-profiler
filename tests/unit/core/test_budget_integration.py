"""The budget where it actually binds: search, fetch and collectors.

The engine's own tests prove the arithmetic. These prove the wiring — that a
ceiling attached to a service is consulted before the work rather than after,
and that the cache stays free once real code paths are involved. A budget the
call sites forget to ask is not a budget.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits, Prices, Resource
from osint_profiler.core.cache.service import CacheService
from osint_profiler.core.collectors.base import CollectorContext
from osint_profiler.core.models import Engagement, EngagementType
from osint_profiler.core.providers.search.base import SearchQuery, SearchResponse
from osint_profiler.core.providers.search.mock import MockSearchProvider, result
from osint_profiler.core.providers.search.service import (
    SearchProviderRegistry,
    SearchService,
)
from osint_profiler.core.security.http_client import (
    BudgetExhaustedError,
    HttpClientError,
    SecureHttpClient,
)
from osint_profiler.core.security.net_guard import (
    BlockedAddressError,
    ResolvedTarget,
    check_url,
)

#: Applied per class rather than to the module: the collector-context tests
#: below are synchronous, and a module-wide marker warns on every one of them.
asyncio_test = pytest.mark.asyncio


def public_resolver(host: str, port: int) -> list[str]:
    """Pretend every hostname resolves to one public address."""
    return ["93.184.216.34"]


class _PatchedClient(SecureHttpClient):
    """Client whose guard uses a stub resolver instead of real DNS."""

    def _guard(self, url: str) -> ResolvedTarget:
        try:
            return check_url(url, policy=self.policy, resolver=public_resolver)
        except BlockedAddressError as exc:
            raise HttpClientError(f"Blocked: {exc}") from exc


def _provider(**kwargs: object) -> MockSearchProvider:
    """A provider that always returns one usable result."""
    return MockSearchProvider(
        default_results=[result("https://example.com/hit")],
        **kwargs,  # type: ignore[arg-type]
    )


def service_with(
    provider: MockSearchProvider, budget: BudgetEngine | None = None, **kwargs: object
) -> SearchService:
    registry = SearchProviderRegistry()
    registry.register(provider)
    return SearchService(registry=registry, budget=budget, **kwargs)  # type: ignore[arg-type]


@asyncio_test
class TestSearchBudget:
    async def test_a_successful_query_is_counted(self) -> None:
        budget = BudgetEngine(BudgetLimits(max_searches=5))
        service = service_with(_provider(), budget)

        await service.search(SearchQuery(text="erkan"))

        assert budget.spend.of(Resource.SEARCH) == 1

    async def test_a_query_past_the_ceiling_is_not_run(self) -> None:
        """The provider must never be called, or the ceiling did not bind."""
        provider = _provider()
        budget = BudgetEngine(BudgetLimits(max_searches=1))
        service = service_with(provider, budget)

        await service.search(SearchQuery(text="one"), use_cache=False)
        await service.search(SearchQuery(text="two"), use_cache=False)

        assert [q.text for q in provider.calls] == ["one"]

    async def test_a_refused_query_says_it_was_the_budget(self) -> None:
        """A caller that cannot tell this from a provider failure will report
        a truncated run as a thorough one that found nothing."""
        budget = BudgetEngine(BudgetLimits(max_searches=0))
        service = service_with(_provider(), budget)

        outcome = await service.search(SearchQuery(text="erkan"))

        assert outcome.budget_refused is True
        assert outcome.succeeded is False
        assert "search limit reached" in (outcome.error or "")

    async def test_a_refused_query_is_counted_as_a_refusal(self) -> None:
        budget = BudgetEngine(BudgetLimits(max_searches=0))
        service = service_with(_provider(), budget)

        await service.search(SearchQuery(text="erkan"))

        assert budget.report().refusals == 1

    async def test_a_cached_query_costs_nothing(self) -> None:
        """The point of the cache is that the provider was not called."""
        budget = BudgetEngine(BudgetLimits(max_searches=1))
        cache: CacheService[SearchResponse] = CacheService()
        # Priced on the provider, which is where the service reads cost from.
        service = service_with(_provider(cost_per_query=0.01), budget, cache=cache)

        await service.search(SearchQuery(text="erkan"))
        await service.search(SearchQuery(text="erkan"))

        assert budget.spend.of(Resource.SEARCH) == 1
        assert budget.report().cost == pytest.approx(0.01)

    async def test_a_cache_hit_is_served_even_when_the_budget_is_spent(self) -> None:
        """Refusing free work would make the cache pointless at the margin."""
        budget = BudgetEngine(BudgetLimits(max_searches=1))
        cache: CacheService[SearchResponse] = CacheService()
        service = service_with(
            _provider(), budget, cache=cache
        )

        await service.search(SearchQuery(text="erkan"))
        outcome = await service.search(SearchQuery(text="erkan"))

        assert outcome.succeeded is True
        assert outcome.response is not None
        assert outcome.response.from_cache is True

    async def test_a_failed_query_is_not_charged(self) -> None:
        """A broken backend must not be able to drain a budget by erroring."""
        budget = BudgetEngine(BudgetLimits(max_searches=5))
        service = service_with(
            _provider(failure=RuntimeError("boom"), cost_per_query=0.01), budget
        )

        outcome = await service.search(SearchQuery(text="erkan"))

        assert outcome.succeeded is False
        assert budget.spend.of(Resource.SEARCH) == 0
        assert budget.report().cost == 0.0

    async def test_a_service_without_a_budget_still_runs(self) -> None:
        """Unmetered is the default; nothing should need a special case."""
        service = service_with(_provider())

        outcome = await service.search(SearchQuery(text="erkan"))

        assert outcome.succeeded is True


@asyncio_test
class TestFetchBudget:
    @respx.mock
    async def test_a_successful_fetch_is_counted(self) -> None:
        respx.get("https://example.com/a").mock(return_value=httpx.Response(200, text="ok"))
        budget = BudgetEngine(BudgetLimits(max_fetches=5))

        async with _PatchedClient(budget=budget) as client:
            await client.get("https://example.com/a")

        assert budget.spend.of(Resource.FETCH) == 1

    @respx.mock
    async def test_a_fetch_past_the_ceiling_never_reaches_the_network(self) -> None:
        route = respx.get("https://example.com/b").mock(
            return_value=httpx.Response(200, text="ok")
        )
        budget = BudgetEngine(BudgetLimits(max_fetches=0))

        async with _PatchedClient(budget=budget) as client:
            with pytest.raises(BudgetExhaustedError):
                await client.get("https://example.com/b")

        assert route.call_count == 0

    @respx.mock
    async def test_exhaustion_is_distinguishable_from_a_network_failure(self) -> None:
        respx.get("https://example.com/c").mock(return_value=httpx.Response(200, text="ok"))
        budget = BudgetEngine(BudgetLimits(max_fetches=0))

        async with _PatchedClient(budget=budget) as client:
            with pytest.raises(BudgetExhaustedError) as caught:
                await client.get("https://example.com/c")

        # Still an HttpClientError, so existing callers keep degrading.
        assert isinstance(caught.value, HttpClientError)
        assert "fetch limit reached" in str(caught.value)

    @respx.mock
    async def test_a_cached_page_costs_nothing(self) -> None:
        respx.get("https://example.com/d").mock(return_value=httpx.Response(200, text="ok"))
        budget = BudgetEngine(
            BudgetLimits(max_fetches=1), prices=Prices(per_fetch=0.02)
        )
        cache: CacheService[object] = CacheService()

        async with _PatchedClient(budget=budget, cache=cache) as client:  # type: ignore[arg-type]
            await client.get("https://example.com/d")
            await client.get("https://example.com/d")

        assert budget.spend.of(Resource.FETCH) == 1
        assert budget.report().cost == pytest.approx(0.02)

    @respx.mock
    async def test_a_redirect_chain_counts_as_one_fetch(self) -> None:
        """A caller asked for one page; the site's redirects are not their bill."""
        respx.get("https://example.com/e").mock(
            return_value=httpx.Response(302, headers={"location": "https://example.com/f"})
        )
        respx.get("https://example.com/f").mock(
            return_value=httpx.Response(200, text="ok")
        )
        budget = BudgetEngine(BudgetLimits(max_fetches=5))

        async with _PatchedClient(budget=budget) as client:
            await client.get("https://example.com/e")

        assert budget.spend.of(Resource.FETCH) == 1

    @respx.mock
    async def test_a_client_without_a_budget_still_fetches(self) -> None:
        respx.get("https://example.com/g").mock(return_value=httpx.Response(200, text="ok"))

        async with _PatchedClient() as client:
            fetched = await client.get("https://example.com/g")

        assert fetched.status_code == 200


class TestCollectorContext:
    """Collectors reach the budget through their context, or not at all."""

    def _context(self, budget: BudgetEngine | None) -> CollectorContext:
        return CollectorContext(
            investigation_id="inv-1",
            engagement=Engagement(
                id="eng-1",
                engagement_type=EngagementType.SELF_ASSESSMENT,
                name="Self",
            ),
            budget=budget,
        )

    def test_an_unmetered_context_affords_everything(self) -> None:
        """So a collector needs no special case for the unbudgeted path."""
        assert self._context(None).can_spend(Resource.SEARCH, 10_000).allowed

    def test_a_metered_context_refuses_past_its_ceiling(self) -> None:
        context = self._context(BudgetEngine(BudgetLimits(max_images=2)))

        assert context.can_spend(Resource.IMAGES, 2).allowed
        assert not context.can_spend(Resource.IMAGES, 3).allowed

    def test_recording_through_the_context_reaches_the_engine(self) -> None:
        budget = BudgetEngine()
        context = self._context(budget)

        context.record_spend(Resource.IMAGES, 3)

        assert budget.spend.of(Resource.IMAGES) == 3

    def test_a_cache_hit_recorded_through_the_context_costs_nothing(self) -> None:
        budget = BudgetEngine(prices=Prices(per_fetch=0.05))
        context = self._context(budget)

        context.record_spend(Resource.FETCH, from_cache=True)

        assert budget.report().cost == 0.0

    def test_recording_on_an_unmetered_context_is_harmless(self) -> None:
        self._context(None).record_spend(Resource.SEARCH)
        self._context(None).note_refusal()

    def test_a_refusal_noted_through_the_context_is_counted(self) -> None:
        budget = BudgetEngine()
        self._context(budget).note_refusal()

        assert budget.report().refusals == 1
