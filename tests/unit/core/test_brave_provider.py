"""Brave search provider tests.

All traffic is mocked against a recorded response shape, so the suite costs
nothing and never touches the network or a real API key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from osint_profiler.core.providers.search.base import (
    SearchProviderError,
    SearchProviderUnavailableError,
    SearchQuery,
    SearchQueryError,
)
from osint_profiler.core.providers.search.brave.provider import (
    BRAVE_ENDPOINT,
    MAX_COUNT,
    BraveSearchProvider,
)
from osint_profiler.core.providers.search.service import (
    SearchProviderRegistry,
    SearchService,
)

pytestmark = pytest.mark.asyncio

FIXTURE = Path(__file__).parents[2] / "fixtures" / "brave_web_search.json"


def brave_payload() -> dict[str, Any]:
    """The recorded Brave response shape."""
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def cloud_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default mode is strict_local, where this provider refuses to run."""
    monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")


@pytest.fixture
def provider() -> BraveSearchProvider:
    return BraveSearchProvider(api_key="test-key")


class TestAvailability:
    async def test_unavailable_without_a_key(self) -> None:
        assert BraveSearchProvider(api_key="").is_available() is False

    async def test_blank_key_is_not_a_key(self) -> None:
        assert BraveSearchProvider(api_key="   ").is_available() is False

    async def test_available_with_a_key(self, provider: BraveSearchProvider) -> None:
        assert provider.is_available() is True

    async def test_key_is_read_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "from-env")
        assert BraveSearchProvider().api_key == "from-env"

    async def test_searching_without_a_key_raises_unavailable(self) -> None:
        with pytest.raises(SearchProviderUnavailableError, match="BRAVE_API_KEY"):
            await BraveSearchProvider(api_key="").search(SearchQuery(text="erkan"))


class TestParsing:
    @respx.mock
    async def test_parses_the_recorded_response(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        response = await provider.search(SearchQuery(text="Erkan Şahin github"))

        assert len(response) == 3
        assert response.provider == "brave"
        assert response.results[0].url == "https://github.com/erkansahin"
        assert "Backend developer" in response.results[0].snippet

    @respx.mock
    async def test_results_are_ranked(self, provider: BraveSearchProvider) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        response = await provider.search(SearchQuery(text="q"))

        assert [r.rank for r in response.results] == [1, 2, 3]

    @respx.mock
    async def test_publication_date_is_parsed(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        response = await provider.search(SearchQuery(text="q"))

        assert response.results[0].published_at is not None
        assert response.results[2].published_at is None

    @respx.mock
    async def test_unfetchable_result_urls_are_discarded(
        self, provider: BraveSearchProvider
    ) -> None:
        """Provider output is untrusted, whichever provider it is."""
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "web": {
                        "results": [
                            {"title": "ok", "url": "https://example.com/a"},
                            {"title": "bad", "url": "javascript:alert(1)"},
                        ]
                    }
                },
            )
        )

        response = await provider.search(SearchQuery(text="q"))

        assert len(response) == 1
        assert response.rejected == 1


class TestMalformedResponses:
    """A provider changing its JSON should cost results, not the run."""

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"web": None},
            {"web": {}},
            {"web": {"results": None}},
            {"web": {"results": []}},
            {"web": {"results": ["not-an-object"]}},
            {"web": {"results": [{"title": "no url field"}]}},
            {"web": {"results": [{"url": 12345}]}},
        ],
    )
    @respx.mock
    async def test_unexpected_shapes_yield_no_results(
        self, provider: BraveSearchProvider, payload: dict[str, Any]
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(return_value=httpx.Response(200, json=payload))

        response = await provider.search(SearchQuery(text="q"))

        assert len(response) == 0

    @respx.mock
    async def test_non_json_body_is_a_provider_error(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, text="<html>gateway error</html>")
        )

        with pytest.raises(SearchProviderError, match="malformed JSON"):
            await provider.search(SearchQuery(text="q"))

    @respx.mock
    async def test_missing_title_does_not_break_parsing(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(
                200, json={"web": {"results": [{"url": "https://example.com/a"}]}}
            )
        )

        response = await provider.search(SearchQuery(text="q"))

        assert len(response) == 1
        assert response.results[0].title == ""


class TestErrorMapping:
    """Failures map onto the error type that tells the caller what to do."""

    @pytest.mark.parametrize("status", [401, 403])
    @respx.mock
    async def test_auth_failure_is_unavailable(
        self, provider: BraveSearchProvider, status: int
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(return_value=httpx.Response(status))

        with pytest.raises(SearchProviderUnavailableError, match="API key"):
            await provider.search(SearchQuery(text="q"))

    @respx.mock
    async def test_rate_limit_is_unavailable(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(429, headers={"x-ratelimit-reset": "60"})
        )

        with pytest.raises(SearchProviderUnavailableError, match="rate limit"):
            await provider.search(SearchQuery(text="q"))

    @respx.mock
    async def test_rate_limit_reports_the_reset_window(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(429, headers={"x-ratelimit-reset": "60"})
        )

        with pytest.raises(SearchProviderUnavailableError, match="60s"):
            await provider.search(SearchQuery(text="q"))

    @respx.mock
    async def test_rejected_query_is_a_query_error(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(return_value=httpx.Response(422))

        with pytest.raises(SearchQueryError):
            await provider.search(SearchQuery(text="q"))

    @respx.mock
    async def test_server_error_is_a_provider_error(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(return_value=httpx.Response(503))

        with pytest.raises(SearchProviderError, match="503"):
            await provider.search(SearchQuery(text="q"))

    @respx.mock
    async def test_transport_failure_is_a_provider_error(
        self, provider: BraveSearchProvider
    ) -> None:
        respx.get(BRAVE_ENDPOINT).mock(side_effect=httpx.ConnectError("no route"))

        with pytest.raises(SearchProviderError, match="request failed"):
            await provider.search(SearchQuery(text="q"))


class TestRequestConstruction:
    @respx.mock
    async def test_sends_the_subscription_token(
        self, provider: BraveSearchProvider
    ) -> None:
        route = respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        await provider.search(SearchQuery(text="q"))

        assert route.calls[0].request.headers["X-Subscription-Token"] == "test-key"

    @respx.mock
    async def test_site_restriction_becomes_a_query_operator(
        self, provider: BraveSearchProvider
    ) -> None:
        """Brave has no site parameter, so it goes in the query text."""
        route = respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        await provider.search(SearchQuery(text="erkan", site="github.com"))

        assert "site:github.com" in route.calls[0].request.url.params["q"]

    @respx.mock
    async def test_count_is_clamped_to_the_api_maximum(
        self, provider: BraveSearchProvider
    ) -> None:
        route = respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        await provider.search(SearchQuery(text="q", max_results=500))

        assert int(route.calls[0].request.url.params["count"]) == MAX_COUNT

    @respx.mock
    async def test_language_and_region_are_forwarded(
        self, provider: BraveSearchProvider
    ) -> None:
        route = respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        await provider.search(SearchQuery(text="q", language="tr", region="tr"))

        params = route.calls[0].request.url.params
        assert params["search_lang"] == "tr"
        assert params["country"] == "TR"

    @respx.mock
    async def test_offset_is_converted_to_a_page_number(
        self, provider: BraveSearchProvider
    ) -> None:
        route = respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        await provider.search(SearchQuery(text="q", max_results=10, offset=20))

        assert int(route.calls[0].request.url.params["offset"]) == 2

    @respx.mock
    async def test_api_key_never_appears_in_the_url(
        self, provider: BraveSearchProvider
    ) -> None:
        """A key in a query string leaks into logs and referrers."""
        route = respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        await provider.search(SearchQuery(text="q"))

        assert "test-key" not in str(route.calls[0].request.url)


class TestServiceIntegration:
    """Brave is one implementation; the core must not depend on it."""

    @respx.mock
    async def test_works_through_the_search_service(self) -> None:
        respx.get(BRAVE_ENDPOINT).mock(
            return_value=httpx.Response(200, json=brave_payload())
        )

        registry = SearchProviderRegistry()
        registry.register(BraveSearchProvider(api_key="test-key"))

        outcome = await SearchService(registry=registry).search(
            SearchQuery(text="Erkan Şahin github")
        )

        assert outcome.succeeded is True
        assert outcome.results[0].provider == "brave"

    @respx.mock
    async def test_unconfigured_brave_degrades_the_run(self) -> None:
        registry = SearchProviderRegistry()
        registry.register(BraveSearchProvider(api_key=""))

        outcome = await SearchService(registry=registry).search(SearchQuery(text="q"))

        assert outcome.succeeded is False
        assert outcome.results == []

    @respx.mock
    async def test_rate_limited_brave_does_not_end_the_run(self) -> None:
        respx.get(BRAVE_ENDPOINT).mock(return_value=httpx.Response(429))

        registry = SearchProviderRegistry()
        registry.register(BraveSearchProvider(api_key="test-key"))

        outcome = await SearchService(registry=registry).search(SearchQuery(text="q"))

        assert outcome.succeeded is False
        assert "rate limit" in (outcome.error or "")


class TestCost:
    async def test_defaults_to_zero_rather_than_a_guess(self) -> None:
        """Prices change; the budget engine must not assume a stale one."""
        assert BraveSearchProvider(api_key="k").estimated_cost(SearchQuery(text="q")) == 0.0

    async def test_cost_is_configurable(self) -> None:
        provider = BraveSearchProvider(api_key="k", cost_per_query=0.005)

        assert provider.estimated_cost(SearchQuery(text="q")) == 0.005
