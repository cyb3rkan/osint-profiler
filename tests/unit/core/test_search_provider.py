"""Search provider interface tests.

Search results are third-party text destined for a fetcher and a model, so the
validation boundary is exercised as carefully as the happy path.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.providers.search.base import (
    MAX_SNIPPET_LENGTH,
    SearchProviderUnavailableError,
    SearchQuery,
    SearchQueryError,
    SearchResult,
    normalize_results,
)
from osint_profiler.core.providers.search.mock import MockSearchProvider, result

pytestmark = pytest.mark.asyncio


class TestSearchQuery:
    async def test_rejects_blank_text(self) -> None:
        with pytest.raises(SearchQueryError, match="required"):
            SearchQuery(text="   ")

    async def test_rejects_nonsense_limits(self) -> None:
        with pytest.raises(SearchQueryError):
            SearchQuery(text="erkan", max_results=0)
        with pytest.raises(SearchQueryError):
            SearchQuery(text="erkan", offset=-1)

    async def test_carries_provider_neutral_options(self) -> None:
        """Switching engines must not mean rewriting the callers."""
        query = SearchQuery(
            text="erkan", site="github.com", language="tr", region="TR", offset=10
        )

        assert query.site == "github.com"
        assert query.language == "tr"
        assert query.offset == 10


class TestResultValidation:
    """Provider output is untrusted; unusable results never reach the fetcher."""

    @pytest.mark.parametrize(
        "url",
        [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,<script>",
            "mailto:someone@example.com",
            "",
            "   ",
            "not-a-url",
        ],
    )
    async def test_unfetchable_urls_are_discarded(self, url: str) -> None:
        usable, rejected = normalize_results(
            [SearchResult(title="t", url=url)], provider="mock"
        )

        assert usable == []
        assert rejected == 1

    async def test_web_urls_are_kept(self) -> None:
        usable, rejected = normalize_results(
            [
                SearchResult(title="a", url="https://example.com/a"),
                SearchResult(title="b", url="http://example.com/b"),
            ],
            provider="mock",
        )

        assert len(usable) == 2
        assert rejected == 0

    async def test_oversized_snippet_is_truncated(self) -> None:
        """Snippets are attacker-influenced text headed for a model's context."""
        usable, _ = normalize_results(
            [SearchResult(title="t", url="https://example.com", snippet="x" * 5000)],
            provider="mock",
        )

        assert len(usable[0].snippet) <= MAX_SNIPPET_LENGTH

    async def test_results_are_ranked_in_order(self) -> None:
        usable, _ = normalize_results(
            [
                SearchResult(title="first", url="https://example.com/1"),
                SearchResult(title="second", url="https://example.com/2"),
            ],
            provider="mock",
        )

        assert [r.rank for r in usable] == [1, 2]

    async def test_rank_skips_rejected_results(self) -> None:
        """Ranks must be contiguous over what survived, not over raw input."""
        usable, _ = normalize_results(
            [
                SearchResult(title="ok", url="https://example.com/1"),
                SearchResult(title="bad", url="javascript:void(0)"),
                SearchResult(title="ok", url="https://example.com/2"),
            ],
            provider="mock",
        )

        assert [r.rank for r in usable] == [1, 2]

    async def test_provider_is_stamped_on_every_result(self) -> None:
        """Evidence derived from search has to name where it came from."""
        usable, _ = normalize_results(
            [SearchResult(title="t", url="https://example.com")], provider="brave"
        )

        assert usable[0].provider == "brave"


class TestMockProvider:
    async def test_returns_configured_results(self) -> None:
        provider = MockSearchProvider(
            responses={"erkan": [result("https://github.com/erkan", title="Profile")]}
        )

        response = await provider.search(SearchQuery(text="erkan"))

        assert len(response) == 1
        assert response.results[0].url == "https://github.com/erkan"
        assert response.provider == "mock"

    async def test_falls_back_to_defaults(self) -> None:
        provider = MockSearchProvider(
            default_results=[result("https://example.com/generic")]
        )

        response = await provider.search(SearchQuery(text="anything"))

        assert len(response) == 1

    async def test_honours_max_results(self) -> None:
        provider = MockSearchProvider(
            default_results=[result(f"https://example.com/{i}") for i in range(20)]
        )

        response = await provider.search(SearchQuery(text="q", max_results=3))

        assert len(response) == 3

    async def test_records_the_queries_it_was_asked(self) -> None:
        provider = MockSearchProvider()

        await provider.search(SearchQuery(text="first"))
        await provider.search(SearchQuery(text="second"))

        assert [q.text for q in provider.calls] == ["first", "second"]

    async def test_unavailable_provider_raises(self) -> None:
        provider = MockSearchProvider(available=False)

        with pytest.raises(SearchProviderUnavailableError):
            await provider.search(SearchQuery(text="erkan"))

    async def test_validates_its_own_output(self) -> None:
        provider = MockSearchProvider(
            default_results=[
                result("https://example.com/ok"),
                result("javascript:alert(1)"),
            ]
        )

        response = await provider.search(SearchQuery(text="q"))

        assert len(response) == 1
        assert response.rejected == 1


class TestCostEstimation:
    async def test_defaults_to_free(self) -> None:
        """A free provider must not have charges invented for it."""
        assert MockSearchProvider().estimated_cost(SearchQuery(text="q")) == 0.0

    async def test_reports_configured_cost(self) -> None:
        provider = MockSearchProvider(cost_per_query=0.005)

        assert provider.estimated_cost(SearchQuery(text="q")) == 0.005
