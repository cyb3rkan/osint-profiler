"""In-memory search provider for tests and offline development.

Exists so the whole pipeline — collectors, evidence, graph — can be exercised
without an API key, without network access and at no cost. Results are
deterministic, which matters because a test that depends on live search
results is a test that fails for reasons unrelated to the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.providers.search.base import (
    SearchProvider,
    SearchProviderUnavailableError,
    SearchQuery,
    SearchResponse,
    SearchResult,
    normalize_results,
)


@dataclass
class MockSearchProvider(SearchProvider):
    """Returns canned results, optionally keyed by query text.

    `responses` maps a query string to the results it should return. Anything
    not listed falls back to `default_results`, so a test only has to specify
    the queries it actually cares about.
    """

    is_cloud = False

    name: str = "mock"
    responses: dict[str, list[SearchResult]] = field(default_factory=dict)
    default_results: list[SearchResult] = field(default_factory=list)
    available: bool = True
    cost_per_query: float = 0.0
    #: Queries seen so far, so tests can assert what was actually asked.
    calls: list[SearchQuery] = field(default_factory=list)
    #: When set, every search raises this instead of returning — used to
    #: exercise the failure paths callers must survive.
    failure: Exception | None = None

    async def search(self, query: SearchQuery) -> SearchResponse:
        """Return the canned response for `query`."""
        self.calls.append(query)

        if not self.available:
            raise SearchProviderUnavailableError(
                f"{self.name} provider is not configured"
            )
        if self.failure is not None:
            raise self.failure

        raw = self.responses.get(query.text, self.default_results)
        results, rejected = normalize_results(
            raw[: query.max_results], provider=self.name
        )

        return SearchResponse(
            query=query,
            results=results,
            provider=self.name,
            rejected=rejected,
        )

    def is_available(self) -> bool:
        return self.available

    def estimated_cost(self, query: SearchQuery) -> float:
        return self.cost_per_query


def result(url: str, *, title: str = "", snippet: str = "") -> SearchResult:
    """Build a mock result with sensible defaults, for terser tests."""
    return SearchResult(
        title=title or url,
        url=url,
        snippet=snippet,
    )
