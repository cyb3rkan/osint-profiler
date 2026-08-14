"""Brave Web Search — the reference search provider.

Brave is one implementation of `SearchProvider`, not a dependency of the core.
Nothing outside this package names it, and an investigation runs without it.

The provider is responsible for three things and deliberately no more:

* speaking Brave's dialect (its parameter names, its response shape),
* translating its failures into the interface's error types, and
* handing back results that have been through the shared validation.

Everything else — caching, ranking policy, what happens when it is missing —
belongs to the search service, so swapping engines never means reimplementing
that behaviour.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import httpx

from osint_profiler.core.providers.search.base import (
    SearchProvider,
    SearchProviderError,
    SearchProviderUnavailableError,
    SearchQuery,
    SearchQueryError,
    SearchResponse,
    SearchResult,
    normalize_results,
)

BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

#: Brave caps a page at 20 results and the offset at 9 pages.
MAX_COUNT = 20
MAX_OFFSET = 9

#: Price per request in USD. Plans differ and change, so this is a
#: configuration default rather than a fact about Brave: the budget engine
#: must never assume a hard-coded price is still correct.
DEFAULT_COST_PER_QUERY = 0.0


class BraveSearchProvider(SearchProvider):
    """Brave Web Search backend.

    The API key comes from the environment (BYOK); it is never written to
    logs, errors, or evidence.
    """

    name = "brave"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = 10.0,
        cost_per_query: float = DEFAULT_COST_PER_QUERY,
        endpoint: str = BRAVE_ENDPOINT,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("BRAVE_API_KEY", "")).strip()
        self.timeout = timeout
        self.cost_per_query = cost_per_query
        self.endpoint = endpoint
        self._client = client

    def is_available(self) -> bool:
        """Whether a key is configured. Without one the service skips Brave."""
        return bool(self.api_key)

    def estimated_cost(self, query: SearchQuery) -> float:
        return self.cost_per_query

    async def search(self, query: SearchQuery) -> SearchResponse:
        """Run `query` against Brave and return normalized results."""
        if not self.is_available():
            raise SearchProviderUnavailableError(
                "No Brave API key configured; set BRAVE_API_KEY to enable this provider"
            )

        payload = await self._request(self._build_params(query))
        results, rejected = normalize_results(
            self._parse_results(payload), provider=self.name
        )

        return SearchResponse(
            query=query,
            results=results,
            provider=self.name,
            rejected=rejected,
        )

    def _build_params(self, query: SearchQuery) -> dict[str, str | int]:
        """Translate a neutral query into Brave's parameters."""
        text = query.text.strip()
        if query.site:
            # Brave has no site parameter; the operator goes in the query.
            text = f"{text} site:{query.site.strip()}"

        params: dict[str, str | int] = {
            "q": text,
            "count": min(query.max_results, MAX_COUNT),
        }

        if query.offset:
            page = query.offset // max(query.max_results, 1)
            params["offset"] = min(page, MAX_OFFSET)
        if query.language:
            params["search_lang"] = query.language.strip().lower()
        if query.region:
            params["country"] = query.region.strip().upper()

        return params

    async def _request(self, params: dict[str, str | int]) -> dict[str, Any]:
        """Call the API, mapping transport and status failures onto our errors."""
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
        }

        client = self._client
        owns_client = client is None
        if client is None:
            client = httpx.AsyncClient(timeout=self.timeout)

        try:
            response = await client.get(self.endpoint, params=params, headers=headers)
        except httpx.HTTPError as exc:
            raise SearchProviderError(f"Brave request failed: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

        self._raise_for_status(response)

        try:
            payload: dict[str, Any] = response.json()
        except ValueError as exc:
            raise SearchProviderError("Brave returned a malformed JSON body") from exc

        return payload

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Turn an error status into the right exception type.

        Auth and quota problems are 'unavailable' — the provider cannot run at
        all, and the service should carry on without it. A rejected query is a
        query error, which is worth surfacing to the caller.
        """
        status = response.status_code

        if status in (401, 403):
            raise SearchProviderUnavailableError(
                "Brave rejected the API key; check BRAVE_API_KEY"
            )
        if status == 429:
            raise SearchProviderUnavailableError(
                f"Brave rate limit reached{self._reset_hint(response)}"
            )
        if status == 422:
            raise SearchQueryError("Brave rejected the query as invalid")
        if status >= 400:
            raise SearchProviderError(f"Brave returned HTTP {status}")

    @staticmethod
    def _reset_hint(response: httpx.Response) -> str:
        """Append when the quota resets, if Brave said."""
        reset = response.headers.get("x-ratelimit-reset")
        return f"; resets in {reset}s" if reset else ""

    @staticmethod
    def _parse_results(payload: dict[str, Any]) -> list[SearchResult]:
        """Extract results from Brave's response shape.

        Written defensively: a provider that changes its JSON should degrade to
        fewer results, not crash the investigation. Anything unrecognized is
        skipped rather than guessed at.
        """
        web = payload.get("web")
        if not isinstance(web, dict):
            return []

        entries = web.get("results")
        if not isinstance(entries, list):
            return []

        results: list[SearchResult] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            url = entry.get("url")
            if not isinstance(url, str):
                continue

            results.append(
                SearchResult(
                    title=_as_text(entry.get("title")),
                    url=url,
                    snippet=_as_text(entry.get("description")),
                    published_at=_as_datetime(entry.get("page_age")),
                )
            )

        return results


def _as_text(value: object) -> str:
    """Return `value` as a string, or empty if it is not usable text."""
    return value if isinstance(value, str) else ""


def _as_datetime(value: object) -> datetime | None:
    """Parse an ISO timestamp if one is present and well-formed."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
