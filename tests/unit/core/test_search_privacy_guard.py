"""strict_local means no cloud search engine is asked anything.

The search counterpart of `test_ai_privacy_guard`. A query carries the
subject's name, so sending one is a disclosure. Most of these use a provider
invented here that knows nothing about privacy modes, because the guard has to
cover the next engine as much as the present one.
"""

from __future__ import annotations

from typing import Any

import pytest

from osint_profiler.core.providers.search.base import (
    SearchProvider,
    SearchProviderUnavailableError,
    SearchQuery,
    SearchResponse,
)
from osint_profiler.core.providers.search.brave.provider import BraveSearchProvider
from osint_profiler.core.providers.search.factory import (
    available_provider_names,
    build_search_service,
)
from osint_profiler.core.providers.search.mock import MockSearchProvider
from osint_profiler.core.providers.search.service import (
    SearchProviderRegistry,
    SearchService,
)

pytestmark = pytest.mark.unit

QUERY = SearchQuery(text="the subject")


class NewEngine(SearchProvider):
    """Written by someone who never heard of privacy modes."""

    name = "newengine"

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def search(self, query: SearchQuery) -> SearchResponse:
        self.sent.append(query.text)
        return SearchResponse(query=query, provider=self.name)


class NewEngineWithAKey(NewEngine):
    """Answers `is_available` itself, without calling the base class."""

    name = "keyed"

    def is_available(self) -> bool:
        return True


class ExplodingClient:
    """Any use at all is a failure."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the client was used: {name}")


@pytest.fixture(autouse=True)
def strict_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OSINT_PRIVACY_MODE", "strict_local")


def service_with(provider: SearchProvider) -> SearchService:
    registry = SearchProviderRegistry()
    registry.register(provider)
    return SearchService(registry=registry)


def cloud_engines() -> list[SearchProvider]:
    return [
        BraveSearchProvider(api_key="k", client=ExplodingClient()),  # type: ignore[arg-type]
        NewEngine(),
        NewEngineWithAKey(),
    ]


@pytest.mark.parametrize("provider", cloud_engines(), ids=lambda p: p.name)
class TestCloudEnginesAreRefused:
    @pytest.mark.asyncio
    async def test_before_anything_is_sent(self, provider: SearchProvider) -> None:
        with pytest.raises(SearchProviderUnavailableError, match="strict_local") as refused:
            await provider.search(QUERY)

        assert provider.name in str(refused.value)
        assert getattr(provider, "sent", []) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("named", [True, False])
    async def test_and_the_service_says_why(
        self, provider: SearchProvider, named: bool
    ) -> None:
        """"Not configured" would send an operator looking for a missing key."""
        outcome = await service_with(provider).search(
            QUERY, provider=provider.name if named else None
        )

        assert not outcome.succeeded
        assert "strict_local" in (outcome.error or "")
        assert getattr(provider, "sent", []) == []

    def test_and_are_not_offered_to_a_run(self, provider: SearchProvider) -> None:
        assert not provider.is_available()
        assert not service_with(provider).has_provider()

    def test_until_the_operator_allows_it(
        self, monkeypatch: pytest.MonkeyPatch, provider: SearchProvider
    ) -> None:
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")

        assert provider.is_available()


class TestWhatIsConfigured:
    def test_a_brave_key_does_not_make_brave_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "k")

        assert available_provider_names() == []
        assert not build_search_service().has_provider()

    @pytest.mark.asyncio
    async def test_a_local_engine_runs(self) -> None:
        outcome = await service_with(MockSearchProvider()).search(QUERY)

        assert outcome.succeeded
