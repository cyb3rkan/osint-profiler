"""Search factory tests — configuration to a usable service."""

from __future__ import annotations

import pytest

from osint_profiler.core.providers.search.base import SearchQuery
from osint_profiler.core.providers.search.factory import (
    available_provider_names,
    build_registry,
    build_search_service,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def no_ambient_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a developer's real key influence the suite."""
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def cloud_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default mode is strict_local, where a cloud engine is refused."""
    monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")


class TestRegistryConstruction:
    async def test_known_providers_are_registered(self) -> None:
        assert "brave" in build_registry()

    async def test_keyless_provider_is_registered_but_unavailable(self) -> None:
        """Registered-but-unavailable is more useful than absent.

        The operator can then be told a provider needs a key, rather than
        wondering why search did nothing.
        """
        registry = build_registry()

        assert registry.get("brave") is not None
        assert registry.available() == []

    async def test_provider_becomes_available_with_a_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "test-key")

        assert available_provider_names() == ["brave"]


class TestServiceConstruction:
    async def test_service_runs_without_any_configured_provider(self) -> None:
        """The core must work with no search key at all."""
        outcome = await build_search_service().search(SearchQuery(text="erkan"))

        assert outcome.succeeded is False
        assert outcome.results == []
        assert outcome.error is not None

    async def test_has_provider_reflects_configuration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert build_search_service().has_provider() is False

        monkeypatch.setenv("BRAVE_API_KEY", "test-key")
        assert build_search_service().has_provider() is True

    async def test_default_provider_is_honoured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "test-key")
        service = build_search_service(default_provider="brave")

        assert service.default_provider == "brave"
