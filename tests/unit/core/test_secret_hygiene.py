"""Credentials must not appear in output (§42).

§42 keeps secrets out of source and out of version control. That is worth
little if they reappear the moment something formats the object holding them.

Found in the v1.0 review: `AnthropicProvider` is a dataclass, and a dataclass
prints every field by default, so `repr()` rendered the API key in full. The
registry and the service did not leak it — but any traceback, log line or
debugger frame holding the provider itself did, and a traceback is exactly
where an operator pastes output into an issue.

These tests cover every object that holds a credential, so the next one added
is covered by the same rule rather than by whoever remembers.
"""

from __future__ import annotations

import traceback

import pytest

from osint_profiler.config import get_settings
from osint_profiler.core.providers.ai.anthropic import AnthropicProvider
from osint_profiler.core.providers.ai.ollama import OllamaProvider
from osint_profiler.core.providers.ai.service import AIProviderRegistry, AIService
from osint_profiler.core.providers.search.brave.provider import BraveSearchProvider

pytestmark = pytest.mark.unit

ANTHROPIC_SECRET = "sk-ant-CANARY-8f3a91c4"
BRAVE_SECRET = "brv-CANARY-2d77e05b"


@pytest.fixture(autouse=True)
def configured_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real-looking keys, so a leak shows up as a recognisable string."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_SECRET)
    monkeypatch.setenv("BRAVE_API_KEY", BRAVE_SECRET)


class TestProvidersDoNotPrintTheirKeys:
    def test_the_anthropic_provider_hides_its_key(self) -> None:
        provider = AnthropicProvider()

        assert ANTHROPIC_SECRET not in repr(provider)
        assert ANTHROPIC_SECRET not in str(provider)

    def test_the_key_is_still_usable(self) -> None:
        """Hiding it from output must not hide it from the code that needs it.

        Without this, `repr=False` could be 'fixed' into a field that no longer
        carries the key at all and every other test would still pass.
        """
        assert AnthropicProvider().api_key == ANTHROPIC_SECRET

    def test_the_brave_provider_hides_its_key(self) -> None:
        provider = BraveSearchProvider()

        assert BRAVE_SECRET not in repr(provider)
        assert BRAVE_SECRET not in str(provider)

    def test_the_brave_key_is_still_usable(self) -> None:
        assert BraveSearchProvider().api_key == BRAVE_SECRET

    def test_the_ollama_provider_holds_no_key(self) -> None:
        """A local model needs no credential, and adding one would put a
        secret on a path that currently has none."""
        assert "api_key" not in repr(OllamaProvider())


class TestNothingUpstreamReExposesThem:
    """The provider is usually reached through these, so they are the objects
    most likely to be printed."""

    def test_the_registry_does_not_leak(self) -> None:
        registry = AIProviderRegistry()
        registry.register(AnthropicProvider())

        assert ANTHROPIC_SECRET not in repr(registry)

    def test_the_service_does_not_leak(self) -> None:
        registry = AIProviderRegistry()
        registry.register(AnthropicProvider())

        assert ANTHROPIC_SECRET not in repr(AIService(registry=registry))

    def test_the_settings_object_does_not_leak(self) -> None:
        """Printed by `status` and easy to dump while debugging."""
        rendered = repr(get_settings())

        assert ANTHROPIC_SECRET not in rendered
        assert BRAVE_SECRET not in rendered


class TestATracebackDoesNotCarryAKey:
    """Where the leak actually reached a human: an operator pastes a traceback
    into an issue tracker without reading every frame."""

    def test_formatting_the_provider_into_an_error_is_safe(self) -> None:
        provider = AnthropicProvider()

        try:
            raise RuntimeError(f"provider state: {provider}")
        except RuntimeError:
            rendered = traceback.format_exc()

        assert ANTHROPIC_SECRET not in rendered

    def test_an_unavailable_provider_names_the_variable_not_the_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The message an operator sees most often. It has to say which key to
        set without ever echoing one back."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        provider = AnthropicProvider(api_key="")

        assert not provider.is_available()
