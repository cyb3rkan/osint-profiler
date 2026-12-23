"""strict_local means no cloud model is asked anything, whoever the vendor is.

One guard in the provider base class does the refusing. Most of these use a
provider invented here that knows nothing about privacy modes, because the
promise is about the next provider as much as the present ones.
"""

from __future__ import annotations

from typing import Any

import pytest

from osint_profiler.core.providers.ai.anthropic import AnthropicProvider
from osint_profiler.core.providers.ai.base import (
    AIProvider,
    AIProviderUnavailableError,
    AIRequest,
    AIResult,
)
from osint_profiler.core.providers.ai.conversation import (
    ConverseRequest,
    ConverseResponse,
    StopReason,
    UserTurn,
)
from osint_profiler.core.providers.ai.factory import build_ai_service, build_registry
from osint_profiler.core.providers.ai.groq import GroqProvider
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.providers.ai.ollama import OllamaProvider

pytestmark = pytest.mark.unit

ANALYSIS = AIRequest(instructions="x")
TURN = ConverseRequest(system="s", turns=(UserTurn("u"),))


class NewVendor(AIProvider):
    """Written by someone who never heard of privacy modes."""

    name = "newvendor"

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def analyze(self, request: AIRequest) -> AIResult:
        self.sent.append("analyze")
        return AIResult(findings=(), provider=self.name)

    async def converse(self, request: ConverseRequest) -> ConverseResponse:
        self.sent.append("converse")
        return ConverseResponse(stop_reason=StopReason.END_TURN)

    def is_available(self) -> bool:
        return True


class NewModel(NewVendor):
    """Inherits its methods rather than defining them."""

    name = "newmodel"


class ExplodingClient:
    """Any use at all is a failure."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the client was used: {name}")


@pytest.fixture(autouse=True)
def strict_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OSINT_PRIVACY_MODE", "strict_local")
    monkeypatch.delenv("OSINT_AI_PROVIDER", raising=False)


def cloud_providers() -> list[AIProvider]:
    return [
        AnthropicProvider(api_key="k", client=ExplodingClient()),
        GroqProvider(api_key="k"),
        NewVendor(),
        NewModel(),
    ]


@pytest.mark.parametrize("provider", cloud_providers(), ids=lambda p: p.name)
class TestCloudProvidersAreRefused:
    @pytest.mark.asyncio
    async def test_before_anything_is_sent(self, provider: AIProvider) -> None:
        with pytest.raises(AIProviderUnavailableError, match="strict_local") as analyzing:
            await provider.analyze(ANALYSIS)
        with pytest.raises(AIProviderUnavailableError, match="strict_local"):
            await provider.converse(TURN)

        assert provider.name in str(analyzing.value)
        assert getattr(provider, "sent", []) == []

    def test_and_are_not_offered_to_a_run(self, provider: AIProvider) -> None:
        assert not provider.is_available()
        assert not build_registry(extra=[provider]).available()

    def test_until_the_operator_allows_it(
        self, monkeypatch: pytest.MonkeyPatch, provider: AIProvider
    ) -> None:
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")

        assert provider.is_available()


class TestLocalProvidersAreNot:
    @pytest.mark.asyncio
    async def test_a_local_provider_runs(self) -> None:
        mock = MockAIProvider()

        await mock.analyze(ANALYSIS)

        assert mock.is_available()
        assert mock.privacy_refusal() == ""

    def test_ollama_is_chosen_over_a_refused_cloud_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "k")
        monkeypatch.setenv("OSINT_AI_PROVIDER", "ollama")

        assert OllamaProvider().is_available()
        assert build_ai_service().provider_names() == ["ollama"]
