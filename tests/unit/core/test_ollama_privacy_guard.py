"""In strict_local, Ollama runs only when it is on this machine.

`OLLAMA_BASE_URL` can name any host, and evidence sent to another one has left
the machine whatever the provider is called.
"""

from __future__ import annotations

import httpx
import pytest

from osint_profiler.core.providers.ai.base import AIProviderUnavailableError, AIRequest
from osint_profiler.core.providers.ai.factory import build_ai_service
from osint_profiler.core.providers.ai.ollama import OllamaProvider

pytestmark = pytest.mark.unit

ANALYSIS = AIRequest(instructions="x")

LOCAL = [
    "http://localhost:11434",
    "http://LOCALHOST:11434/",
    "http://127.0.0.1:11434",
    "http://[::1]:11434",
]

REMOTE = [
    "http://ollama.example.com:11434",
    # The operator's network is not the operator's machine.
    "http://192.168.1.10:11434",
    "http://host.docker.internal:11434",
    # Listens everywhere, but is not an address that names this machine.
    "http://0.0.0.0:11434",
    # Each of these only looks local.
    "http://localhost.example.com:11434",
    "http://127.0.0.1.example.com:11434",
    "http://localhost@example.com:11434",
    "http://localhost:11434@example.com",
    "http://example.com/localhost",
    "http://example.com#@localhost",
    "http://[::1",
]


@pytest.fixture(autouse=True)
def strict_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OSINT_PRIVACY_MODE", "strict_local")
    monkeypatch.setenv("OSINT_AI_PROVIDER", "ollama")


def recording_client(sent: list[str]) -> httpx.AsyncClient:
    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.host)
        return httpx.Response(200, json={"message": {"content": '{"findings": []}'}})

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("url", LOCAL)
class TestOnThisMachine:
    @pytest.mark.asyncio
    async def test_it_runs(self, url: str) -> None:
        sent: list[str] = []

        await OllamaProvider(base_url=url, client=recording_client(sent)).analyze(ANALYSIS)

        assert len(sent) == 1

    def test_it_is_offered_to_a_run(
        self, monkeypatch: pytest.MonkeyPatch, url: str
    ) -> None:
        monkeypatch.setenv("OLLAMA_BASE_URL", url)

        assert build_ai_service().provider_names() == ["ollama"]


@pytest.mark.parametrize("url", REMOTE)
class TestAnywhereElse:
    @pytest.mark.asyncio
    async def test_it_is_refused_before_anything_is_sent(self, url: str) -> None:
        sent: list[str] = []
        provider = OllamaProvider(base_url=url, client=recording_client(sent))

        with pytest.raises(AIProviderUnavailableError, match="strict_local") as refused:
            await provider.analyze(ANALYSIS)

        assert "OLLAMA_BASE_URL" in str(refused.value)
        assert sent == []

    def test_it_is_not_offered_to_a_run(
        self, monkeypatch: pytest.MonkeyPatch, url: str
    ) -> None:
        monkeypatch.setenv("OLLAMA_BASE_URL", url)

        assert build_ai_service().provider_names() == []


def test_a_remote_server_runs_once_the_operator_allows_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")

    assert OllamaProvider(base_url="http://192.168.1.10:11434").is_available()


@pytest.mark.asyncio
async def test_a_local_server_is_not_reached_through_a_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP_PROXY applies to localhost too, and the proxy would read the evidence."""
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example.com:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    url = "http://localhost:11434"

    client = OllamaProvider(base_url=url)._client()
    direct = client._transport_for_url(httpx.URL(url)) is client._transport
    await client.aclose()

    assert direct
