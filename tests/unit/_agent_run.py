"""What the agent-mode tests of both interfaces share: a stubbed GitHub.

`erkanx99` is the operator's seed and its bio points at two strangers. Which of
the three were requested is what most of those tests are about.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import respx

from osint_profiler.core.investigation import agent_session
from osint_profiler.core.providers.ai.base import AIFinding, AIRequest, AIResult, TokenUsage
from osint_profiler.core.providers.ai.conversation import (
    ConverseRequest,
    ConverseResponse,
    StopReason,
    ToolCall,
)
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.security.http_client import HttpClientConfig
from tests.unit.core._http_stub import PatchedClient

API = "https://api.github.com/users"
BIO = "Security engineer. See also @bobsmith and @carol, or mail me@example.org"


@contextmanager
def stubbed_github(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    def client(**kwargs: Any) -> PatchedClient:
        config = HttpClientConfig(per_host_delay=0, max_retries=0)
        return PatchedClient(config=config, **kwargs)

    monkeypatch.setattr(agent_session, "SecureHttpClient", client)
    with respx.mock(assert_all_called=False) as router:
        for login, bio in (("erkanx99", BIO), ("bobsmith", "Baker"), ("carol", "Singer")):
            router.get(url__startswith=f"{API}/{login}/").respond(json=[])
            serve(router, login, bio)
        yield router


def serve(router: respx.MockRouter, login: str, bio: str) -> None:
    router.get(f"{API}/{login}").respond(
        json={
            "login": login,
            "html_url": f"https://github.com/{login}",
            "name": login.title(),
            "bio": bio,
        }
    )


def fetched(router: respx.MockRouter) -> set[str]:
    """Accounts anything was requested about."""
    return {str(call.request.url).removeprefix(f"{API}/").split("/")[0] for call in router.calls}


class Overreaching(MockAIProvider):
    """Reads the account, claims more than it says, and is caught at it."""

    CLAIM = "A security engineer maintains cybersecurity-related open-source projects"
    PART = "cybersecurity-related open-source projects"

    async def converse(self, request: ConverseRequest) -> ConverseResponse:
        ids = re.findall(r'"id": "([0-9a-f-]{36})"', str(request.turns))
        call = ("github", {"username": "erkanx99", "reason": "the supplied handle"})
        if ids:
            found = {
                "finding": self.CLAIM,
                "evidence_ids": ids[:1],
                "confidence": 0.5,
                "type": "inference",
                "reasoning_summary": "the bio says so",
                "contradictions": [],
            }
            call = ("conclude", {"summary": "s", "findings": [found]})
        return ConverseResponse(
            text="",
            tool_calls=(ToolCall("c", *call),),
            stop_reason=StopReason.TOOL_USE,
            usage=TokenUsage(1, 1),
        )

    async def analyze(self, request: AIRequest) -> AIResult:
        cited = (request.evidence[0].id,)
        self.default_findings = [
            AIFinding(self.CLAIM, cited, 0.9, reasoning_summary=self.PART)
        ]
        return await super().analyze(request)
