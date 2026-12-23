"""In-memory AI provider for tests and offline development.

Exists so every layer above — the analysts, the critic, the orchestrator —
can be exercised without an API key, without network access and at no cost.

Two things it deliberately does *not* do.

It does not pretend to reason. Canned responses are keyed by task, so a test
says what the model returns and then asserts what the platform did with it.
A provider that improvised would make those tests non-deterministic for no
gain.

It does not skip validation. Responses go through the same `validate_findings`
every real provider must use, which means a test can hand it a finding citing
invented evidence and watch the boundary reject it. That path matters more
than the happy one: it is the guard standing between a model's assertion and
the graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.providers.ai.base import (
    AIFinding,
    AIProvider,
    AIProviderUnavailableError,
    AIRequest,
    AIResponseError,
    AIResult,
    TokenUsage,
    validate_findings,
)
from osint_profiler.core.providers.ai.conversation import (
    ConverseRequest,
    ConverseResponse,
)


@dataclass
class MockAIProvider(AIProvider):
    """Returns canned findings, optionally keyed by task.

    `responses` maps a task name to the findings it should return. Anything
    not listed falls back to `default_findings`, so a test only specifies the
    tasks it cares about.
    """

    is_cloud = False

    name: str = "mock"
    model: str = "mock-1"
    responses: dict[str, list[AIFinding]] = field(default_factory=dict)
    default_findings: list[AIFinding] = field(default_factory=list)
    available: bool = True
    cost_per_call: float = 0.0
    #: Requests seen so far, so tests can assert what was actually asked —
    #: including that evidence never reached the instructions field.
    calls: list[AIRequest] = field(default_factory=list)
    #: When set, every call raises this instead of returning. Callers must
    #: survive a provider failing, and this is how that path gets exercised.
    failure: Exception | None = None
    #: Tokens each call reports. Fixed rather than counted: the budget wiring
    #: is what these tests check, not the accuracy of a token estimate.
    usage: TokenUsage = field(
        default_factory=lambda: TokenUsage(prompt_tokens=100, completion_tokens=50)
    )
    #: Turns `converse` replays, in order. Each states its own usage.
    script: list[ConverseResponse] = field(default_factory=list)
    #: Conversation requests seen so far, the counterpart of `calls`.
    conversations: list[ConverseRequest] = field(default_factory=list)

    async def analyze(self, request: AIRequest) -> AIResult:
        """Return the canned response for `request`."""
        self.calls.append(request)
        self._raise_if_failing()

        raw = self.responses.get(request.task, self.default_findings)
        findings, rejected = validate_findings(
            list(raw), allowed_evidence_ids=request.evidence_ids
        )

        return AIResult(
            findings=tuple(findings),
            provider=self.name,
            model=self.model,
            usage=self.usage,
            cost=self.cost_per_call,
            rejected=tuple(rejected),
        )

    async def converse(self, request: ConverseRequest) -> ConverseResponse:
        """Return the next scripted turn.

        Running past the script raises: improvising an ending would let a loop
        that asks once too often pass its test.
        """
        self.conversations.append(request)
        self._raise_if_failing()

        position = len(self.conversations) - 1
        if position >= len(self.script):
            raise AIResponseError(
                f"the {self.name} provider's script has no turn {position + 1}"
            )
        return self.script[position]

    def _raise_if_failing(self) -> None:
        if not self.available:
            raise AIProviderUnavailableError(f"{self.name} provider is not configured")
        if self.failure is not None:
            raise self.failure

    def is_available(self) -> bool:
        return self.available

    def estimated_cost(self, request: AIRequest) -> float:
        del request
        return self.cost_per_call

    @property
    def last_request(self) -> AIRequest | None:
        """The most recent request, for tests asserting on what was sent."""
        return self.calls[-1] if self.calls else None
