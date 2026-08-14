"""AI service tests.

The service exists so three guarantees hold in one place rather than in every
agent that wants a model:

* **The budget binds before the call.** §30 asks for a hard ceiling, and a
  ceiling checked after the request is a receipt.
* **A missing provider degrades the run.** BYOK means no key is the normal
  case, and "no model was configured" must never read as "the model found
  nothing".
* **Ordinary failure comes back as a value.** Analysts calling this mid-
  pipeline should not have to wrap every call, because a caller who wraps
  everything eventually swallows a real error too.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits, Resource
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
)
from osint_profiler.core.providers.ai.base import (
    AIFinding,
    AIProviderError,
    AIProviderUnavailableError,
    AIRequest,
    AIResponseError,
    TokenUsage,
)
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.providers.ai.service import (
    AIProviderRegistry,
    AIService,
)

pytestmark = pytest.mark.asyncio


def make_evidence(evidence_id: str = "ev-1") -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="web",
        source_url="https://example.test/page",
        collector="website",
        content_hash="a" * 64,
        data_type=EvidenceType.OBSERVATION,
        raw_value="a public claim",
        normalized_value="a public claim",
        confidence=Confidence(score=0.6, explanation="observed"),
        source_reliability=SourceReliability.MEDIUM,
    )


def make_request(task: str = "analysis") -> AIRequest:
    return AIRequest(
        instructions="Summarize what the evidence supports.",
        evidence=(make_evidence(),),
        task=task,
    )


def make_finding(evidence_ids: tuple[str, ...] = ("ev-1",)) -> AIFinding:
    return AIFinding(
        finding="The subject publishes under one handle",
        evidence_ids=evidence_ids,
        confidence=0.75,
    )


def service_with(provider: MockAIProvider, budget: BudgetEngine | None = None):
    registry = AIProviderRegistry()
    registry.register(provider)
    return AIService(registry=registry, budget=budget)


class TestNoProviderConfigured:
    """The normal state of a BYOK platform with no key set."""

    async def test_an_empty_registry_reports_unavailable(self):
        outcome = await AIService().analyze(make_request())

        assert outcome.unavailable
        assert not outcome.succeeded
        assert outcome.findings == []

    async def test_unavailable_is_not_the_same_as_finding_nothing(self):
        """The distinction a report would otherwise get wrong."""
        unconfigured = await AIService().analyze(make_request())
        found_nothing = await service_with(
            MockAIProvider(default_findings=[])
        ).analyze(make_request())

        assert not unconfigured.was_attempted
        assert found_nothing.was_attempted
        assert found_nothing.succeeded

    async def test_the_description_says_nothing_was_analyzed(self):
        outcome = await AIService().analyze(make_request())

        assert "no AI provider is configured" in outcome.describe()

    async def test_an_unavailable_provider_is_skipped(self):
        outcome = await service_with(MockAIProvider(available=False)).analyze(
            make_request()
        )

        assert outcome.unavailable

    async def test_has_provider_reports_readiness_not_registration(self):
        registry = AIProviderRegistry()
        registry.register(MockAIProvider(available=False))

        assert not AIService(registry=registry).has_provider


class TestBudgetBindsBeforeTheCall:
    async def test_an_affordable_call_proceeds(self):
        provider = MockAIProvider(default_findings=[make_finding()])
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=100_000))

        outcome = await service_with(provider, budget).analyze(make_request())

        assert outcome.succeeded
        assert provider.calls

    async def test_an_unaffordable_call_is_never_sent(self):
        """The point of a pre-flight check: no request leaves."""
        provider = MockAIProvider(default_findings=[make_finding()])
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=1))

        outcome = await service_with(provider, budget).analyze(make_request())

        assert outcome.refused_by_budget
        assert provider.calls == []

    async def test_a_refusal_explains_which_ceiling_was_hit(self):
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=1))

        outcome = await service_with(MockAIProvider(), budget).analyze(
            make_request()
        )

        assert outcome.error
        assert "the run's budget refused" in outcome.describe()

    async def test_actual_usage_is_recorded_not_the_estimate(self):
        """An estimate that ran high would refuse calls the run could afford."""
        provider = MockAIProvider(
            default_findings=[make_finding()],
            usage=TokenUsage(prompt_tokens=700, completion_tokens=300),
        )
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=100_000))

        await service_with(provider, budget).analyze(make_request())

        report = budget.report()
        spent = {status.resource: status.used for status in report.statuses}
        assert spent[Resource.AI_TOKENS] == 1000

    async def test_cost_is_recorded_when_the_provider_charges(self):
        provider = MockAIProvider(
            default_findings=[make_finding()], cost_per_call=0.02
        )
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=100_000, max_cost=5.0))

        await service_with(provider, budget).analyze(make_request())

        assert budget.report().cost == pytest.approx(0.02)

    async def test_a_run_without_a_budget_still_works(self):
        """Unmetered is the CLI-level path; it must need no special case."""
        outcome = await service_with(
            MockAIProvider(default_findings=[make_finding()])
        ).analyze(make_request())

        assert outcome.succeeded


class TestFailureComesBackAsAValue:
    async def test_a_provider_error_is_returned_not_raised(self):
        provider = MockAIProvider(failure=AIResponseError("malformed JSON"))

        outcome = await service_with(provider).analyze(make_request())

        assert not outcome.succeeded
        assert "malformed JSON" in outcome.error

    async def test_an_unexpected_exception_is_contained(self):
        """One broken provider must not end a run mid-pipeline."""
        provider = MockAIProvider(failure=RuntimeError("socket closed"))

        outcome = await service_with(provider).analyze(make_request())

        assert not outcome.succeeded
        assert "RuntimeError" in outcome.error

    async def test_a_key_revoked_mid_run_reads_as_unavailable(self):
        provider = MockAIProvider(
            failure=AIProviderUnavailableError("key rejected")
        )

        outcome = await service_with(provider).analyze(make_request())

        assert outcome.unavailable
        assert not outcome.was_attempted

    async def test_a_failed_call_reports_no_findings(self):
        provider = MockAIProvider(failure=AIProviderError("upstream 500"))

        outcome = await service_with(provider).analyze(make_request())

        assert outcome.findings == []


class TestProviderSelection:
    async def test_the_preferred_provider_is_used(self):
        first = MockAIProvider(name="first", default_findings=[make_finding()])
        second = MockAIProvider(name="second", default_findings=[make_finding()])
        registry = AIProviderRegistry()
        registry.register(first)
        registry.register(second)

        await AIService(registry=registry, preferred="second").analyze(
            make_request()
        )

        assert second.calls
        assert first.calls == []

    async def test_an_unusable_preference_falls_back(self):
        """Configuration naming a key nobody set should degrade, not end the run."""
        configured = MockAIProvider(name="configured", available=False)
        usable = MockAIProvider(name="usable", default_findings=[make_finding()])
        registry = AIProviderRegistry()
        registry.register(configured)
        registry.register(usable)

        outcome = await AIService(
            registry=registry, preferred="configured"
        ).analyze(make_request())

        assert outcome.succeeded
        assert usable.calls

    async def test_an_unknown_preference_falls_back(self):
        usable = MockAIProvider(name="usable", default_findings=[make_finding()])
        registry = AIProviderRegistry()
        registry.register(usable)

        outcome = await AIService(registry=registry, preferred="nonsense").analyze(
            make_request()
        )

        assert outcome.succeeded


class TestValidationHoldsThroughTheService:
    """The boundary rules are not bypassed by going through the service."""

    async def test_a_finding_citing_unsupplied_evidence_does_not_get_through(self):
        provider = MockAIProvider(
            default_findings=[make_finding(evidence_ids=("ev-invented",))]
        )

        outcome = await service_with(provider).analyze(make_request())

        assert outcome.succeeded  # the call worked
        assert outcome.findings == []  # the claim did not survive
        assert outcome.result is not None
        assert outcome.result.rejected

    async def test_a_valid_finding_survives(self):
        provider = MockAIProvider(default_findings=[make_finding()])

        outcome = await service_with(provider).analyze(make_request())

        assert len(outcome.findings) == 1

    async def test_evidence_never_reaches_the_instructions(self):
        """§39, asserted on what the provider actually received."""
        provider = MockAIProvider(default_findings=[])
        request = AIRequest(
            instructions="Analyze the evidence.",
            evidence=(make_evidence(),),
        )

        await service_with(provider).analyze(request)

        sent = provider.last_request
        assert sent is not None
        assert "a public claim" not in sent.instructions


class TestTaskRouting:
    async def test_responses_are_keyed_by_task(self):
        provider = MockAIProvider(
            responses={"timeline": [make_finding()]}, default_findings=[]
        )

        timeline = await service_with(provider).analyze(make_request("timeline"))
        other = await service_with(provider).analyze(make_request("identity"))

        assert len(timeline.findings) == 1
        assert other.findings == []
