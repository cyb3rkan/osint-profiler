"""AI as the rest of the platform sees it.

Callers ask this service and never hold a provider directly, which is what
makes three guarantees enforceable in one place rather than hoped for in every
agent that wants a model.

**The budget binds before the call, not after.** §29 and §30 require a hard
cost ceiling, and a ceiling checked afterwards is a receipt. Tokens are
estimated, the budget is asked whether it can afford them, and a refusal means
no request is sent. Actual usage is recorded from the provider's own count, so
an estimate that was wrong corrects itself against the ledger.

**A missing provider degrades the run, it does not end it.** The core has to
work with no API key at all — that is the BYOK model. An unconfigured provider
produces a result saying so, and an investigation that ran without AI can say
"no model was configured" rather than looking like one where the model found
nothing.

**A provider failing is not an exception the caller must catch.** Analysts
call this in the middle of a pipeline. Making them wrap every call in a try
block is how a real error eventually gets swallowed alongside the ordinary
ones, so ordinary failure comes back as a value.

There is no caching here, deliberately. Two identical requests to a search
engine deserve one answer; two identical requests to a model usually mean
something upstream is looping, and quietly serving the second from cache would
hide that. Cost control is the budget's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import Resource
from osint_profiler.core.providers.ai.base import (
    MAX_GENERATION_RETRIES,
    AIFinding,
    AIGenerationError,
    AIProvider,
    AIProviderError,
    AIProviderUnavailableError,
    AIRequest,
    AIResult,
)


class AIProviderRegistry:
    """Maps provider names to implementations."""

    def __init__(self) -> None:
        self._providers: dict[str, AIProvider] = {}

    def register(self, provider: AIProvider) -> None:
        """Add a provider under its own name."""
        self._providers[provider.name.strip().lower()] = provider

    def get(self, name: str) -> AIProvider | None:
        """Return a provider by name, or None if it is not registered."""
        return self._providers.get(name.strip().lower())

    def available(self) -> list[AIProvider]:
        """Return every registered provider that can currently run."""
        return [p for p in self._providers.values() if p.is_available()]

    def names(self) -> list[str]:
        """Return the names of all registered providers."""
        return sorted(self._providers)

    def __len__(self) -> int:
        return len(self._providers)

    def __contains__(self, name: str) -> bool:
        return name.strip().lower() in self._providers


@dataclass(frozen=True, slots=True)
class AIOutcome:
    """What one analysis attempt produced, including how it went.

    `result` and `error` are both carried so a caller can tell a model that
    found nothing from one that never ran — the same distinction the OCR seam
    draws, and for the same reason: only one of them is a gap worth closing.
    """

    result: AIResult | None = None
    error: str = ""
    #: True when the budget refused the call before it was made.
    refused_by_budget: bool = False
    #: True when no provider was configured at all.
    unavailable: bool = False

    @property
    def succeeded(self) -> bool:
        return self.result is not None and not self.error

    @property
    def findings(self) -> list[AIFinding]:
        # `is not None`, not truthiness: AIResult defines __len__, so a result
        # with no findings is falsy. The answer is the same either way here,
        # but the habit is not — the same expression elsewhere silently drops
        # the tokens and rejection reasons of a call that returned nothing.
        return list(self.result.findings) if self.result is not None else []

    @property
    def was_attempted(self) -> bool:
        """Whether a model was actually asked.

        False for both an absent provider and a budget refusal. A report
        saying "the model found nothing" when nothing was asked is wrong, not
        merely thin.
        """
        return not (self.unavailable or self.refused_by_budget)

    def describe(self) -> str:
        """One line an operator can read."""
        if self.unavailable:
            return "no AI provider is configured; nothing was analyzed"
        if self.refused_by_budget:
            return "the run's budget refused this analysis before it was sent"
        if self.error:
            return f"analysis failed: {self.error}"
        if self.result is None:
            return "no analysis was produced"
        return (
            f"{len(self.result)} finding(s) from {self.result.provider} "
            f"({self.result.usage.total} tokens)"
        )


@dataclass
class AIService:
    """The platform's single entry point to a model."""

    registry: AIProviderRegistry = field(default_factory=AIProviderRegistry)
    budget: BudgetEngine | None = None
    #: Which provider to use. Empty means the first available one.
    preferred: str = ""

    async def analyze(self, request: AIRequest) -> AIOutcome:
        """Run `request`, never raising for anything a run can survive."""
        provider = self._select()
        if provider is None:
            return AIOutcome(unavailable=True)

        failure = ""
        while True:
            refused = self._afford(provider, request)
            if refused is not None:
                # A retry that was refused leaves a call that failed.
                if failure:
                    return AIOutcome(error=f"{failure}; not retried: {refused.error}")
                return refused
            try:
                result = await provider.analyze(request)
                break
            except AIGenerationError as exc:
                failure = str(exc)
                self._charge_failure(provider, request)
                if request.failed_attempts >= MAX_GENERATION_RETRIES:
                    return AIOutcome(error=failure)
                request = replace(request, failed_attempts=request.failed_attempts + 1)
            except AIProviderUnavailableError as exc:
                # Available at selection time, gone by call time — a key revoked
                # mid-run, say. Reported as unavailable rather than as a failure.
                return AIOutcome(unavailable=True, error=str(exc))
            except AIProviderError as exc:
                return AIOutcome(error=str(exc))
            except Exception as exc:
                return AIOutcome(error=f"{type(exc).__name__}: {exc}")

        self._record(result)
        return AIOutcome(result=result)

    def _select(self) -> AIProvider | None:
        """Pick the provider to use, honouring the preference if it can run."""
        if self.preferred:
            chosen = self.registry.get(self.preferred)
            if chosen is not None and chosen.is_available():
                return chosen
            # A named provider that cannot run falls through rather than
            # ending the run: configuration naming a key nobody set should
            # degrade to what is actually available.
        available = self.registry.available()
        return available[0] if available else None

    def _afford(self, provider: AIProvider, request: AIRequest) -> AIOutcome | None:
        """Ask the budget before spending. None means the call may proceed."""
        if self.budget is None:
            return None

        tokens = provider.estimated_tokens(request)
        decision = self.budget.can_afford(
            Resource.AI_TOKENS,
            tokens,
            estimated_cost=provider.estimated_cost(request),
        )
        if decision.allowed:
            return None

        self.budget.refuse()
        return AIOutcome(refused_by_budget=True, error=decision.reason)

    def _charge_failure(self, provider: AIProvider, request: AIRequest) -> None:
        """Charge a failed generation at its full estimate: nobody states its usage."""
        if self.budget is not None:
            self.budget.record(
                Resource.AI_TOKENS,
                provider.estimated_tokens(request),
                cost=provider.estimated_cost(request),
            )

    def _record(self, result: AIResult) -> None:
        """Record what the call actually cost.

        The provider's own count, not the estimate: an estimate that ran high
        would leave a run refusing calls it could afford, and one that ran low
        would let it overspend the ceiling it was given.
        """
        if self.budget is None:
            return
        self.budget.record(
            Resource.AI_TOKENS, result.usage.total, cost=result.cost or None
        )

    @property
    def has_provider(self) -> bool:
        """Whether any provider could run right now."""
        return bool(self.registry.available())

    def provider_names(self) -> list[str]:
        """Names of the providers that can currently run."""
        return [p.name for p in self.registry.available()]
