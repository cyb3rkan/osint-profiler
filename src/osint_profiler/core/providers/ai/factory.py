"""Assembling the AI service from configuration.

One place decides which providers exist and which one a run uses, so nothing
in the core depends on a vendor being present.

Three ship, covering both privacy modes (§7): Anthropic and Groq for CLOUD
ASSISTED, Ollama for STRICT LOCAL. All are registered unconditionally and all
report themselves unavailable until configured — a key for the cloud ones, an
explicit opt-in for the local one — which is the ordinary state of a BYOK
platform and the state the rest of the core is built to run in.

Having several rather than one is what makes the abstraction load-bearing: a
cloud API and a local runtime disagree about schema enforcement, token
accounting, and cost, and the interface holds across both.
"""

from __future__ import annotations

from osint_profiler.config import get_settings
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.providers.ai.anthropic import AnthropicProvider
from osint_profiler.core.providers.ai.base import AIProvider
from osint_profiler.core.providers.ai.groq import GroqProvider
from osint_profiler.core.providers.ai.ollama import OllamaProvider
from osint_profiler.core.providers.ai.service import AIProviderRegistry, AIService


def build_registry(*, extra: list[AIProvider] | None = None) -> AIProviderRegistry:
    """Register the providers this build can use.

    Every known provider is registered; whether one can actually run is its
    own question, answered by `is_available()`. Registering an unusable
    provider costs nothing and keeps "configured" and "ready" as separate
    facts — which is what lets `status` tell an operator that a key is
    missing rather than that a provider does not exist.

    `extra` is how a test or an embedding application supplies its own — a
    mock, or a local model someone wired up — without this module having to
    know about it.
    """
    registry = AIProviderRegistry()

    registry.register(_anthropic())
    registry.register(OllamaProvider())
    # Last, so a run that names no provider keeps choosing what it chose before.
    registry.register(_groq())

    for provider in extra or []:
        registry.register(provider)

    return registry


def _anthropic() -> AnthropicProvider:
    """Build the Anthropic provider with configured prices.

    Prices come from settings rather than the provider's own defaults: §30 is
    explicit that a figure hard-coded into the tool ages into a wrong answer
    that still reads as authoritative. A price of zero means unpriced, and the
    budget engine reports that rather than claiming a run cost nothing.
    """
    settings = get_settings()
    prices = settings.prices()

    provider = AnthropicProvider()

    # Configured as one per-1k figure covering both directions, which is what
    # the budget engine meters against. Split across input and output only
    # when the operator supplied one, so an unpriced run stays unpriced.
    if prices.per_1k_ai_tokens:
        per_mtok = prices.per_1k_ai_tokens * 1_000
        provider.input_price_per_mtok = per_mtok
        provider.output_price_per_mtok = per_mtok

    return provider


def _groq() -> GroqProvider:
    """Build the Groq provider, with the operator's price if they gave one."""
    provider = GroqProvider()
    per_1k = get_settings().prices().per_1k_ai_tokens
    if per_1k:
        provider.input_price_per_mtok = provider.output_price_per_mtok = per_1k * 1_000
    return provider


def build_ai_service(
    *,
    budget: BudgetEngine | None = None,
    extra: list[AIProvider] | None = None,
) -> AIService:
    """Build the AI service a run should use.

    The configured provider name is passed as a preference rather than a
    requirement: naming a provider whose key is unset should degrade to
    whatever can actually run, not end the investigation.
    """
    settings = get_settings()

    return AIService(
        registry=build_registry(extra=extra),
        budget=budget,
        preferred=settings.ai_provider.strip().lower(),
    )


def selected_provider() -> AIProvider | None:
    """The provider a run would use now, or None if none could run.

    Not always the configured one: a named provider with no key falls through
    to one that has it, and a disclosure has to name the one that is used.
    """
    return build_ai_service()._select()


def available_provider_names(*, extra: list[AIProvider] | None = None) -> list[str]:
    """Names of the AI providers that could run right now.

    Reports readiness rather than configuration: a provider named in settings
    but missing its key would otherwise look enabled while doing nothing.
    """
    return [provider.name for provider in build_registry(extra=extra).available()]
