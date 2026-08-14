"""AI provider abstraction: the boundary a model is reached through.

Nothing here is a source. §16 holds: a model reasons over evidence and cites
it, and a finding that cites nothing does not enter the platform.
"""

from __future__ import annotations

from osint_profiler.core.providers.ai.base import (
    AIFinding,
    AIProvider,
    AIProviderError,
    AIProviderUnavailableError,
    AIRequest,
    AIResponseError,
    AIResult,
    FindingType,
    TokenUsage,
    parse_findings,
    validate_findings,
)
from osint_profiler.core.providers.ai.factory import (
    build_ai_service,
    build_registry,
)
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.providers.ai.service import (
    AIOutcome,
    AIProviderRegistry,
    AIService,
)

__all__ = [
    "AIFinding",
    "AIOutcome",
    "AIProvider",
    "AIProviderError",
    "AIProviderRegistry",
    "AIProviderUnavailableError",
    "AIRequest",
    "AIResponseError",
    "AIResult",
    "AIService",
    "FindingType",
    "MockAIProvider",
    "TokenUsage",
    "build_ai_service",
    "build_registry",
    "parse_findings",
    "validate_findings",
]
