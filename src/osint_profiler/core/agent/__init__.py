"""Multi-turn tool use: a model that can ask, be answered, and continue.

The model asks; the budget, the engagement and per-tool limits decide.

Tool output is data (§39) and a model is not a source (§16). Nothing here
creates evidence, and nothing a tool returns reaches the system prompt.
"""

from __future__ import annotations

from osint_profiler.core.agent.collector_tool import CollectorTool, GitHubTool
from osint_profiler.core.agent.loop import (
    AgentLoop,
    AgentRunResult,
    AgentStep,
    AgentStop,
)
from osint_profiler.core.agent.orchestrator import AgentInvestigationOrchestrator
from osint_profiler.core.agent.tools import EchoTool, Tool, ToolResult
from osint_profiler.core.agent.trace import (
    AgentAction,
    AgentInvestigationResult,
    AgentRound,
)

__all__ = [
    "AgentAction",
    "AgentInvestigationOrchestrator",
    "AgentInvestigationResult",
    "AgentLoop",
    "AgentRound",
    "AgentRunResult",
    "AgentStep",
    "AgentStop",
    "CollectorTool",
    "EchoTool",
    "GitHubTool",
    "Tool",
    "ToolResult",
]
