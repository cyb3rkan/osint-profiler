"""How a model ends an investigation: with findings the platform can check.

Findings arrive as a tool call rather than as prose for the reason §38 gives:
prose has to be parsed, and a parser over model output is where a guess becomes
a typed object nobody checked.

**Only what was shown can be cited.** Evidence a collector stored but the model
was never given is refused as a citation even though the id is real. A model
that names it did not reason over it (§16).
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any
from uuid import uuid4

from osint_profiler.core.agent.tools import Tool, ToolResult
from osint_profiler.core.models import Confidence, Inference
from osint_profiler.core.providers.ai.base import (
    MAX_FINDING_LENGTH,
    AIFinding,
    AIResponseError,
    FindingType,
    parse_findings,
    validate_findings,
)
from osint_profiler.core.providers.ai.fencing import flatten


class ConcludeTool(Tool):
    """Accepts the model's findings and ends the run."""

    name = "conclude"
    description = (
        "Finish the investigation and report your findings. Every finding must "
        "cite the ids of evidence you were shown. An empty list is a valid "
        "answer when the evidence supports nothing."
    )
    input_schema: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "One or two sentences on what was done and what remains open.",
            },
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "finding": {"type": "string"},
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Evidence this rests on. At least one.",
                        },
                        "confidence": {"type": "number", "description": "0.0 to 1.0."},
                        "type": {"type": "string", "enum": [t.value for t in FindingType]},
                        "reasoning_summary": {
                            "type": "string",
                            "description": "One or two sentences of justification.",
                        },
                        "contradictions": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Ids of evidence this conflicts with.",
                        },
                    },
                    "required": [
                        "finding",
                        "evidence_ids",
                        "confidence",
                        "type",
                        "reasoning_summary",
                        "contradictions",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["summary", "findings"],
        "additionalProperties": False,
    }
    ends_run = True

    def __init__(self, *, supplied: Collection[str], provider: str, model: str) -> None:
        #: Evidence ids the model has been given. Read live, as it grows.
        self._supplied = supplied
        self._provider = provider
        self._model = model
        self.summary = ""
        self.inferences: list[Inference] = []
        #: Why each refused finding was refused, across every attempt.
        self.rejected: list[str] = []

    async def execute(self, tool_input: Mapping[str, Any]) -> ToolResult:
        try:
            findings = parse_findings(json.dumps({"findings": tool_input.get("findings")}))
        except AIResponseError as exc:
            return ToolResult(f"refused: {exc}", is_error=True)

        usable, rejected = validate_findings(
            findings, allowed_evidence_ids=frozenset(self._supplied)
        )
        self.rejected += rejected
        if rejected and not usable:
            # Ending here would report a conclusion with nothing in it. The
            # model is told why, and may correct itself in the rounds it has.
            return ToolResult({"refused": rejected}, is_error=True)

        self.inferences = [self._inference(finding) for finding in usable]
        summary = tool_input.get("summary")
        self.summary = flatten(summary, MAX_FINDING_LENGTH) if isinstance(summary, str) else ""
        return ToolResult({"accepted": len(usable), "refused": rejected})

    def _inference(self, finding: AIFinding) -> Inference:
        """Store a finding as what it is: a conclusion, naming who drew it."""
        by = f"{self._provider} ({self._model})" if self._model else self._provider
        return Inference(
            id=str(uuid4()),
            claim=finding.finding,
            confidence=Confidence(
                score=finding.confidence,
                explanation=f"reported by {by} as {finding.finding_type.value}, in agent mode",
            ),
            evidence_ids=list(finding.evidence_ids),
            produced_by=f"agent:{self._provider}",
            reasoning_summary=finding.reasoning_summary,
            contradictions=list(finding.contradicts),
        )
