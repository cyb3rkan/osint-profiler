"""A stand-in for a model, so agent mode can be tried without one.

It follows one fixed routine: read every subject it was given, propose any
`@handle` those accounts mention, then conclude that the accounts were read. It
costs nothing and sends nothing to a vendor, and it reasons about nothing. The
platform's own limits apply to it exactly as they do to a model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from osint_profiler.core.providers.ai.conversation import (
    AssistantTurn,
    ConverseRequest,
    ConverseResponse,
    StopReason,
    ToolCall,
    ToolResultsTurn,
    UserTurn,
)
from osint_profiler.core.providers.ai.mock import MockAIProvider

#: How the opening turn lists subjects. Evidence lines start with `[id=`.
_SUBJECT = re.compile(
    r"^- (?:username|known_alias|website|public_social_profile): (\S+)$", re.MULTILINE
)
_GITHUB_URL = re.compile(r"^(?:https?://)?(?:www\.)?github\.com/([^/?#]+)", re.IGNORECASE)
_LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
#: Not preceded by anything that would make it part of an email address.
_MENTION = re.compile(r"(?<![\w.@+-])@([A-Za-z0-9][A-Za-z0-9-]{0,38})")

#: The github tool's own call limit.
_MAX_ACCOUNTS = 5


@dataclass
class RehearsalProvider(MockAIProvider):
    """Reads the subjects, proposes who they mention, and concludes."""

    model: str = "rehearsal"

    async def converse(self, request: ConverseRequest) -> ConverseResponse:
        opening = request.turns[0]
        subjects = _logins(opening.text) if isinstance(opening, UserTurn) else []
        if subjects and not any(isinstance(turn, AssistantTurn) for turn in request.turns):
            return self._turn(
                "Reading the accounts I was given.",
                *(
                    ("github", {"username": login, "reason": "a subject I was given"})
                    for login in subjects
                ),
            )

        proposals: list[tuple[str, dict[str, Any]]] = []
        findings: list[dict[str, Any]] = []
        for item in _readings(request):
            evidence = item["evidence"]
            if not evidence:
                continue
            findings.append(
                {
                    "finding": f"A public account was read: {evidence[0]['value']}",
                    "evidence_ids": [evidence[0]["id"]],
                    "confidence": 0.5,
                    "type": "observation",
                    "reasoning_summary": "canned; no model was asked",
                    "contradictions": [],
                }
            )
            proposals += [
                (
                    "propose_lead",
                    {
                        "kind": "username",
                        "target": handle,
                        "reason": "mentioned by an account that was read",
                        "evidence_ids": [entry["id"]],
                    },
                )
                for entry in evidence
                for handle in _MENTION.findall(entry["value"])
                if handle.lower() not in subjects
            ]
        return self._turn(
            "Recording who they mention, then concluding.",
            *proposals,
            ("conclude", {"summary": "Rehearsal only.", "findings": findings}),
        )

    def _turn(self, text: str, *calls: tuple[str, dict[str, Any]]) -> ConverseResponse:
        return ConverseResponse(
            text=text,
            tool_calls=tuple(
                ToolCall(id=f"call_{n}", name=name, input=arguments)
                for n, (name, arguments) in enumerate(calls, start=1)
            ),
            stop_reason=StopReason.TOOL_USE,
            usage=self.usage,
            model=self.model,
        )


def _logins(opening: str) -> list[str]:
    """GitHub usernames among the listed subjects, each once."""
    logins: dict[str, None] = {}
    for value in _SUBJECT.findall(opening):
        url = _GITHUB_URL.match(value)
        login = url.group(1) if url else value
        if _LOGIN.fullmatch(login):
            logins[login.lower()] = None
    return list(logins)[:_MAX_ACCOUNTS]


def _readings(request: ConverseRequest) -> list[dict[str, Any]]:
    """What the github tool returned, for the calls it answered."""
    return [
        json.loads(output.content)
        for turn in request.turns
        if isinstance(turn, ToolResultsTurn)
        for output in turn.outputs
        if output.tool == "github" and not output.is_error
    ]
