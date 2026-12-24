"""What an agent run leaves behind for someone to audit.

A model chose the steps, so the record has to answer what a fixed pipeline
answers by being fixed: what was done, why the model said it was doing it, what
the platform allowed, and what it cost.

`why` is the model's own account of itself. It is worth reading and it is not
evidence of anything, so it is kept apart from `outcome`, which is the
platform's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from osint_profiler.core.agent.loop import AgentRunResult, AgentStep
from osint_profiler.core.analysts.critic import CriticReport
from osint_profiler.core.budget.model import BudgetReport
from osint_profiler.core.expansion.model import Lead
from osint_profiler.core.models import Inference
from osint_profiler.core.providers.ai.base import MAX_REASONING_LENGTH
from osint_profiler.core.providers.ai.conversation import ToolCall, ToolOutput
from osint_profiler.core.providers.ai.fencing import flatten

#: Longest rendering of a call's arguments kept in the trace.
MAX_ARGUMENTS_LENGTH = 500

#: Outcomes that are not a `ToolErrorKind`.
OK = "ok"
NOT_RUN = "not_run"


@dataclass(frozen=True, slots=True)
class AgentAction:
    """One tool call: what was asked, why, and what the platform did."""

    tool: str
    #: The model's stated reason.
    why: str
    #: The arguments as JSON, without the reason, and bounded.
    arguments: str
    #: "ok", "not_run" when the run ended first, or a `ToolErrorKind` value.
    outcome: str


@dataclass(frozen=True, slots=True)
class AgentRound:
    """One plan-act-observe round."""

    #: Counted from 1, matching `AgentStep.index`.
    index: int
    #: What the model wrote beside its calls. Never its hidden reasoning (§38),
    #: nor text written instead of a call, which nothing has checked.
    reasoning: str
    actions: tuple[AgentAction, ...]
    #: Evidence that was new to the investigation.
    evidence_added: int
    fetches: int
    tokens: int
    #: Everything the round spent, model and fetches together, in USD.
    cost: float


@dataclass(frozen=True, slots=True)
class AgentInvestigationResult(AgentRunResult):
    """An `AgentRunResult` for a whole investigation.

    `steps` stays the raw record of the conversation; `rounds` is the same run
    in the terms an auditor needs.
    """

    rounds: tuple[AgentRound, ...] = ()
    #: What the model said through `conclude`. Prose, not a finding: it cites
    #: nothing. Empty when it never concluded.
    summary: str = ""
    #: What this run concluded. Also added to the investigation.
    inferences: tuple[Inference, ...] = ()
    #: Findings refused, with the reason for each.
    rejected: tuple[str, ...] = ()
    #: Targets the model wanted and was not given. Awaiting the operator.
    leads: tuple[Lead, ...] = ()
    #: None when the run ended before there was anything to review.
    critic: CriticReport | None = None
    budget: BudgetReport | None = None
    notes: tuple[str, ...] = ()


def actions_of(step: AgentStep) -> tuple[AgentAction, ...]:
    """Pair each call in a step with what became of it."""
    outputs = {output.call_id: output for output in step.tool_outputs}
    return tuple(_action(call, outputs.get(call.id)) for call in step.tool_calls)


def reasoning_of(step: AgentStep) -> str:
    if not step.tool_calls:
        return "(called no tool; what the model wrote instead is not kept)"
    return flatten(step.text, MAX_REASONING_LENGTH)


def _action(call: ToolCall, output: ToolOutput | None) -> AgentAction:
    arguments = {key: value for key, value in call.input.items() if key != "reason"}
    outcome = NOT_RUN
    if output is not None:
        outcome = output.error_kind.value if output.error_kind else OK
    return AgentAction(
        tool=flatten(call.name, 64),
        why=flatten(str(call.input.get("reason") or ""), MAX_REASONING_LENGTH)
        or "(none given)",
        arguments=flatten(
            json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str),
            MAX_ARGUMENTS_LENGTH,
        ),
        outcome=outcome,
    )
