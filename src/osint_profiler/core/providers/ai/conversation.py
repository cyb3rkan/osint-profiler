"""The vocabulary of a multi-turn, tool-using exchange with a model.

`AIRequest` describes one question over one set of evidence. A conversation
needs more: turns that accumulate, tools a model may ask for, and results that
go back to it. These types carry that without naming any vendor, and
`AIProvider.converse` is the one method that speaks them.

**There is no turn type that holds instructions.** §39 kept instructions and
evidence in separate fields of one request; here `ConverseRequest.system` is
the only place instructions live, and everything a tool returned can only be
expressed as a `ToolResultsTurn`. Tool output is untrusted exactly as evidence
is — a tool that fetches a page returns whatever the page's author wrote — so
`ToolOutput.render` fences and flattens it the way
`AIRequest.render_evidence` does.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from osint_profiler.core.providers.ai.base import AIProviderError, TokenUsage
from osint_profiler.core.providers.ai.fencing import fence_safe

#: Longest tool result passed to a model. Larger than a single evidence value,
#: because one result may carry several, and bounded for the same reason.
MAX_TOOL_RESULT_LENGTH = 8_000

#: The delimiter tool results are wrapped in. Distinct from the evidence
#: markers: a tool result has no evidence id, and must not look citable.
TOOL_RESULT_OPEN = "<<<TOOL_RESULT>>>"
TOOL_RESULT_CLOSE = "<<<END_TOOL_RESULT>>>"

#: Tool names vendors accept. Checked here so a bad one fails at construction
#: rather than as a 400 partway through a run.
_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """What a model is told about a tool.

    Written by this platform, never by a source: a description is read by the
    model as guidance, so fetched text must not reach one.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not _TOOL_NAME.fullmatch(self.name):
            raise AIProviderError(
                f"{self.name!r} is not a usable tool name; use 1-64 letters, "
                "digits, underscores or hyphens"
            )


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A model asking for a tool to be run. `input` is model output: unchecked."""

    id: str
    name: str
    input: Mapping[str, Any]


class ToolErrorKind(StrEnum):
    """Why a call produced no answer.

    Kept apart because only FAILED says anything about the source. The others
    are this platform declining, and a report must not read them as absence.
    """

    FAILED = "failed"
    OUT_OF_SCOPE = "out_of_scope"
    BUDGET = "budget"
    CALL_LIMIT = "call_limit"
    #: About someone or something the operator neither supplied nor approved.
    UNAPPROVED_SUBJECT = "unapproved_subject"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """What running one `ToolCall` produced."""

    call_id: str
    tool: str
    content: str
    is_error: bool = False
    #: Set exactly when `is_error` is.
    error_kind: ToolErrorKind | None = None
    #: Full failure text for the operator. Never rendered: an exception message
    #: can hold a URL or a credential, and rendering sends it to a vendor.
    error_detail: str = ""

    def render(self) -> str:
        """Render as one delimited, labelled block of data.

        Fenced, flattened and stripped of markers by the same helper evidence
        uses, so a result cannot close its own fence.
        """
        # One past the limit, so a result that was cut can be told from one
        # that happened to fit exactly.
        content = fence_safe(self.content, MAX_TOOL_RESULT_LENGTH + 1)
        labels = [f"[tool={fence_safe(self.tool, 64)}]"]
        if self.is_error:
            labels.append("[error=true]")
        if len(content) > MAX_TOOL_RESULT_LENGTH:
            # Said rather than done silently: a model that does not know its
            # data was cut will read the missing part as absent.
            labels.append("[truncated=true]")
            content = content[:MAX_TOOL_RESULT_LENGTH]
        return f"{TOOL_RESULT_OPEN}\n{' '.join(labels)} {content}\n{TOOL_RESULT_CLOSE}"


@dataclass(frozen=True, slots=True)
class UserTurn:
    """Text from the caller, sent as given. Untrusted data must be fenced first."""

    text: str


@dataclass(frozen=True, slots=True)
class AssistantTurn:
    """What the model said, kept so it can be replayed to it."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    #: The provider's own content blocks, opaque to everything but the provider
    #: that made them. Vendors require some, such as signed reasoning, to come
    #: back unmodified. Hidden from `repr` because §38 keeps chain of thought
    #: out of anything stored or shown.
    raw: tuple[Any, ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ToolResultsTurn:
    """Results for every call in the preceding assistant turn, together."""

    outputs: tuple[ToolOutput, ...]
    #: What the platform adds after the results, such as the state of the case.
    #: It answers no call. A `ToolOutput` so that it is fenced like the rest: it
    #: describes collected data, and quotes it.
    observation: ToolOutput | None = None


Turn = UserTurn | AssistantTurn | ToolResultsTurn


class StopReason(StrEnum):
    """Why a model stopped generating, in vendor-neutral terms."""

    END_TURN = "end_turn"
    TOOL_USE = "tool_use"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    #: Anything unrecognized. Never treated as an answer.
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class ConverseRequest:
    """One model call within a conversation."""

    #: Instructions. Written by this platform, never by a source or a tool.
    system: str
    turns: tuple[Turn, ...]
    tools: tuple[ToolSpec, ...] = ()
    max_output_tokens: int = 4_000
    #: As on `AIRequest`.
    failed_attempts: int = 0

    def __post_init__(self) -> None:
        if not self.system.strip():
            raise AIProviderError("A conversation needs a system prompt")
        if not self.turns:
            raise AIProviderError("A conversation needs at least one turn")
        if self.max_output_tokens < 1:
            raise AIProviderError("max_output_tokens must be at least 1")

    def estimated_tokens(self) -> int:
        """Rough token count, for a budget check before the call.

        Four characters per token, as `AIProvider.estimated_tokens` does and
        for the same reason. Actual usage is what gets recorded.
        """
        characters = len(self.system) + sum(
            len(tool.description) + len(str(tool.input_schema)) for tool in self.tools
        )
        for turn in self.turns:
            if isinstance(turn, ToolResultsTurn):
                characters += sum(len(output.render()) for output in turn.outputs)
                if turn.observation is not None:
                    characters += len(turn.observation.render())
            else:
                characters += len(turn.text)
            if isinstance(turn, AssistantTurn):
                characters += sum(len(str(call.input)) for call in turn.tool_calls)
        return characters // 4 + self.max_output_tokens


@dataclass(frozen=True, slots=True)
class ConverseResponse:
    """One model turn, and what it cost."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: StopReason = StopReason.END_TURN
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost: float = 0.0
    model: str = ""
    #: The vendor's own word for the stop reason, for diagnosis.
    stop_detail: str = ""
    #: See `AssistantTurn.raw`.
    raw: tuple[Any, ...] = field(default=(), repr=False, compare=False)

    def as_turn(self) -> AssistantTurn:
        """This response as the turn to append before replying to it."""
        return AssistantTurn(text=self.text, tool_calls=self.tool_calls, raw=self.raw)
