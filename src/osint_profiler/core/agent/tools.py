"""What a tool is, and one trivial example."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from osint_profiler.core.providers.ai.conversation import ToolErrorKind, ToolSpec


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a tool returned: JSON-serialisable data, or a stated failure.

    `is_error` is for failures the tool wants the model to read and react to,
    so `data` must be safe to send to the model's vendor either way.
    """

    data: Any
    is_error: bool = False
    #: Why it failed. Naming a kind makes the result an error, and an error
    #: that names none is FAILED.
    error_kind: ToolErrorKind | None = None
    #: For the operator only; never sent to the model.
    error_detail: str = ""

    def __post_init__(self) -> None:
        if self.error_kind is not None:
            object.__setattr__(self, "is_error", True)
        elif self.is_error:
            object.__setattr__(self, "error_kind", ToolErrorKind.FAILED)

    def to_text(self) -> str:
        """Serialise deterministically. Raises TypeError if `data` is not JSON."""
        if isinstance(self.data, str):
            return self.data
        return json.dumps(self.data, ensure_ascii=False, sort_keys=True)


class Tool(ABC):
    """Something a model may ask the platform to run.

    `input_schema` tells the model what to send; it does not guarantee what
    arrives. Implementations validate `tool_input` themselves and return an
    error result when it is wrong.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]

    #: Limits the loop enforces, so a tool cannot forget to. None is no limit.
    #: `max_calls` counts every call in one run, refused ones included: a model
    #: repeating a refused request is the loop this exists to stop.
    max_calls: int | None = None
    timeout_seconds: float | None = None

    #: Whether a successful call finishes the run. Such a tool needs no further
    #: step to read its answer, so it may also run on the last one.
    ends_run: bool = False

    @abstractmethod
    async def execute(self, tool_input: Mapping[str, Any]) -> ToolResult:
        """Run the tool. A raised exception is reported as an error result."""

    def spec(self) -> ToolSpec:
        """What the model is told about this tool."""
        return ToolSpec(self.name, self.description, self.input_schema)


class EchoTool(Tool):
    """Returns its input. Exists only to exercise the loop."""

    name = "echo"
    description = "Return the supplied text unchanged."
    input_schema: Mapping[str, Any] = {
        "type": "object",
        "properties": {"text": {"type": "string", "description": "Text to return."}},
        "required": ["text"],
        "additionalProperties": False,
    }

    async def execute(self, tool_input: Mapping[str, Any]) -> ToolResult:
        text = tool_input.get("text")
        if not isinstance(text, str):
            return ToolResult("'text' must be a string", is_error=True)
        return ToolResult({"text": text})
