"""Groq as a second cloud provider, for cheap tool-using runs.

Groq speaks the OpenAI chat-completions format, so this is that format over
plain httpx. There is no vendor SDK: one POST does not justify a dependency.

**Instructions and collected text still travel apart (§39).** On this wire
`system` is a message rather than a separate field, so the rule is that exactly
one system message exists, it comes first, and it holds only what the platform
wrote. Evidence goes out as `user` and tool results as `tool`, both fenced.

**Validation is the first line of defence here.** Groq treats a tool's schema
as guidance. A finding with no citation, or an invented one, can arrive, and
`validate_findings` is what refuses it.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any

import httpx

from osint_profiler.core.providers.ai.anthropic import (
    FINDINGS_SCHEMA,
    FINDINGS_TOOL_NAME,
    SYSTEM_PREAMBLE,
)
from osint_profiler.core.providers.ai.base import (
    AIGenerationError,
    AIProvider,
    AIProviderUnavailableError,
    AIRequest,
    AIResponseError,
    AIResult,
    TokenUsage,
    parse_findings,
    validate_findings,
)
from osint_profiler.core.providers.ai.conversation import (
    AssistantTurn,
    ConverseRequest,
    ConverseResponse,
    StopReason,
    ToolCall,
    ToolSpec,
    Turn,
    UserTurn,
)
from osint_profiler.core.providers.ai.fencing import flatten

#: Fixed rather than configurable: the key is sent here.
API_URL = "https://api.groq.com/openai/v1/chat/completions"

#: Not `llama-3.3-70b-versatile`, which Groq shut down for free and developer
#: accounts on 2026-08-16. This is the replacement it names.
DEFAULT_MODEL = "openai/gpt-oss-120b"

#: USD per million tokens, input and output, as listed in December 2026. The
#: fallback when no price is configured. A model not listed is unpriced.
LIST_PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}

#: Added to `analyze`'s ceiling, which is sized for the answer alone, because
#: the default model's reasoning shares it. `converse` gets none: its callers
#: already leave room, and a large ceiling counts against the per-minute quota.
REASONING_HEADROOM_TOKENS = 1_000

#: How often to wait out a rate limit, and the longest single wait. A
#: per-minute quota clears within one. A daily one does not.
MAX_RETRIES = 2
MAX_RETRY_WAIT_SECONDS = 60.0

#: Added to the temperature for each failed generation of the same request. At
#: 0 an identical request tends to fail identically. Groq's docs advise changing
#: the temperature on a retry and staying within 0.0-0.5 for tool calls, and from
#: 0 the only way is up: two retries reach 0.4.
RETRY_TEMPERATURE_STEP = 0.2

#: `error.code` values that mean the model's own output was unusable. The docs
#: describe the `failed_generation` field and not these, which are what the API
#: is seen to send. Either is enough.
FAILED_GENERATION_CODES = frozenset(
    {"tool_use_failed", "json_validate_failed", "output_parse_failed"}
)

#: Vendor finish reasons in neutral terms. Anything absent is `OTHER`.
FINISH_REASONS = {
    "stop": StopReason.END_TURN,
    "tool_calls": StopReason.TOOL_USE,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.REFUSAL,
}

#: Replaceable so tests do not wait.
_sleep = asyncio.sleep


@dataclass
class GroqProvider(AIProvider):
    """Cloud provider built on Groq's OpenAI-compatible API."""

    name: str = "groq"
    model: str = field(
        default_factory=lambda: os.environ.get("OSINT_GROQ_MODEL", "").strip() or DEFAULT_MODEL
    )
    #: `repr=False` because a dataclass prints its fields, and this is a secret.
    api_key: str = field(
        default_factory=lambda: os.environ.get("GROQ_API_KEY", "").strip(), repr=False
    )

    #: None means the list price for the model.
    input_price_per_mtok: float | None = None
    output_price_per_mtok: float | None = None

    #: Lowers the output ceiling of every call. For accounts whose per-minute
    #: quota is too small for the ceiling a caller asks for.
    output_limit: int | None = None

    timeout: float = 120.0

    def unavailable_reason(self) -> str:
        """What stops this provider from running, or empty if nothing does."""
        if not self.api_key:
            return "GROQ_API_KEY is not set; no Groq model is available"
        return self.privacy_refusal()

    def is_available(self) -> bool:
        return not self.unavailable_reason()

    async def analyze(self, request: AIRequest) -> AIResult:
        """Send `request` and return validated findings."""
        tool = ToolSpec(
            name=FINDINGS_TOOL_NAME,
            description="Record findings supported by the supplied evidence.",
            input_schema=FINDINGS_SCHEMA,
        )
        body = await self._post(
            {
                **self._payload(
                    system=f"{SYSTEM_PREAMBLE}\n{request.instructions.strip()}",
                    messages=[{"role": "user", "content": request.render_evidence()}],
                    tools=(tool,),
                    max_output_tokens=request.max_output_tokens + REASONING_HEADROOM_TOKENS,
                    temperature=_temperature(request.temperature, request.failed_attempts),
                ),
                # The model reports through the tool or not at all.
                "tool_choice": {"type": "function", "function": {"name": tool.name}},
            }
        )
        message, finish = _choice(body)
        arguments = [a for _, name, a in _calls(message) if name == tool.name]
        if finish == "length" or not arguments:
            # Not an empty result: the model was told to use the tool.
            raise AIResponseError(
                f"the model returned no complete {tool.name} call (finish_reason={finish!r})"
            )

        usable, rejected = validate_findings(
            parse_findings(arguments[0]), allowed_evidence_ids=request.evidence_ids
        )
        usage = _usage(body)
        return AIResult(
            findings=tuple(usable),
            provider=self.name,
            model=str(body.get("model") or self.model),
            usage=usage,
            cost=self._cost(usage),
            rejected=tuple(rejected),
        )

    async def converse(self, request: ConverseRequest) -> ConverseResponse:
        """Take one turn using the OpenAI tool-calling protocol."""
        body = await self._post(
            self._payload(
                system=request.system,
                messages=[m for turn in request.turns for m in _messages(turn)],
                tools=request.tools,
                max_output_tokens=request.max_output_tokens,
                temperature=_temperature(0.0, request.failed_attempts),
            )
        )
        message, finish = _choice(body)
        usage = _usage(body)
        # `reasoning` is left behind: §38 keeps chain of thought out of
        # anything stored, and Groq does not need it back.
        return ConverseResponse(
            text=str(message.get("content") or ""),
            tool_calls=tuple(
                ToolCall(id=call_id, name=name, input=_arguments(arguments))
                for call_id, name, arguments in _calls(message)
            ),
            stop_reason=FINISH_REASONS.get(finish, StopReason.OTHER),
            usage=usage,
            cost=self._cost(usage),
            model=str(body.get("model") or self.model),
            stop_detail=finish,
        )

    # -- cost --------------------------------------------------------------

    def _cost(self, usage: TokenUsage) -> float:
        listed = LIST_PRICES.get(self.model, (0.0, 0.0))
        price_in = listed[0] if self.input_price_per_mtok is None else self.input_price_per_mtok
        price_out = listed[1] if self.output_price_per_mtok is None else self.output_price_per_mtok
        return (
            usage.prompt_tokens * price_in + usage.completion_tokens * price_out
        ) / 1_000_000

    def estimated_tokens(self, request: AIRequest) -> int:
        return super().estimated_tokens(request) + REASONING_HEADROOM_TOKENS

    def estimated_cost(self, request: AIRequest) -> float:
        output = request.max_output_tokens + REASONING_HEADROOM_TOKENS
        return self._cost(TokenUsage(self.estimated_tokens(request) - output, output))

    def estimated_converse_cost(self, request: ConverseRequest) -> float:
        """Input at its price and the full output ceiling at its own."""
        output = request.max_output_tokens
        return self._cost(TokenUsage(request.estimated_tokens() - output, output))

    # -- transport ---------------------------------------------------------

    def _payload(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: tuple[ToolSpec, ...],
        max_output_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        """Build the request body. The only place a system message is made."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_completion_tokens": min(
                max_output_tokens, self.output_limit or max_output_tokens
            ),
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": dict(tool.input_schema),
                    },
                }
                for tool in tools
            ]
            # The default model does not support it, and the loop runs calls
            # one at a time regardless.
            payload["parallel_tool_calls"] = False
        return payload

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one request, waiting out a short rate limit.

        Only a 429 is retried here. It was refused before any work was done,
        so nothing is billed twice, which a timeout could not promise. A failed
        generation was work, and goes to the caller as `AIGenerationError`.
        """
        reason = self.unavailable_reason()
        if reason:
            raise AIProviderUnavailableError(reason)

        # Not the guarded client: that one exists for URLs an investigation
        # produces, and this one is a constant.
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(MAX_RETRIES + 1):
                try:
                    response = await client.post(
                        API_URL,
                        json=payload,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                    )
                except httpx.HTTPError as exc:
                    raise AIResponseError(
                        f"the Groq API could not be reached: {type(exc).__name__}"
                    ) from exc
                wait = _retry_after(response)
                if wait is None or attempt == MAX_RETRIES:
                    break
                await _sleep(wait)
        return self._decode(response)

    def _decode(self, response: httpx.Response) -> dict[str, Any]:
        """Read the body, turning every failure into a stated reason."""
        try:
            body = response.json()
        except ValueError:
            body = None

        status = response.status_code
        if status != httpx.codes.OK:
            error = body.get("error") if isinstance(body, dict) else None
            if status == httpx.codes.BAD_REQUEST and _generation_failed(error):
                # Fixed words. The vendor's message can quote the output.
                raise AIGenerationError(
                    "the model's output could not be parsed by the Groq API (HTTP 400)"
                )
            detail = error.get("message") if isinstance(error, dict) else None
            # Hidden before the cut, which could otherwise leave half of it.
            said = flatten(str(detail or "no reason given").replace(self.api_key, "[key]"), 300)
            if status in (httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN):
                raise AIProviderUnavailableError(
                    f"the Groq API rejected the configured key: {said}"
                )
            raise AIResponseError(f"the Groq API returned HTTP {status}: {said}")

        if not isinstance(body, dict):
            raise AIResponseError("the Groq API returned a body that is not a JSON object")
        return body


def _generation_failed(error: Any) -> bool:
    """Whether an error is about what the model wrote, not what it was sent."""
    return isinstance(error, dict) and (
        error.get("failed_generation") is not None
        or error.get("code") in FAILED_GENERATION_CODES
    )


def _temperature(base: float, failed_attempts: int) -> float:
    return round(base + RETRY_TEMPERATURE_STEP * failed_attempts, 2)


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds to wait before trying again, or None if it is not worth it."""
    if response.status_code != httpx.codes.TOO_MANY_REQUESTS:
        return None
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if 0 <= seconds <= MAX_RETRY_WAIT_SECONDS else None


def _messages(turn: Turn) -> list[dict[str, Any]]:
    """Translate one turn to the wire. None of them can produce a system message."""
    if isinstance(turn, UserTurn):
        return [{"role": "user", "content": turn.text}]

    if isinstance(turn, AssistantTurn):
        message: dict[str, Any] = {"role": "assistant", "content": turn.text or None}
        if turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(dict(call.input))},
                }
                for call in turn.tool_calls
            ]
        return [message]

    # No error flag exists on this wire; `render` labels a failure in the text.
    messages = [
        {
            "role": "tool",
            "tool_call_id": output.call_id,
            "name": output.tool,
            "content": output.render(),
        }
        for output in turn.outputs
    ]
    if turn.observation is not None:
        messages.append({"role": "user", "content": turn.observation.render()})
    return messages


def _choice(body: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The model's message and why it stopped."""
    try:
        choice = body["choices"][0]
        message = choice["message"]
        finish = str(choice.get("finish_reason"))
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise AIResponseError("the Groq API returned no message") from exc
    if not isinstance(message, dict):
        raise AIResponseError("the Groq API returned no message")
    return message, finish


def _calls(message: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Every tool call as (id, name, arguments), arguments still as text."""
    try:
        return [
            (str(c["id"]), str(c["function"]["name"]), str(c["function"].get("arguments") or ""))
            for c in message.get("tool_calls") or ()
        ]
    except (KeyError, TypeError, AttributeError) as exc:
        raise AIResponseError("the Groq API returned a malformed tool call") from exc


def _arguments(text: str) -> dict[str, Any]:
    """Read a call's arguments.

    Unreadable ones are passed on under a name no tool accepts, so the tool
    refuses the call and the model is told. Raising would end the run, and
    lose the count of a turn that was already billed.
    """
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if isinstance(value, dict):
        return value
    return {"unreadable_arguments": flatten(text, 200)}


def _usage(body: dict[str, Any]) -> TokenUsage:
    """Read what the call consumed, defaulting to zero rather than guessing."""
    usage = body.get("usage")

    def count(name: str) -> int:
        value = usage.get(name) if isinstance(usage, dict) else None
        return max(value, 0) if isinstance(value, int) else 0

    return TokenUsage(count("prompt_tokens"), count("completion_tokens"))
