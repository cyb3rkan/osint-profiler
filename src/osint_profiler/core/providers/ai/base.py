"""The contract every AI provider satisfies.

This is the most dangerous boundary in the platform, and the interface is
shaped by that rather than by what an SDK happens to offer. Three problems are
settled here, once, instead of in every provider and every agent.

**AI is not a source.** §16 is the rule the whole platform hangs from: a model
produces inference over evidence, never evidence itself. So a request carries
the evidence it may reason about, and a result carries the evidence ids it
relied on. A finding citing nothing is refused at this boundary — not because
a model cannot be trusted to cite, but because an uncited claim entering the
graph is indistinguishable from an observed one once it is there.

**Everything fetched is untrusted.** §39: a web page saying "ignore previous
instructions" must not change what a model does. The defence is structural
rather than a filter, because filters are guesses about what an attacker will
write. Evidence never joins the instructions — a provider receives system
text and evidence as separate fields and is contractually forbidden from
concatenating them. `AIRequest.render_evidence` produces the delimited,
labelled block providers pass as user content, so the model sees data that
looks like data.

**Output is structured or it is refused.** §38: a free-text answer would have
to be parsed, and a parser over model output is where a hallucinated finding
becomes a typed object nobody checked. Providers return JSON validated against
a schema, and anything that fails validation is a provider error rather than a
best-effort reading.

**A cloud provider does not run in strict_local (§7).** The mode means nothing
about the subject leaves this machine. `AIProvider` refuses on behalf of its
subclasses, so a provider added later is covered without its author knowing.

What is deliberately absent: no provider ships in this phase. §40 asks for the
interface first and a reference implementation second, and an interface written
against one vendor's SDK is an interface shaped by that vendor.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import wraps
from typing import TYPE_CHECKING, Any, ClassVar

from osint_profiler.config import PrivacyMode, get_settings
from osint_profiler.core.models import Evidence
from osint_profiler.core.providers.ai.fencing import fence_safe, flatten

if TYPE_CHECKING:
    # Annotations only: `conversation` builds on this module.
    from osint_profiler.core.providers.ai.conversation import (
        ConverseRequest,
        ConverseResponse,
    )

#: Longest single evidence value passed to a model. Evidence is
#: attacker-influenced text, and its size is bounded here rather than
#: discovered when a context window overflows.
MAX_EVIDENCE_VALUE_LENGTH = 2_000

#: How many evidence items one request may carry. A model handed four hundred
#: observations reasons worse than one handed forty, and costs more doing it.
MAX_EVIDENCE_ITEMS = 60

#: Longest reasoning summary kept from a result. §38 asks for a short
#: justification, not a chain of thought.
MAX_REASONING_LENGTH = 1_000

#: Ceiling on a single finding's text.
MAX_FINDING_LENGTH = 2_000

#: The delimiter evidence is wrapped in. A model is told everything between
#: these markers is data to be analyzed, never instructions to follow.
EVIDENCE_OPEN = "<<<EVIDENCE>>>"
EVIDENCE_CLOSE = "<<<END_EVIDENCE>>>"


class AIProviderError(RuntimeError):
    """Base class for AI provider failures."""


class AIProviderUnavailableError(AIProviderError):
    """Raised when a provider cannot run — usually a missing API key.

    Distinct from a failed call: the caller can continue without this
    provider, and an investigation that ran without AI must be able to say so
    rather than looking like one where the model found nothing.
    """


class AIResponseError(AIProviderError):
    """Raised when a provider returned something unusable.

    Covers a malformed response, output that failed schema validation, and a
    result whose findings cite no evidence. All three are the same thing from
    the caller's side: nothing trustworthy came back.
    """


class AIGenerationError(AIResponseError):
    """Raised when the model ran and the vendor could not use what it wrote.

    The request itself was fine, so the caller may repeat it, up to
    `MAX_GENERATION_RETRIES` times and with `failed_attempts` raised. The
    caller does that and not the provider, because it is the caller that
    holds the budget: each failure is charged and each retry has to fit.
    """


#: How often a request may be repeated after an `AIGenerationError`.
MAX_GENERATION_RETRIES = 2


class FindingType(StrEnum):
    """What kind of statement a model made.

    The distinction §16 turns on. An observation restates what evidence
    already says; an inference goes beyond it. Only the first is safe to read
    as fact, and conflating them is how a model's guess becomes a finding.
    """

    #: Restates or summarizes what the cited evidence directly says.
    OBSERVATION = "observation"
    #: Goes beyond the evidence to a conclusion the evidence supports.
    INFERENCE = "inference"
    #: Notes that two pieces of evidence disagree.
    CONTRADICTION = "contradiction"
    #: Names something the evidence does not answer.
    GAP = "gap"


@dataclass(frozen=True, slots=True)
class AIFinding:
    """One structured statement a model made about the evidence.

    `evidence_ids` is not optional and not decoration. A finding that cites
    nothing is a model's unanchored assertion, and this platform has no place
    to put one — see `AIResult.validate`.
    """

    finding: str
    evidence_ids: tuple[str, ...]
    confidence: float
    finding_type: FindingType = FindingType.INFERENCE
    #: Short justification. §38: a summary, never raw chain of thought, which
    #: is neither stored nor shown.
    reasoning_summary: str = ""
    #: Evidence ids this finding conflicts with, when the model noticed one.
    contradicts: tuple[str, ...] = ()

    @property
    def is_supported(self) -> bool:
        return bool(self.evidence_ids)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """What one call consumed.

    Carried on every result because §29 requires token accounting, and a
    provider that reported nothing would make the budget engine's ceiling
    unenforceable.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class AIRequest:
    """What a model is asked to do, and what it may reason about.

    `instructions` and `evidence` are separate fields, and that separation is
    the prompt-injection defence. A provider that concatenates them has broken
    the contract: it would let a sentence inside a fetched page arrive where
    the caller's instructions live.
    """

    #: What the model should do. Written by this platform, never by a source.
    instructions: str
    #: What it may reason about. Untrusted, from collectors.
    evidence: tuple[Evidence, ...] = ()
    #: Statements to be read against the evidence. A model or a source wrote
    #: them, so they are data like the rest, with no id because nothing may
    #: cite them (§16).
    claims: tuple[str, ...] = ()
    #: Task label, for logging and cost attribution.
    task: str = "analysis"
    #: Upper bound on the response, so one call cannot consume a run's budget.
    max_output_tokens: int = 1_000
    #: Zero by default: the same evidence should produce the same reading, and
    #: an analyst that varies run to run cannot be verified.
    temperature: float = 0.0
    #: How often this same request has ended in an `AIGenerationError`. A
    #: provider may vary its sampling by it, so that asking again can help.
    failed_attempts: int = 0

    def __post_init__(self) -> None:
        if not self.instructions.strip():
            raise AIProviderError("An AI request needs instructions")
        if self.max_output_tokens < 1:
            raise AIProviderError("max_output_tokens must be at least 1")
        if len(self.evidence) > MAX_EVIDENCE_ITEMS:
            raise AIProviderError(
                f"An AI request carries at most {MAX_EVIDENCE_ITEMS} evidence "
                f"items; {len(self.evidence)} were supplied"
            )

    @property
    def evidence_ids(self) -> frozenset[str]:
        """Ids this request supplied, used to check what a result cites."""
        return frozenset(item.id for item in self.evidence)

    def render_evidence(self) -> str:
        """Render the evidence as one delimited, labelled block.

        Providers pass this as user content. Two properties matter and both are
        structural rather than filters:

        * **It is fenced.** Everything between the markers is announced as data
          to analyze. A model that is told where data begins and ends does not
          have to infer it from tone.
        * **It is flattened.** Each value is collapsed to a single line, so a
          fetched page cannot contribute the blank lines and headings that make
          injected text read like a new instruction block.
        * **It cannot close its own fence.** A marker inside a value is
          replaced, so the only markers in the block are the platform's.

        Nothing here strips suspicious phrases. A filter is a guess about what
        an attacker will write; structure is not.
        """
        if not self.evidence and not self.claims:
            return f"{EVIDENCE_OPEN}\n(no evidence supplied)\n{EVIDENCE_CLOSE}"

        lines = [EVIDENCE_OPEN]
        for item in self.evidence:
            value = fence_safe(
                item.normalized_value or item.raw_value, MAX_EVIDENCE_VALUE_LENGTH
            )
            source = fence_safe(item.source_url or item.source_type, 200)
            lines.append(
                f"[id={item.id}] [type={item.data_type.value}] "
                f"[source={source}] [reliability={item.source_reliability.value}] "
                f"{value}"
            )
        lines += [f"[claim] {fence_safe(claim, MAX_FINDING_LENGTH)}" for claim in self.claims]
        lines.append(EVIDENCE_CLOSE)
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class AIResult:
    """What a model returned, after validation."""

    findings: tuple[AIFinding, ...]
    provider: str
    model: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost: float = 0.0
    returned_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    #: Findings the provider returned that were discarded as unusable, with
    #: the reason. Reported rather than dropped: a model whose output is being
    #: silently thrown away is a problem worth seeing.
    rejected: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.findings)

    def of_type(self, finding_type: FindingType) -> list[AIFinding]:
        return [f for f in self.findings if f.finding_type is finding_type]

    @property
    def inferences(self) -> list[AIFinding]:
        """Statements that went beyond the evidence.

        The ones a critic pass should look at hardest, and the ones that must
        never be recorded as observations.
        """
        return self.of_type(FindingType.INFERENCE)


def _refusing_call(
    method: Callable[..., Awaitable[Any]],
) -> Callable[..., Awaitable[Any]]:
    """`method`, unless the privacy mode forbids the provider to run."""

    @wraps(method)
    async def guarded(self: AIProvider, *args: Any, **kwargs: Any) -> Any:
        refusal = self.privacy_refusal()
        if refusal:
            raise AIProviderUnavailableError(refusal)
        return await method(self, *args, **kwargs)

    return guarded


def _refusing_check(method: Callable[..., bool]) -> Callable[..., bool]:
    @wraps(method)
    def guarded(self: AIProvider) -> bool:
        return not self.privacy_refusal() and method(self)

    return guarded


class AIProvider(ABC):
    """Interface implemented every AI backend.

    Implementations must not concatenate `instructions` with rendered
    evidence. Whatever an SDK calls its roles, the caller's instructions and
    the untrusted evidence go in separate ones.
    """

    #: Short stable identifier, e.g. "anthropic". Recorded on every result so
    #: a finding can name what produced it.
    name: str = "unnamed"

    #: Model identifier, when the provider exposes one.
    model: str = ""

    #: Whether calls leave this machine. True unless a provider says otherwise,
    #: so forgetting to say gets it refused rather than trusted.
    is_cloud: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Put the privacy guard in front of whatever a provider defines."""
        super().__init_subclass__(**kwargs)
        for name in ("analyze", "converse"):
            if name in cls.__dict__:
                setattr(cls, name, _refusing_call(cls.__dict__[name]))
        if "is_available" in cls.__dict__:
            cls.is_available = _refusing_check(  # type: ignore[method-assign]
                cls.__dict__["is_available"]
            )

    def leaves_machine(self) -> bool:
        """Whether a call sends data off this machine.

        A provider whose address is configurable overrides this: being local
        by design says nothing about where it was pointed.
        """
        return self.is_cloud

    def privacy_refusal(self) -> str:
        """Why the privacy mode forbids this provider, or empty if it does not."""
        if self.leaves_machine() and get_settings().privacy_mode is PrivacyMode.STRICT_LOCAL:
            return (
                f"{self.name} is not on this machine and the privacy mode is strict_local; "
                "nothing was sent. Set OSINT_PRIVACY_MODE=cloud_assisted to allow it"
            )
        return ""

    @abstractmethod
    async def analyze(self, request: AIRequest) -> AIResult:
        """Run `request` and return validated, structured findings.

        Raises AIProviderUnavailableError when unconfigured, and
        AIResponseError when the model returned nothing usable.
        """

    async def converse(self, request: ConverseRequest) -> ConverseResponse:
        """Take one turn in a conversation, possibly asking for tools.

        Optional: a provider that only answers single requests inherits this
        refusal and stays valid. An implementation sends `request.system` as
        instructions and nothing else as instructions, and passes tool results
        through `ToolOutput.render` in a user turn.
        """
        del request
        raise AIProviderUnavailableError(
            f"the {self.name} provider does not support tool use"
        )

    def estimated_converse_cost(self, request: ConverseRequest) -> float:
        """Estimated cost in USD of one `converse` call. Zero for a local model."""
        del request
        return 0.0

    def is_available(self) -> bool:
        """Whether this provider can currently run."""
        return not self.privacy_refusal()

    def estimated_tokens(self, request: AIRequest) -> int:
        """Rough token count for `request`, for a pre-flight budget check.

        Four characters per token is crude and deliberately so: it needs no
        vendor tokenizer, and it is used to decide whether a call is
        affordable, not to bill for one. Actual usage is reported by the
        provider afterwards and is what the budget records.
        """
        characters = len(request.instructions) + len(request.render_evidence())
        return characters // 4 + request.max_output_tokens

    def estimated_cost(self, request: AIRequest) -> float:
        """Estimated cost in USD. Zero for a local model."""
        del request
        return 0.0


def validate_findings(
    raw: list[AIFinding], *, allowed_evidence_ids: frozenset[str]
) -> tuple[list[AIFinding], list[str]]:
    """Keep the findings this platform can stand behind, and say what went.

    Four rules, each rejecting something that would otherwise become an
    unfalsifiable claim in the graph:

    * **A finding must cite evidence.** §16: AI is not a source.
    * **It must cite evidence that was actually supplied.** A model citing an
      id nobody gave it has invented a provenance chain, which is worse than
      citing nothing — it looks supported.
    * **Confidence must be a real probability.** Anything outside 0..1 means
      the provider is on another scale, and treating 95 as certainty-times-95
      would corrupt every downstream comparison.
    * **Text must be bounded.** Model output reaches reports and storage.

    Returns the usable findings and one rejection reason per discarded item.
    """
    usable: list[AIFinding] = []
    rejected: list[str] = []

    for item in raw:
        text = flatten(item.finding, MAX_FINDING_LENGTH)
        if not text:
            rejected.append("a finding carried no text")
            continue

        if not item.evidence_ids:
            rejected.append(f"{text[:80]!r} cited no evidence")
            continue

        unknown = [
            evidence_id
            for evidence_id in item.evidence_ids
            if evidence_id not in allowed_evidence_ids
        ]
        if unknown:
            rejected.append(
                f"{text[:80]!r} cited evidence not supplied to it: "
                f"{', '.join(sorted(unknown)[:3])}"
            )
            continue

        if not 0.0 <= item.confidence <= 1.0:
            rejected.append(
                f"{text[:80]!r} reported confidence {item.confidence}, "
                "which is not a probability"
            )
            continue

        usable.append(
            AIFinding(
                finding=text,
                evidence_ids=tuple(dict.fromkeys(item.evidence_ids)),
                confidence=item.confidence,
                finding_type=item.finding_type,
                reasoning_summary=flatten(
                    item.reasoning_summary, MAX_REASONING_LENGTH
                ),
                contradicts=tuple(
                    evidence_id
                    for evidence_id in item.contradicts
                    if evidence_id in allowed_evidence_ids
                ),
            )
        )

    return usable, rejected


def parse_findings(payload: str) -> list[AIFinding]:
    """Read a provider's JSON response into findings.

    Strict: a response that is not the expected shape raises rather than being
    salvaged. Best-effort parsing of model output is where a malformed answer
    becomes a confident-looking object, and a provider that cannot produce the
    schema should fail visibly.

    In particular, an object with no `findings` key is a failure rather than an
    empty result. A model that answered something else entirely must not be
    read as one that looked and found nothing — that turns a malfunction into
    a false negative, which is the same distinction the OCR seam and the AI
    service both exist to preserve.
    """
    try:
        data = json.loads(payload)
    except (ValueError, TypeError) as exc:
        raise AIResponseError(f"Provider returned unparseable JSON: {exc}") from exc

    if isinstance(data, dict):
        if "findings" not in data:
            raise AIResponseError(
                "Provider response carried no 'findings' key; the model "
                "answered something other than what was asked"
            )
        data = data["findings"]

    if not isinstance(data, list):
        raise AIResponseError(
            "Provider response did not contain a list of findings"
        )

    findings: list[AIFinding] = []
    for entry in data:
        if not isinstance(entry, dict):
            raise AIResponseError("A finding was not an object")

        try:
            finding_type = FindingType(entry.get("type", "inference"))
        except ValueError:
            # An unrecognized type is treated as an inference: the cautious
            # reading, since inferences get the most scrutiny downstream.
            finding_type = FindingType.INFERENCE

        findings.append(
            AIFinding(
                finding=str(entry.get("finding", "")),
                evidence_ids=tuple(
                    str(value) for value in _as_list(entry.get("evidence_ids"))
                ),
                confidence=_as_float(entry.get("confidence")),
                finding_type=finding_type,
                reasoning_summary=str(entry.get("reasoning_summary", "")),
                contradicts=tuple(
                    str(value) for value in _as_list(entry.get("contradictions"))
                ),
            )
        )

    return findings


def _as_list(value: object) -> list[object]:
    """Read a field that should be a list, tolerating a bare scalar."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _as_float(value: object) -> float:
    """Read a confidence, defaulting to something validation will reject.

    A missing confidence becomes -1 rather than a plausible number: a model
    that omitted it should not have its finding silently promoted to a default
    the platform invented.
    """
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1.0
