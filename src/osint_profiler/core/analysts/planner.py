"""The planning analyst: suggestions the gap rules cannot see.

§40 asks a model to propose high-information branches, and states the limit in
the same breath: **the budget engine remains authoritative over the decision.**
So this produces suggestions, never actions — the deterministic planner ranks
what to do next, the expansion engine decides what may run, and what a model
adds is a separate list an operator reads.

Where a model genuinely helps is narrow, and worth naming precisely. The
planner reasons over *structure*: which intelligence areas have nothing in
them, which graph nodes have not been followed. It is good at that and needs
no help with it. What it cannot do is read what the evidence actually says — a
bio naming a university, a repository description naming a framework, a
profile mentioning a city. Those are concrete next steps sitting in plain text
that no gap rule can see, because a gap rule looks at what is missing rather
than at what was found.

Three rules bound what comes back.

**A suggestion names a source, not an action on a person.** "Check this
university's public alumni pages" is a place to look. Anything phrased as an
approach to the subject — contacting them, testing a login, probing an account
— is refused here, before it reaches an operator who might act on it.

**Every suggestion cites the evidence it came from.** §16 holds: a next step
resting on nothing is a model's improvisation, and the operator following it
would be acting on the model rather than on the investigation.

**Nothing here schedules anything.** The suggestions are recorded beside the
plan. Whether any of them runs is the expansion engine's call under the
budget's ceiling, exactly as before this module existed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from uuid import uuid4

from osint_profiler.core.gaps.model import GapReport
from osint_profiler.core.models import Confidence, Evidence, Inference
from osint_profiler.core.planner.model import Plan
from osint_profiler.core.providers.ai.base import AIFinding, AIRequest
from osint_profiler.core.providers.ai.service import AIService

#: How much evidence one planning pass reads. Fewer than the evidence analyst
#: gets: a suggestion comes from a distinctive detail rather than from volume,
#: and forty items is already more context than a next step needs.
DEFAULT_EVIDENCE_LIMIT = 30

#: How many suggestions are kept. A list an operator will not read is the same
#: as no list, and a model asked for "ideas" will produce them indefinitely.
MAX_SUGGESTIONS = 6

DEFAULT_OUTPUT_TOKENS = 1_500

#: Wording that turns a place to look into an approach to a person. Matched
#: case-insensitively on whole words, and a hit refuses the suggestion rather
#: than rewriting it — a sentence that has to be edited to be acceptable is one
#: nobody should be acting on.
#:
#: This is a backstop, not the control. The instruction already scopes the task
#: to public sources; §9 forbids these outright, and a filter that silently
#: fixed a refusal-worthy suggestion would hide that the model proposed it.
_FORBIDDEN = re.compile(
    r"\b("
    # Reaching the person directly.
    r"contact|email them|message them|messaging|reach out|phone|call them|"
    r"get in touch|ask them|"
    # Anything behind authentication.
    r"log ?in|login|sign ?in|password|credential|brute|spray|"
    # Deception.
    r"phish|impersonat|pretext|social engineer|pose as|"
    # Circumventing access control.
    r"bypass|captcha|scrape behind|private api|paywall|"
    # Establishing a relationship with the account. `request` and `connect`
    # are matched broadly on purpose: "connection request", "friend request"
    # and "connect with them" are the same act under three names, and a
    # narrow list of phrasings is a list an operator eventually finds a gap
    # in — as this one did.
    r"friend request|connection request|connect(?:ion)? request|connect with|"
    r"add them|follow them|subscribe to them|dm\b|direct message"
    r")",
    re.IGNORECASE,
)

INSTRUCTIONS = """\
Read the evidence and suggest concrete public sources worth checking next.

A good suggestion names something the evidence itself points at — an \
institution mentioned in a bio, a project whose registry page would carry more \
detail, a publication venue, a public directory the subject appears to belong \
in. Say which source to look at and what it would establish.

Rules:
- Suggest only public sources anyone could read. Never suggest contacting the \
subject, accessing an account, or anything requiring authentication.
- Every suggestion must cite the evidence that prompted it.
- Suggest nothing if the evidence points nowhere specific. A short list of \
real leads beats a long list of guesses.
"""


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One public source a model thinks is worth reading, and why."""

    what: str
    reasoning: str
    confidence: float
    evidence_ids: tuple[str, ...]

    def describe(self) -> str:
        return f"{self.what} ({self.confidence:.0%})"


@dataclass(slots=True)
class PlanningReport:
    """What the model suggested, beside the plan it did not change."""

    suggestions: list[Suggestion] = field(default_factory=list)
    #: Suggestions refused for proposing an approach to the subject rather
    #: than a source to read. Kept rather than dropped: a model reaching for
    #: those is worth an operator knowing about.
    refused: list[str] = field(default_factory=list)
    #: Findings the provider returned that failed validation upstream.
    rejected: list[str] = field(default_factory=list)
    unavailable_reason: str = ""
    tokens: int = 0
    cost: float = 0.0
    #: Cache backing `as_inferences`, so repeat calls return the same IDs.
    _inferences: list[Inference] | None = field(default=None, repr=False)

    @property
    def ran(self) -> bool:
        return not self.unavailable_reason

    def describe(self) -> str:
        """One line an operator can read."""
        if not self.ran:
            return f"no planning suggestions: {self.unavailable_reason}"
        if not self.suggestions and not self.refused:
            return "the evidence pointed at no specific next source"

        line = f"{len(self.suggestions)} suggested source(s)"
        if self.refused:
            line += f", {len(self.refused)} refused as out of scope"
        return line

    def as_inferences(self, provider: str = "ai") -> list[Inference]:
        """The suggestions, recorded the way the platform stores model output.

        Inferences rather than actions: a suggestion is something a model
        concluded from the evidence, and storing it as anything else would let
        it read as a decision the platform made.

        Built once and cached, because the IDs have to be stable. A caller
        records these on the investigation, the critic then reviews them by ID,
        and the synthesis joins the two — minting fresh IDs on a second call
        would silently break that join and leave every defect unattached.
        """
        if self._inferences is None:
            self._inferences = [
                Inference(
                    id=str(uuid4()),
                    claim=f"worth checking: {item.what}",
                    confidence=Confidence(
                        score=item.confidence,
                        explanation=(
                            f"suggested by {provider} as a next source to read; "
                            "a proposal for an operator, not a scheduled action"
                        ),
                    ),
                    evidence_ids=list(item.evidence_ids),
                    produced_by=provider,
                    reasoning_summary=item.reasoning,
                )
                for item in self.suggestions
            ]
        return self._inferences


@dataclass(slots=True)
class PlanningAnalyst:
    """Suggests public sources the evidence points at."""

    ai: AIService
    evidence_limit: int = DEFAULT_EVIDENCE_LIMIT
    max_suggestions: int = MAX_SUGGESTIONS
    max_output_tokens: int = DEFAULT_OUTPUT_TOKENS

    async def analyze(
        self, evidence: list[Evidence], *, gaps: GapReport | None = None, plan: Plan | None = None
    ) -> PlanningReport:
        """Read the evidence for next sources, never raising for a survivable failure."""
        report = PlanningReport()

        if not evidence:
            report.unavailable_reason = "no evidence to plan from"
            return report

        outcome = await self.ai.analyze(
            AIRequest(
                instructions=INSTRUCTIONS + _context(gaps, plan),
                evidence=tuple(evidence[: self.evidence_limit]),
                task="planning",
                max_output_tokens=self.max_output_tokens,
            )
        )

        if not outcome.succeeded:
            report.unavailable_reason = outcome.describe()
            return report

        if outcome.result is not None:
            report.tokens = outcome.result.usage.total
            report.cost = outcome.result.cost
            report.rejected = list(outcome.result.rejected)

        for finding in outcome.findings:
            if len(report.suggestions) >= self.max_suggestions:
                break

            suggestion = _as_suggestion(finding)
            if suggestion is None:
                report.refused.append(finding.finding[:120])
                continue

            report.suggestions.append(suggestion)

        return report


def _context(gaps: GapReport | None, plan: Plan | None) -> str:
    """Tell the model what is already known to be missing.

    Supplied so a suggestion adds to the plan rather than restating it: the
    deterministic layer already names the empty areas, and a model repeating
    them back costs a call and teaches an operator nothing.
    """
    lines: list[str] = []

    if gaps is not None and gaps.gaps:
        areas = sorted({gap.area for gap in gaps.gaps})[:6]
        lines.append(
            "\nAreas the investigation already knows are thin: "
            + ", ".join(areas)
            + ". Suggesting 'look for these' adds nothing — suggest where."
        )

    if plan is not None and plan.actions:
        lines.append(
            f"\n{len(plan.actions)} next action(s) are already planned "
            "structurally. Read the evidence for sources those would miss."
        )

    return "".join(lines)


def _as_suggestion(finding: AIFinding) -> Suggestion | None:
    """Turn a finding into a suggestion, or refuse it.

    Refused rather than rewritten. A suggestion that has to be edited to be
    acceptable is one nobody should act on, and quietly fixing it would hide
    that the model proposed an approach to a person (§9).
    """
    text = finding.finding.strip()
    if not text:
        return None

    if _FORBIDDEN.search(text):
        return None

    return Suggestion(
        what=text,
        reasoning=finding.reasoning_summary,
        confidence=finding.confidence,
        evidence_ids=tuple(finding.evidence_ids),
    )
