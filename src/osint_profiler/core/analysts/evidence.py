"""The evidence analyst: what a model is allowed to do with what was collected.

§37 gives this layer three verbs — classify, summarize, correlate — and one
prohibition that outranks them: **AI cannot invent evidence**. Everything here
is shaped by making that prohibition structural rather than aspirational.

Three decisions carry the weight.

**The analyst selects; it does not summarize everything.** A run can produce
hundreds of observations and a request carries sixty. Which sixty is not a
detail — a model handed the least distinctive evidence reasons badly and costs
the same doing it. So selection is explicit, ranked, and reported: the result
says what was analyzed and what was left out, because a finding drawn from a
tenth of the evidence is a different claim from one drawn from all of it.

**Output lands as `Inference`, never `Evidence`.** The domain model already
enforces this — `Inference.evidence_ids` has `min_length=1`, so an uncited
conclusion cannot be constructed at all. This module never touches the
evidence store. §16 is not a rule the analyst follows; it is a shape it cannot
escape.

**A model that could not run is not a model that found nothing.** The same
distinction the OCR seam and the AI service both preserve. An analysis with no
provider reports that, and an investigation reading its own results can tell
"nobody looked" from "nothing was there".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from osint_profiler.core.models import (
    Confidence,
    Evidence,
    Inference,
    SourceReliability,
)
from osint_profiler.core.providers.ai.base import (
    MAX_EVIDENCE_ITEMS,
    AIFinding,
    AIRequest,
    FindingType,
)
from osint_profiler.core.providers.ai.service import AIOutcome, AIService

#: What the analyst is asked to do. Deliberately narrow: §37 permits
#: classifying, summarizing and correlating what was collected, and nothing
#: about the instruction invites the model to go looking further.
INSTRUCTIONS = """\
Analyze the supplied evidence and report what it supports.

Look for:
- observations: what the evidence directly states
- inferences: conclusions the evidence supports but does not state
- contradictions: evidence items that disagree with each other
- gaps: questions the evidence raises but does not answer

Do not speculate beyond the evidence. A short, well-supported list is a better
answer than a long one that reaches.
"""

#: How much evidence one analysis carries. Below the interface ceiling on
#: purpose: the last few items in a ranked list are the least distinctive, and
#: paying for them buys noise.
DEFAULT_EVIDENCE_LIMIT = 40

#: How much of the output budget one analysis gets.
DEFAULT_OUTPUT_TOKENS = 2_000

#: Reliability ordering used when ranking. Not a score — a sort key. An
#: official record outranks a forum post for the same claim, and a model given
#: the better sources first reasons over better material.
_RELIABILITY_RANK: dict[SourceReliability, int] = {
    SourceReliability.HIGH: 0,
    SourceReliability.MEDIUM: 1,
    SourceReliability.LOW: 2,
    SourceReliability.NOT_A_SOURCE: 3,
}


@dataclass(slots=True)
class AnalyzedFinding:
    """One inference, paired with the kind the model said it was.

    The pair exists because `Inference` is the platform's word for "not
    directly observed" and carries no finer distinction, while §37 turns on
    exactly that distinction — an observation restates evidence, an inference
    goes beyond it, and only the first is safe to read as fact. Rather than
    smuggle the kind into a text field, it is carried alongside.
    """

    inference: Inference
    kind: FindingType

    @property
    def is_observation(self) -> bool:
        return self.kind is FindingType.OBSERVATION


@dataclass(slots=True)
class AnalysisReport:
    """What one analysis produced, and what it could not.

    `unanalyzed` is not a footnote. A finding drawn from forty of four hundred
    observations is a different claim from one drawn from all of them, and a
    report that hides the difference invites the reader to over-read it.
    """

    findings: list[AnalyzedFinding] = field(default_factory=list)
    #: Evidence items the selection left out.
    unanalyzed: int = 0
    #: Total supplied to the analyst.
    analyzed: int = 0
    #: Why nothing was produced, when nothing was. Empty on success.
    unavailable_reason: str = ""
    #: Findings the provider returned that did not survive validation.
    rejected: list[str] = field(default_factory=list)
    tokens: int = 0
    cost: float = 0.0

    @property
    def ran(self) -> bool:
        """Whether a model actually analyzed anything.

        False for an absent provider and for a budget refusal alike. A report
        saying the model found nothing when nothing was asked is wrong, not
        merely thin.
        """
        return not self.unavailable_reason

    @property
    def inferences(self) -> list[Inference]:
        """Everything the model produced, as the platform stores it."""
        return [item.inference for item in self.findings]

    @property
    def observations(self) -> list[Inference]:
        """Statements the model said restate the evidence directly."""
        return [item.inference for item in self.findings if item.is_observation]

    def of_kind(self, kind: FindingType) -> list[Inference]:
        return [item.inference for item in self.findings if item.kind is kind]

    def describe(self) -> str:
        """One line an operator can read."""
        if not self.ran:
            return f"no analysis: {self.unavailable_reason}"

        line = f"{len(self.findings)} inference(s) from {self.analyzed} evidence item(s)"
        if self.unanalyzed:
            line += f", {self.unanalyzed} not analyzed"
        if self.rejected:
            line += f", {len(self.rejected)} rejected"
        return line


@dataclass(slots=True)
class EvidenceAnalyst:
    """Reads collected evidence through a model, and records inferences."""

    ai: AIService
    evidence_limit: int = DEFAULT_EVIDENCE_LIMIT
    max_output_tokens: int = DEFAULT_OUTPUT_TOKENS

    async def analyze(self, evidence: list[Evidence]) -> AnalysisReport:
        """Analyze `evidence`, never raising for anything a run can survive."""
        if not evidence:
            return AnalysisReport(unavailable_reason="no evidence to analyze")

        selected = self.select(evidence)
        report = AnalysisReport(
            analyzed=len(selected),
            unanalyzed=len(evidence) - len(selected),
        )

        outcome = await self.ai.analyze(
            AIRequest(
                instructions=INSTRUCTIONS,
                evidence=tuple(selected),
                task="evidence_analysis",
                max_output_tokens=self.max_output_tokens,
            )
        )

        if not outcome.succeeded:
            report.unavailable_reason = outcome.describe()
            return report

        report.findings = [
            AnalyzedFinding(inference=_as_inference(f, outcome), kind=f.finding_type)
            for f in outcome.findings
        ]

        # `is not None`, not truthiness: AIResult defines __len__, so a result
        # carrying no findings is falsy. Testing it for truth would drop the
        # tokens a refused-everything call still cost and hide the reasons its
        # findings were refused — the two things most worth seeing when a model
        # returns nothing usable.
        if outcome.result is not None:
            report.rejected = list(outcome.result.rejected)
            report.tokens = outcome.result.usage.total
            report.cost = outcome.result.cost

        return report

    def select(self, evidence: list[Evidence]) -> list[Evidence]:
        """Choose which evidence the model sees, best first.

        Ranked rather than truncated arbitrarily, because the alternative is
        letting collection order decide what gets reasoned over. Three signals,
        in order:

        1. **Reliability.** An official record outranks a forum post.
        2. **Confidence.** Within a tier, the better-supported item first.
        3. **Distinct values.** A near-duplicate observation adds nothing to
           reason over while costing a slot that a different one could use.

        Ties keep collection order, so the selection is deterministic — an
        analyst that varied run to run could not be verified.
        """
        limit = min(self.evidence_limit, MAX_EVIDENCE_ITEMS)

        ranked = sorted(
            enumerate(evidence),
            key=lambda pair: (
                _RELIABILITY_RANK.get(pair[1].source_reliability, 9),
                -pair[1].confidence.score,
                pair[0],
            ),
        )

        chosen: list[Evidence] = []
        seen: set[str] = set()

        for _, item in ranked:
            key = (item.normalized_value or item.raw_value).strip().lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append(item)
            if len(chosen) >= limit:
                break

        return chosen


def _as_inference(finding: AIFinding, outcome: AIOutcome) -> Inference:
    """Turn one validated finding into an inference the platform can store.

    Every inference names the model that produced it. §16 again: an operator
    reading a graph must be able to tell what a collector observed from what a
    model concluded, and the producer is how.
    """
    produced_by = outcome.result.provider if outcome.result else "ai"
    model = outcome.result.model if outcome.result else ""

    return Inference(
        id=str(uuid4()),
        claim=finding.finding,
        confidence=Confidence(
            score=finding.confidence,
            explanation=(
                f"reported by {produced_by}"
                + (f" ({model})" if model else "")
                + f" as {finding.finding_type.value}"
            ),
        ),
        evidence_ids=list(finding.evidence_ids),
        produced_by=produced_by,
        reasoning_summary=finding.reasoning_summary,
        contradictions=list(finding.contradicts),
    )
