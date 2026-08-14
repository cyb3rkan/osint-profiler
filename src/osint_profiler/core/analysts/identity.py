"""The identity analyst: a second opinion the heuristic never has to take.

§38 draws the line this module is built around — **AI supplements the entity
resolver, it does not replace it.** The deterministic resolver decides; a model
reads the same evidence and says what it would have concluded; the two are
recorded side by side. Where they disagree, that disagreement is itself the
finding, and it is the input Phase 41's critic exists to weigh.

Why the disagreement matters more than either verdict alone: §20 calls mixing
up two people a critical quality failure, and the two failure modes are
opposite. The heuristic is deliberately conservative — it scores named signals
and refuses to merge on a probability — so it misses links a reader would find
obvious. A model is the reverse: it finds the obvious link and will also find
one that is not there. Neither is trustworthy alone; a pair that agrees is
worth more than either, and a pair that disagrees is worth flagging rather than
resolving.

Three rules hold.

**The heuristic verdict is the verdict.** Nothing here changes a `Resolution`.
The AI opinion travels beside it in a separate field, and every consumer sees
which is which.

**Every opinion cites evidence.** The same §16 guard as everywhere else: an
opinion with no citation is refused by the AI service before it reaches this
module, and one citing evidence neither candidate supplied is refused here.

**Comparisons are bounded and the omission is reported.** Every pair costs a
model call — twenty candidates is a hundred and ninety of them — so a ceiling
applies and the pairs it skipped are counted. A run that compared a third of
its pairs and said nothing would let a reader take "no disagreements found" as
a finding rather than as a budget outcome.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from osint_profiler.core.entities.resolver import (
    EntityResolver,
    IdentityCandidate,
    Resolution,
    Verdict,
)
from osint_profiler.core.models import Evidence
from osint_profiler.core.providers.ai.base import AIFinding, AIRequest
from osint_profiler.core.providers.ai.service import AIService

#: How many pairs one run will put to a model. Twenty candidates is 190 pairs;
#: this stops a wide run from spending an entire budget on identity alone, and
#: the pairs it skips are counted rather than dropped.
MAX_COMPARISONS = 60

#: Output budget per comparison. One verdict and a sentence of reasoning is a
#: small answer; a large ceiling here buys nothing but latency.
DEFAULT_OUTPUT_TOKENS = 600

#: Verdict words the model is asked to choose between. Deliberately the same
#: vocabulary the heuristic uses, so the two opinions are directly comparable
#: rather than needing a translation nobody can audit.
_VERDICT_WORDS = {v.value for v in Verdict}

INSTRUCTIONS = """\
Two sets of evidence are described below, labelled A and B. Decide whether \
they describe the same person.

Answer with exactly one finding whose text is one of these words:

  same_person, probably_same, uncertain, probably_different, different

Judge only on what the evidence shows. A shared handle on two platforms is \
weak on its own — handles are reused by unrelated people. A profile on one \
source linking directly to the other is strong. A common name is close to \
worthless.

Cite the evidence ids your judgement rests on. Say uncertain when the evidence \
does not settle it; that is a correct answer, not a failure.
"""


@dataclass(frozen=True, slots=True)
class SecondOpinion:
    """What a model concluded about one pair, beside what the heuristic did.

    `agrees` is computed rather than asked for: a model reporting its own
    agreement would be marking its own homework, and the comparison is a
    property of the two verdicts, not a claim either one makes.
    """

    left: str
    right: str
    heuristic: Resolution
    ai_verdict: Verdict
    ai_confidence: float
    reasoning: str
    evidence_ids: tuple[str, ...]

    @property
    def agrees(self) -> bool:
        return self.ai_verdict is self.heuristic.verdict

    @property
    def is_material_disagreement(self) -> bool:
        """Whether the two verdicts differ in a way that changes anything.

        Neighbouring verdicts — `same_person` against `probably_same`, or
        `uncertain` against `probably_different` — are the two sides reading
        the same weak signal slightly differently, and flagging those would
        bury the disagreements that matter. What matters is the two landing on
        opposite sides of "is this one person": one says join, the other says
        do not.
        """
        return _leans_same(self.ai_verdict) != _leans_same(self.heuristic.verdict)

    def describe(self) -> str:
        """One line an operator can read."""
        mark = "agrees" if self.agrees else "DISAGREES"
        return (
            f"{self.left} vs {self.right}: heuristic {self.heuristic.verdict.value} "
            f"({self.heuristic.score:.2f}), AI {self.ai_verdict.value} "
            f"({self.ai_confidence:.2f}) — {mark}"
        )


@dataclass(slots=True)
class IdentityReport:
    """Every comparison made, and every one that was not."""

    opinions: list[SecondOpinion] = field(default_factory=list)
    #: Pairs the ceiling or the budget prevented. Counted because "no
    #: disagreements" from a third of the pairs is a budget outcome, not a
    #: finding.
    not_compared: int = 0
    #: Comparisons where the model could not be reached, with the reason.
    failed: list[str] = field(default_factory=list)
    #: Opinions refused for citing nothing, or evidence neither side supplied.
    rejected: list[str] = field(default_factory=list)
    tokens: int = 0
    cost: float = 0.0

    @property
    def disagreements(self) -> list[SecondOpinion]:
        """Pairs where the model and the heuristic land on opposite sides."""
        return [o for o in self.opinions if o.is_material_disagreement]

    @property
    def corroborated(self) -> list[SecondOpinion]:
        return [o for o in self.opinions if o.agrees]

    @property
    def ran(self) -> bool:
        return bool(self.opinions) or not self.failed

    def describe(self) -> str:
        """One line an operator can read."""
        if not self.opinions and self.failed:
            return f"no identity analysis: {self.failed[0]}"
        if not self.opinions:
            return "no identity comparisons to make"

        line = (
            f"{len(self.opinions)} pair(s) compared, "
            f"{len(self.corroborated)} corroborated, "
            f"{len(self.disagreements)} disagreement(s)"
        )
        if self.not_compared:
            line += f", {self.not_compared} pair(s) not compared"
        return line


@dataclass(slots=True)
class IdentityAnalyst:
    """Puts every candidate pair to a model, beside the heuristic's verdict."""

    ai: AIService
    resolver: EntityResolver = field(default_factory=EntityResolver)
    max_comparisons: int = MAX_COMPARISONS
    max_output_tokens: int = DEFAULT_OUTPUT_TOKENS

    async def analyze(
        self, candidates: list[IdentityCandidate], evidence: list[Evidence]
    ) -> IdentityReport:
        """Compare every pair, never raising for anything a run can survive."""
        report = IdentityReport()

        if len(candidates) < 2:
            return report

        by_id = {item.id: item for item in evidence}
        pairs = list(combinations(candidates, 2))

        if len(pairs) > self.max_comparisons:
            report.not_compared = len(pairs) - self.max_comparisons
            pairs = pairs[: self.max_comparisons]

        for index, (left, right) in enumerate(pairs):
            # The heuristic runs regardless: its verdict is the verdict, and a
            # model that could not be reached costs a second opinion rather
            # than a resolution.
            heuristic = self.resolver.resolve(left, right)

            outcome = await self.ai.analyze(
                AIRequest(
                    instructions=INSTRUCTIONS,
                    evidence=tuple(self._evidence_for(left, right, by_id)),
                    task="identity_comparison",
                    max_output_tokens=self.max_output_tokens,
                )
            )

            if not outcome.succeeded:
                report.failed.append(outcome.describe())
                if outcome.refused_by_budget or outcome.unavailable:
                    # No later pair will fare better — a budget does not
                    # refill and an absent provider does not appear — so stop
                    # rather than repeating the same refusal once per pair.
                    #
                    # This pair counts as uncompared too: the refusal happened
                    # before the request was sent, so nothing was compared.
                    # Counting only the pairs after it would under-report the
                    # omission by one, which is precisely the kind of quiet
                    # arithmetic that makes a partial run read as a complete
                    # one.
                    report.not_compared += len(pairs) - index
                    break
                continue

            if outcome.result is not None:
                report.tokens += outcome.result.usage.total
                report.cost += outcome.result.cost
                report.rejected.extend(outcome.result.rejected)

            opinion = self._read(left, right, heuristic, outcome.findings)
            if opinion is None:
                report.rejected.append(
                    f"{left.key} vs {right.key}: no usable verdict returned"
                )
                continue

            report.opinions.append(opinion)

        return report

    @staticmethod
    def _evidence_for(
        left: IdentityCandidate,
        right: IdentityCandidate,
        by_id: dict[str, Evidence],
    ) -> list[Evidence]:
        """The evidence behind both candidates, deduplicated in order.

        Only what the two candidates actually rest on. Handing the model the
        whole run's evidence would let it reason from material neither
        candidate cited, and an opinion resting on that is not about this pair.
        """
        seen: set[str] = set()
        items: list[Evidence] = []

        for evidence_id in [*left.evidence_ids, *right.evidence_ids]:
            if evidence_id in seen:
                continue
            seen.add(evidence_id)
            item = by_id.get(evidence_id)
            if item is not None:
                items.append(item)

        return items

    @staticmethod
    def _read(
        left: IdentityCandidate,
        right: IdentityCandidate,
        heuristic: Resolution,
        findings: list[AIFinding],
    ) -> SecondOpinion | None:
        """Turn the model's finding into an opinion, or refuse it.

        A finding whose text is not one of the verdict words is refused rather
        than guessed at: mapping free text onto a verdict is exactly the
        best-effort parsing this platform avoids, and a mis-mapped verdict here
        would be recorded as a considered second opinion.
        """
        for finding in findings:
            word = finding.finding.strip().strip(".").lower()
            if word not in _VERDICT_WORDS:
                continue

            return SecondOpinion(
                left=left.key,
                right=right.key,
                heuristic=heuristic,
                ai_verdict=Verdict(word),
                ai_confidence=finding.confidence,
                reasoning=finding.reasoning_summary,
                evidence_ids=tuple(finding.evidence_ids),
            )

        return None


def _leans_same(verdict: Verdict) -> bool:
    """Whether a verdict says these are one person.

    `uncertain` counts as not-same: the platform's whole posture is that an
    unresolved identity stays unresolved, so a model saying "uncertain" against
    a heuristic saying "same_person" is a real disagreement about whether to
    join two people, which is the failure §20 names.
    """
    return verdict in (Verdict.SAME_PERSON, Verdict.PROBABLY_SAME)
