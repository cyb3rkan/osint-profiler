"""Bringing the analysts' output together, without asking a model to do it.

§42 permits combining several agents' output and warns against the thing that
usually happens instead: adding model calls so the system looks multi-agent.
This module is the answer to that warning — the combining work is structural,
so it costs nothing.

What the five reports already carry is enough. Each names what it produced,
what it skipped, and what it spent, in the same shape. Merging them means
grouping claims by the evidence they cite, marking the ones the critic
faulted, and stating in one place how much of the run was actually analyzed.
None of that is a judgement, and a model asked to do it would be paraphrasing
a data structure at a per-token cost.

Three things the synthesis does that no single analyst can.

**It shows where analysts agree.** Two claims resting on the same evidence,
produced by different passes, corroborate each other in a way neither report
can see alone — the evidence analyst does not know what the timeline analyst
read. Agreement is computed from citations rather than from text, because two
sentences agreeing in wording is not the same as two readings resting on the
same source.

**It puts the critic's findings against the claims they fault.** A defect list
and a claim list in separate places leaves the reader to join them. Joined
here, an unsupported claim arrives already marked.

**It states coverage honestly, once.** Each report knows what it skipped;
only this one knows the total. A run that analyzed forty of four hundred
observations, compared sixty of a hundred and ninety pairs, and read no
conflicts because the budget ran out is a thin result — and a reader who sees
only the findings will read it as a complete one.

What it deliberately does not do is rank, score, or decide. The claims carry
the confidences their producers gave them, the critic's marks stay marks, and
nothing here promotes an inference to a finding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.analysts.critic import CriticReport, Critique
from osint_profiler.core.analysts.evidence import AnalysisReport
from osint_profiler.core.analysts.identity import IdentityReport
from osint_profiler.core.analysts.planner import PlanningReport
from osint_profiler.core.analysts.timeline import TimelineAnalysisReport
from osint_profiler.core.models import Inference


@dataclass(frozen=True, slots=True)
class Claim:
    """One inference, with everything the run later learned about it."""

    inference: Inference
    #: Which analyst produced it, for a reader deciding how to weigh it.
    source: str
    #: Critic findings against this claim. Present rather than applied: the
    #: claim is not removed or downgraded, it is marked.
    defects: tuple[Critique, ...] = ()
    #: Other claims resting on at least one of the same evidence items.
    corroborated_by: tuple[str, ...] = ()

    @property
    def is_faulted(self) -> bool:
        return bool(self.defects)

    @property
    def is_corroborated(self) -> bool:
        return bool(self.corroborated_by)

    def describe(self) -> str:
        """One line an operator can read."""
        marks: list[str] = []
        if self.defects:
            marks.append(", ".join(d.defect.value for d in self.defects))
        if self.corroborated_by:
            marks.append(f"corroborated by {len(self.corroborated_by)}")

        suffix = f" [{'; '.join(marks)}]" if marks else ""
        return f"({self.source}) {self.inference.claim}{suffix}"


@dataclass(frozen=True, slots=True)
class Coverage:
    """How much of the run was actually analyzed.

    Kept separate from the claims because it is the number that decides how to
    read them. A thin analysis and a thorough one produce the same shape of
    output, and only this tells them apart.
    """

    evidence_analyzed: int = 0
    evidence_skipped: int = 0
    pairs_compared: int = 0
    pairs_skipped: int = 0
    conflicts_examined: int = 0
    conflicts_skipped: int = 0
    claims_reviewed: int = 0
    claims_unreviewed: int = 0

    @property
    def anything_skipped(self) -> bool:
        return bool(
            self.evidence_skipped
            or self.pairs_skipped
            or self.conflicts_skipped
            or self.claims_unreviewed
        )

    def describe(self) -> str:
        """What was and was not looked at, in one line."""
        if not self.anything_skipped:
            return "everything collected was analyzed"

        gaps: list[str] = []
        if self.evidence_skipped:
            gaps.append(f"{self.evidence_skipped} observation(s)")
        if self.pairs_skipped:
            gaps.append(f"{self.pairs_skipped} identity pair(s)")
        if self.conflicts_skipped:
            gaps.append(f"{self.conflicts_skipped} conflict(s)")
        if self.claims_unreviewed:
            gaps.append(f"{self.claims_unreviewed} claim(s) unreviewed")

        return "not analyzed: " + ", ".join(gaps)


@dataclass(slots=True)
class Synthesis:
    """Everything the analysts concluded, joined."""

    claims: list[Claim] = field(default_factory=list)
    coverage: Coverage = field(default_factory=Coverage)
    #: Identity pairs where the resolver and a model disagreed. Carried
    #: separately because they are not claims — they are questions.
    disagreements: list[str] = field(default_factory=list)
    #: Public sources the planner suggested reading next.
    next_sources: list[str] = field(default_factory=list)
    #: Analysts that could not run, with the reason each gave.
    unavailable: list[str] = field(default_factory=list)

    tokens: int = 0
    cost: float = 0.0

    @property
    def faulted(self) -> list[Claim]:
        """Claims the critic found a defect in."""
        return [c for c in self.claims if c.is_faulted]

    @property
    def sound(self) -> list[Claim]:
        """Claims that survived review."""
        return [c for c in self.claims if not c.is_faulted]

    @property
    def corroborated(self) -> list[Claim]:
        """Claims another analyst's reading rests on the same evidence as."""
        return [c for c in self.claims if c.is_corroborated]

    def describe(self) -> str:
        """The summary line an operator reads first."""
        if not (
            self.claims or self.unavailable or self.disagreements or self.next_sources
        ):
            return "no analysis was produced"

        if not self.claims and not self.disagreements and self.unavailable:
            # Nothing was produced and the reason is known. Saying so beats a
            # bare "0 claim(s)", which reads like a model looked and found
            # nothing — §16's distinction exactly.
            return f"no analysis ran — {len(self.unavailable)} analyst(s) unavailable"

        parts = [f"{len(self.claims)} claim(s)"]
        if self.faulted:
            parts.append(f"{len(self.faulted)} faulted")
        if self.corroborated:
            parts.append(f"{len(self.corroborated)} corroborated")
        if self.disagreements:
            parts.append(f"{len(self.disagreements)} identity disagreement(s)")

        line = ", ".join(parts)

        if self.coverage.anything_skipped:
            # Appended rather than left to a separate line: a reader who sees
            # only the counts will take a thin analysis for a complete one.
            line += f" — {self.coverage.describe()}"

        if self.unavailable:
            line += f" ({len(self.unavailable)} analyst(s) unavailable)"

        return line


def synthesise(
    *,
    evidence: AnalysisReport | None = None,
    identity: IdentityReport | None = None,
    timeline: TimelineAnalysisReport | None = None,
    planning: PlanningReport | None = None,
    critic: CriticReport | None = None,
) -> Synthesis:
    """Join what the analysts produced. No model call, by design (§42).

    Every argument is optional because every analyst is: a run with no
    provider configured still synthesises — it just has less to join, and the
    absences are recorded rather than leaving the reader to infer them.
    """
    synthesis = Synthesis()

    defects_by_id: dict[str, list[Critique]] = {}
    if critic is not None:
        for critique in critic.critiques:
            defects_by_id.setdefault(critique.inference_id, []).append(critique)

    collected: list[tuple[Inference, str]] = []

    if evidence is not None:
        collected.extend((i, "evidence") for i in evidence.inferences)
        synthesis.coverage = _with_evidence(synthesis.coverage, evidence)
        _note_absence(synthesis, "evidence analysis", evidence.unavailable_reason)
        synthesis.tokens += evidence.tokens
        synthesis.cost += evidence.cost

    if timeline is not None:
        collected.extend((i, "timeline") for i in timeline.inferences)
        synthesis.coverage = _with_timeline(synthesis.coverage, timeline)
        if timeline.failed:
            _note_absence(synthesis, "timeline analysis", timeline.failed[0])
        synthesis.tokens += timeline.tokens
        synthesis.cost += timeline.cost

    if planning is not None:
        collected.extend((i, "planner") for i in planning.as_inferences())
        synthesis.next_sources = [s.describe() for s in planning.suggestions]
        _note_absence(synthesis, "planning", planning.unavailable_reason)
        synthesis.tokens += planning.tokens
        synthesis.cost += planning.cost

    if identity is not None:
        synthesis.disagreements = [o.describe() for o in identity.disagreements]
        synthesis.coverage = _with_identity(synthesis.coverage, identity)
        if identity.failed and not identity.opinions:
            _note_absence(synthesis, "identity comparison", identity.failed[0])
        synthesis.tokens += identity.tokens
        synthesis.cost += identity.cost

    if critic is not None:
        synthesis.coverage = _with_critic(synthesis.coverage, critic)
        _note_absence(synthesis, "critic support check", critic.model_unavailable)
        synthesis.tokens += critic.tokens
        synthesis.cost += critic.cost

    synthesis.claims = _join(collected, defects_by_id)
    return synthesis


def _join(
    collected: list[tuple[Inference, str]],
    defects_by_id: dict[str, list[Critique]],
) -> list[Claim]:
    """Build the claims, marking defects and cross-analyst corroboration.

    Corroboration is computed from shared evidence rather than from similar
    wording. Two analysts phrasing the same reading differently still rest on
    the same source, and two claims worded alike may rest on nothing in
    common — the citation is the fact, the sentence is the presentation.
    """
    by_evidence: dict[str, list[str]] = {}
    for inference, _ in collected:
        for evidence_id in inference.evidence_ids:
            by_evidence.setdefault(evidence_id, []).append(inference.id)

    claims: list[Claim] = []

    for inference, source in collected:
        peers: set[str] = set()
        for evidence_id in inference.evidence_ids:
            peers.update(by_evidence.get(evidence_id, ()))
        peers.discard(inference.id)

        claims.append(
            Claim(
                inference=inference,
                source=source,
                defects=tuple(defects_by_id.get(inference.id, ())),
                corroborated_by=tuple(sorted(peers)),
            )
        )

    return claims


def _note_absence(synthesis: Synthesis, label: str, reason: str) -> None:
    """Record that one analyst could not run, and why."""
    if reason:
        synthesis.unavailable.append(f"{label}: {reason}")


def _with_evidence(coverage: Coverage, report: AnalysisReport) -> Coverage:
    return Coverage(
        evidence_analyzed=report.analyzed,
        evidence_skipped=report.unanalyzed,
        pairs_compared=coverage.pairs_compared,
        pairs_skipped=coverage.pairs_skipped,
        conflicts_examined=coverage.conflicts_examined,
        conflicts_skipped=coverage.conflicts_skipped,
        claims_reviewed=coverage.claims_reviewed,
        claims_unreviewed=coverage.claims_unreviewed,
    )


def _with_identity(coverage: Coverage, report: IdentityReport) -> Coverage:
    return Coverage(
        evidence_analyzed=coverage.evidence_analyzed,
        evidence_skipped=coverage.evidence_skipped,
        pairs_compared=len(report.opinions),
        pairs_skipped=report.not_compared,
        conflicts_examined=coverage.conflicts_examined,
        conflicts_skipped=coverage.conflicts_skipped,
        claims_reviewed=coverage.claims_reviewed,
        claims_unreviewed=coverage.claims_unreviewed,
    )


def _with_timeline(coverage: Coverage, report: TimelineAnalysisReport) -> Coverage:
    return Coverage(
        evidence_analyzed=coverage.evidence_analyzed,
        evidence_skipped=coverage.evidence_skipped,
        pairs_compared=coverage.pairs_compared,
        pairs_skipped=coverage.pairs_skipped,
        conflicts_examined=len(report.readings),
        conflicts_skipped=report.not_examined,
        claims_reviewed=coverage.claims_reviewed,
        claims_unreviewed=coverage.claims_unreviewed,
    )


def _with_critic(coverage: Coverage, report: CriticReport) -> Coverage:
    return Coverage(
        evidence_analyzed=coverage.evidence_analyzed,
        evidence_skipped=coverage.evidence_skipped,
        pairs_compared=coverage.pairs_compared,
        pairs_skipped=coverage.pairs_skipped,
        conflicts_examined=coverage.conflicts_examined,
        conflicts_skipped=coverage.conflicts_skipped,
        claims_reviewed=report.passed + len(report.critiques),
        claims_unreviewed=report.not_reviewed,
    )
