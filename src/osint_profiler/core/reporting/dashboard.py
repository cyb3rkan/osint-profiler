"""Everything one investigation can say about itself, gathered once (§47).

§47 asks for a dashboard. The temptation in a dashboard is to write it entirely
in the CLI — the data is already reachable from the store, the panels are just
Rich calls, and a single file would be shorter than this one plus a renderer.

§3 forbids that, and not on style grounds. A dashboard is where an operator
forms their impression of the whole investigation, which makes the decisions
about *what counts* — is this identity established? is this run's picture
complete? — the most consequential in the platform. Those decisions living in
`cli/` would mean the eventual web surface (§59 asks for exactly this view)
either reimplements them or contradicts them. So the assembly happens here and
the CLI renders what it is handed.

Two properties are load-bearing enough to state up front:

**Nothing here is computed twice.** Every number is read from the engine that
already owns it — §45 scores exposure, §25 derives gaps, §24 finds conflicts,
§21 summarises the graph. A dashboard that recomputed any of them could
disagree with the command that reports it, and an operator who sees two
different conflict counts has no way to know which one to believe.

**Coverage travels with every number.** This is the same discipline §45's
report enforces on its score, applied to the whole view: an investigation that
collected little produces small, calm-looking counts, and those are
indistinguishable from a thorough run that found little. The dashboard carries
what the run actually did — its stop reason, its unexamined areas — beside the
totals, so the reassuring reading is never available on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.contradiction.model import ContradictionReport
from osint_profiler.core.exposure.implications import ImplicationReport
from osint_profiler.core.exposure.model import ExposureReport
from osint_profiler.core.gaps.model import GapReport
from osint_profiler.core.graph.service import GraphSummary
from osint_profiler.core.models import Investigation, InvestigationStatus
from osint_profiler.core.timeline.model import Timeline


@dataclass(frozen=True, slots=True)
class EvidenceBreakdown:
    """How firmly the investigation's observations are held.

    Split by verification state rather than counted as a total, because a
    total answers "how much did we collect" and an operator needs "how much of
    it can be relied on". Those diverge sharply in a run that reached many
    sources and corroborated none of them.
    """

    total: int = 0
    verified: int = 0
    unverified: int = 0
    #: Observations something else in the investigation disagrees with.
    conflicting: int = 0
    #: Held, but too thinly to build on.
    weak: int = 0

    @property
    def verified_fraction(self) -> float:
        """Share of evidence that something independent supported.

        The number worth leading with when judging a run: a hundred
        observations nothing corroborated is a smaller result than twenty that
        several sources agreed on, and a bare total cannot show that.
        """
        if not self.total:
            return 0.0
        return round(self.verified / self.total, 3)


@dataclass(frozen=True, slots=True)
class IdentityStanding:
    """Whether the investigation established who it is about.

    §47's example prints "Identity Confidence 94 / 100" as a bare number. That
    number is the single most dangerous one in this view: everything else in
    the dashboard is *about* whoever the identity resolved to, so a confident
    number over a wrong resolution makes every other panel wrong at once —
    which §20 names a critical quality failure.

    So the standing carries the lifecycle state that produced it. `confidence`
    is meaningless without knowing whether the gate ever opened, and pairing
    them means the number cannot be read alone.
    """

    status: InvestigationStatus
    #: How firmly the subject's own node is held, 0.0–1.0. Zero when no person
    #: node exists — which is a different fact from low confidence.
    confidence: float = 0.0
    #: Whether a person node exists at all.
    is_resolved: bool = False
    #: Distinct candidate people in the graph. More than one is the shape of
    #: an unresolved identity, and it must be visible rather than averaged.
    candidates: int = 0

    @property
    def is_confirmed(self) -> bool:
        """Whether the pipeline actually confirmed an identity.

        Reads the lifecycle rather than the number: a high confidence on a run
        that never reached IDENTITY_CONFIRMED means one source was sure of
        itself, not that the platform agreed.
        """
        return self.status not in (
            InvestigationStatus.CREATED,
            InvestigationStatus.SEED_RESOLUTION,
            InvestigationStatus.INSUFFICIENT_SEED,
            InvestigationStatus.AMBIGUOUS_IDENTITY,
        )

    @property
    def is_ambiguous(self) -> bool:
        """Whether more than one person is in play."""
        return self.candidates > 1


@dataclass(slots=True)
class Dashboard:
    """One investigation, as an operator needs to see it.

    Assembled rather than computed: each field comes from the engine that owns
    that question, so this view and the command that reports it in detail can
    never disagree.
    """

    investigation: Investigation
    identity: IdentityStanding
    evidence: EvidenceBreakdown
    graph: GraphSummary
    gaps: GapReport
    contradictions: ContradictionReport
    exposure: ExposureReport
    implications: ImplicationReport
    timeline: Timeline
    #: Collectors that produced nothing in this investigation. Named because a
    #: source nobody ran and a source that found nothing are the same shape in
    #: every count above.
    silent_collectors: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        """Whether the investigation ran to the end of its pipeline."""
        return self.investigation.status is InvestigationStatus.COMPLETED

    @property
    def is_thin(self) -> bool:
        """Whether this view rests on too little to read as a picture.

        The property the whole dashboard is built around. A thin run's panels
        look identical to a thorough run's — small counts, few conflicts, a low
        exposure score — and every one of those reads as reassurance. It is
        not: it is the shape of not having looked.
        """
        return not self.exposure.is_conclusive or self.evidence.total == 0

    @property
    def needs_attention(self) -> int:
        """Findings an operator should look at before trusting the rest."""
        return len(self.contradictions.needs_attention) + len(
            self.gaps.high_priority
        )

    def caveat(self) -> str:
        """What this view cannot tell the reader.

        Present on the dashboard rather than only in the CLI so every surface
        rendering it — including §59's web view — carries the same sentence.
        """
        if self.evidence.total == 0:
            return (
                "This investigation has collected nothing. Every count below "
                "is zero because nothing ran, not because nothing is there."
            )
        if not self.is_complete:
            return (
                "This investigation has not finished. Its findings are real "
                "but partial, and the gaps are gaps in the collection rather "
                "than facts about the subject."
            )
        if self.is_thin:
            return (
                "This run examined too little to read as a full picture. Low "
                "counts here mean it found little, not that little is there."
            )
        return (
            "Everything here describes what public sources said, not what is "
            "true. Confidence is corroboration, never certainty."
        )
