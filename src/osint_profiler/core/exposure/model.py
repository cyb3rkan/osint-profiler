"""What an exposure score is, and what it deliberately is not.

§45 asks for a score. The design question is what it measures, and there are
two candidate answers that look similar and are not.

The wrong one is "how attackable is this person". That produces a target
assessment — a ranked list of people with a number saying who is easiest to
get to — and the platform would have written the first half of an attack plan.
Nothing about the prompt's purpose survives that reading: §9 forbids the
techniques, and a score that ranks victims makes the tool useful for the thing
the techniques were forbidden to do.

The right one is **how much of this person is findable from public sources**.
That is a fact about the open web, not a judgement about the subject. It is
also the thing a person can act on: a finding says "your employer, your city
and your real name are all readable from one handle", and the remedy is theirs
to choose. §45 is a self-assessment instrument, and every design decision below
follows from that.

Concretely:

**The score describes discoverability, not vulnerability.** It counts what was
found and how firmly the pieces connect. It never estimates how likely an
attack is to succeed, never ranks people against each other, and never names
a technique.

**Nothing is scored that was not observed.** Each dimension cites the evidence
behind it. A dimension with no evidence scores zero and says so, rather than
being estimated from what similar people usually expose — an inferred exposure
is a guess about a person, which is what §16 exists to prevent.

**Absence is reported as absence.** A run that collected little produces a low
score, and a low score means "this run found little", not "this person is
safe". The two are indistinguishable in the number, so the report carries the
coverage alongside it and refuses to be read without it.

**No sensitive dimension exists.** There is no score for religion, health,
sexuality, politics, ethnicity or family circumstances (§15). Not weighted
low — absent. A dimension that exists can be populated by a later change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Dimension(StrEnum):
    """What kind of exposure a finding describes.

    Each names a category of thing that was found in public, phrased as what
    is discoverable rather than as what it would let someone do. `IDENTITY`
    is "your real name is readable", not "your name enables impersonation".

    The list is deliberately short and deliberately mundane. Every entry is
    something a person can look at and decide about; none of them is a
    sensitive attribute under §15, and none of them describes a technique.
    """

    #: A real name is readable from public sources.
    IDENTITY = "identity"
    #: One handle is reused across platforms, tying accounts together.
    HANDLE_REUSE = "handle_reuse"
    #: An employer or school is stated publicly.
    AFFILIATION = "affiliation"
    #: A place is stated publicly. Coarse by construction (§14).
    LOCATION = "location"
    #: Work — repositories, packages, documents — is attributable.
    WORK = "work"
    #: A contactable surface exists: a personal domain, a website.
    PRESENCE = "presence"


class Level(StrEnum):
    """How much of a dimension is findable.

    Bands rather than a bare number, because the number's precision is not
    real: it comes from what one run happened to collect. A band says what it
    can support.
    """

    NONE = "none"
    LIMITED = "limited"
    MODERATE = "moderate"
    BROAD = "broad"


#: Score at or above which each band starts. Read in descending order.
LEVEL_THRESHOLDS: tuple[tuple[float, Level], ...] = (
    (0.66, Level.BROAD),
    (0.33, Level.MODERATE),
    (0.01, Level.LIMITED),
    (0.0, Level.NONE),
)


def level_for(score: float) -> Level:
    """The band a score falls in."""
    for threshold, level in LEVEL_THRESHOLDS:
        if score >= threshold:
            return level
    return Level.NONE


@dataclass(frozen=True, slots=True)
class DimensionScore:
    """What one dimension found, and what backs it.

    `evidence_ids` is not decoration. A dimension that cannot cite anything
    scored zero on nothing, and the difference between "we looked and found
    none" and "we never looked" is the difference between a finding and a gap.
    """

    dimension: Dimension
    score: float
    #: What was actually found, in a line the subject can read.
    finding: str
    evidence_ids: tuple[str, ...] = ()

    @property
    def level(self) -> Level:
        return level_for(self.score)

    @property
    def is_supported(self) -> bool:
        """Whether anything observed backs this."""
        return bool(self.evidence_ids)

    def describe(self) -> str:
        return f"{self.dimension.value}: {self.level.value} — {self.finding}"


@dataclass(slots=True)
class ExposureReport:
    """Everything one run can say about what is publicly findable.

    The overall score is an average of the dimensions that were scored, not of
    all of them. Averaging in a dimension nothing looked at would let a thin
    run report itself as a reassuring low number, which is the single most
    misleading thing this report could do.
    """

    dimensions: list[DimensionScore] = field(default_factory=list)
    #: Dimensions no collector in this run could speak to. Named, because a
    #: reader must not take their absence for a zero.
    unexamined: list[Dimension] = field(default_factory=list)
    #: How much evidence the score rests on.
    evidence_count: int = 0

    @property
    def scored(self) -> list[DimensionScore]:
        """Dimensions with observed evidence behind them."""
        return [item for item in self.dimensions if item.is_supported]

    @property
    def score(self) -> float:
        """The overall exposure score, 0.0–1.0.

        Zero when nothing was examined — and `is_conclusive` is what tells a
        reader whether that zero means anything.
        """
        supported = self.scored
        if not supported:
            return 0.0
        return round(sum(item.score for item in supported) / len(supported), 3)

    @property
    def level(self) -> Level:
        return level_for(self.score)

    @property
    def is_conclusive(self) -> bool:
        """Whether the score rests on enough to be read as one.

        A run that examined one dimension out of six produced a number, not a
        picture. Reporting that distinction is the whole reason this property
        exists — the score alone cannot carry it.
        """
        return len(self.scored) >= len(Dimension) // 2

    def describe(self) -> str:
        """The line an operator reads first."""
        if not self.scored:
            return "nothing was found to score; this run collected too little"

        line = (
            f"exposure {self.level.value} ({self.score:.2f}) "
            f"from {len(self.scored)} of {len(Dimension)} dimension(s)"
        )

        if not self.is_conclusive:
            # Appended rather than left to a separate line. A partial score
            # read as a whole one is this report's worst failure mode: a low
            # number would tell someone they are fine when the run simply did
            # not look.
            line += " — too little was examined to read this as a full picture"

        return line

    def caveat(self) -> str:
        """What the score cannot tell the reader, stated plainly.

        Carried on the report rather than left to the CLI, so every surface
        that prints a score has the sentence that keeps it honest.
        """
        return (
            "This measures what one run found in public sources, not how "
            "vulnerable anyone is. A low score means this run found little, "
            "which is not the same as nothing being there."
        )
