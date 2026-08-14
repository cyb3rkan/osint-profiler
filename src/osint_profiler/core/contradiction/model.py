"""What a contradiction is, and what merely looks like one.

Most apparent contradictions in OSINT are not contradictions. Someone lived in
Elazığ and now lives in İstanbul; someone worked at one company and then
another; a profile says "student" and a newer one says "engineer". Reporting
those as conflicts would fill a report with noise and train the reader to
ignore the section — which is the real cost, because the genuine conflicts are
the ones worth acting on.

So this module separates four outcomes, and the separation is the whole design:

**Temporal succession.** Two claims that would conflict if simultaneous, but
whose evidence places them at different times. Not a contradiction: a life.

**Multi-valued attributes.** Things a person legitimately holds several of at
once — addresses, handles, languages, employers with a second job. A second
value is not a competing value.

**Unresolved.** Two claims that genuinely compete but where the evidence
cannot say which is right, or when either was true. This is the honest answer
far more often than a verdict is, and it is what the intelligence-gaps report
is built from.

**Contradiction.** Two claims about a single-valued attribute, overlapping in
time, both reasonably supported. Rare, and worth an operator's attention
precisely because it is rare.

One rule runs through all of it: **an explanation is an inference, not
evidence.** When the engine says "probably a relocation", that is reasoning
over observations, and it is recorded as such. It never becomes a fact the
graph can later cite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.timeline.model import TimePoint


class Cardinality(StrEnum):
    """How many values an attribute can truthfully hold at once.

    The single most load-bearing distinction here. Two employers is ordinary;
    two birth dates is not.
    """

    #: Only one value can be true at a time. Two overlapping values conflict.
    SINGLE = "single"
    #: Several values can be true simultaneously. A second value is not a
    #: competing claim.
    MULTIPLE = "multiple"
    #: One value at a time, but the value legitimately changes. Overlapping
    #: values conflict; sequential ones do not.
    SEQUENTIAL = "sequential"


class ConflictKind(StrEnum):
    """What the engine concluded about two competing claims."""

    #: Genuinely incompatible: single-valued, overlapping, both supported.
    CONTRADICTION = "contradiction"
    #: Would conflict, but the evidence places them at different times.
    SUCCESSION = "succession"
    #: An attribute that holds several values at once. Not a conflict.
    COEXISTENCE = "coexistence"
    #: Competing, but the evidence cannot settle it. The honest answer.
    UNRESOLVED = "unresolved"


class Severity(StrEnum):
    """How much an operator should care."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    #: Recorded for completeness; needs no attention.
    INFORMATIONAL = "informational"


#: How each attribute behaves. Getting one of these wrong is what produces
#: either a report full of noise or one that hides a real conflict.
ATTRIBUTE_CARDINALITY: dict[str, Cardinality] = {
    # People move, change jobs, and change schools. Each is one-at-a-time but
    # legitimately changes, so only overlapping claims conflict.
    "location": Cardinality.SEQUENTIAL,
    "employer": Cardinality.SEQUENTIAL,
    "education": Cardinality.SEQUENTIAL,
    "job_title": Cardinality.SEQUENTIAL,
    # Held several at once, routinely. A second value says nothing.
    "email": Cardinality.MULTIPLE,
    "username": Cardinality.MULTIPLE,
    "profile": Cardinality.MULTIPLE,
    "domain": Cardinality.MULTIPLE,
    "technology": Cardinality.MULTIPLE,
    "membership": Cardinality.MULTIPLE,
    # A person has one of each, and it does not change. Two competing values
    # mean the evidence is about two people, or one of them is wrong.
    "birth_year": Cardinality.SINGLE,
    "graduation_year": Cardinality.SINGLE,
    "full_name": Cardinality.SEQUENTIAL,
}

#: Attributes whose contradiction most likely means the evidence describes two
#: different people rather than one person with inconsistent records. Raised in
#: severity because a wrong merge is this platform's worst failure.
IDENTITY_CRITICAL: frozenset[str] = frozenset({"birth_year", "graduation_year"})


@dataclass(frozen=True, slots=True)
class Claim:
    """One assertion about an attribute of the subject.

    Deliberately minimal: the engine compares claims, and anything richer
    would tempt it into re-deriving support rather than reading it.
    """

    attribute: str
    value: str
    evidence_ids: list[str]
    #: How much the evidence behind this claim can be trusted, 0.0–1.0.
    confidence: float = 0.5
    #: When this was true, if anything established that.
    valid_from: TimePoint | None = None
    valid_to: TimePoint | None = None
    source_key: str = ""

    @property
    def is_dated(self) -> bool:
        """Whether anything places this claim in time."""
        return self.valid_from is not None or self.valid_to is not None

    @property
    def is_supported(self) -> bool:
        return bool(self.evidence_ids)

    def describe(self) -> str:
        when = ""
        if self.valid_from is not None:
            when = f" from {self.valid_from.describe()}"
            if self.valid_to is not None:
                when += f" to {self.valid_to.describe()}"
        elif self.valid_to is not None:
            when = f" until {self.valid_to.describe()}"
        return f"{self.display_attribute}={self.value}{when}"

    @property
    def display_attribute(self) -> str:
        """The attribute without the internal subject namespace.

        Claims are namespaced by subject so two people's attributes are never
        compared, but that namespace is an implementation detail — leaking a
        node id into a report would show an operator a string that means
        nothing to them.
        """
        _, _, name = self.attribute.rpartition("::")
        return name or self.attribute


@dataclass(slots=True)
class Conflict:
    """Two competing claims, and what the engine made of them.

    `explanation` is an inference. It reads like a conclusion and is not one:
    "probably a relocation" is reasoning over observations, and recording it
    as anything firmer would let a guess enter the graph as a finding.
    """

    attribute: str
    left: Claim
    right: Claim
    kind: ConflictKind
    severity: Severity
    #: Why the engine reached this, in a sentence an operator can read.
    explanation: str
    #: Every piece of evidence behind either claim, so the call is traceable.
    evidence_ids: list[str] = field(default_factory=list)
    #: How confident the engine is in its *classification*, not in either
    #: claim. Kept separate on purpose: being sure something is a succession
    #: is not the same as being sure either date is right.
    classification_confidence: float = 0.5

    @property
    def is_contradiction(self) -> bool:
        """Whether this needs an operator's attention as a real conflict."""
        return self.kind is ConflictKind.CONTRADICTION

    @property
    def needs_attention(self) -> bool:
        """Whether this belongs in a report's conflicts section.

        Unresolved cases belong there too: "we cannot tell" is a finding, and
        hiding it would make the intelligence look more settled than it is.
        """
        return self.kind in (ConflictKind.CONTRADICTION, ConflictKind.UNRESOLVED)

    @property
    def display_attribute(self) -> str:
        """The attribute as a reader should see it, without the namespace."""
        return self.left.display_attribute

    def describe(self) -> list[str]:
        """The full reasoning, for a report or an audit."""
        return [
            f"{self.display_attribute}: {self.kind.value} ({self.severity.value})",
            f"  {self.left.describe()}",
            f"  {self.right.describe()}",
            f"  {self.explanation}",
            "  [inference, not evidence]",
        ]


@dataclass(slots=True)
class ContradictionReport:
    """Everything the engine found across a set of claims."""

    conflicts: list[Conflict] = field(default_factory=list)

    @property
    def contradictions(self) -> list[Conflict]:
        return [c for c in self.conflicts if c.kind is ConflictKind.CONTRADICTION]

    @property
    def successions(self) -> list[Conflict]:
        return [c for c in self.conflicts if c.kind is ConflictKind.SUCCESSION]

    @property
    def unresolved(self) -> list[Conflict]:
        return [c for c in self.conflicts if c.kind is ConflictKind.UNRESOLVED]

    @property
    def coexistences(self) -> list[Conflict]:
        return [c for c in self.conflicts if c.kind is ConflictKind.COEXISTENCE]

    @property
    def needs_attention(self) -> list[Conflict]:
        """What an operator should actually look at."""
        return [c for c in self.conflicts if c.needs_attention]

    @property
    def is_consistent(self) -> bool:
        """Whether anything genuinely competes without resolution."""
        return not self.needs_attention

    def by_attribute(self) -> dict[str, list[Conflict]]:
        grouped: dict[str, list[Conflict]] = {}
        for conflict in self.conflicts:
            grouped.setdefault(conflict.attribute, []).append(conflict)
        return grouped


def cardinality_of(attribute: str) -> Cardinality:
    """Return how many values an attribute can hold at once.

    Unknown attributes are treated as SEQUENTIAL rather than SINGLE: assuming
    a new attribute is single-valued would manufacture contradictions out of
    ordinary change, and a false conflict costs more than a missed one here.
    """
    return ATTRIBUTE_CARDINALITY.get(attribute.strip().lower(), Cardinality.SEQUENTIAL)
