"""What a report does not know, stated as plainly as what it does.

A report that lists only findings reads as though the findings are the whole
picture. They never are. An operator handed twelve confident lines about a
subject's technical footprint will assume the employment section is empty
because nothing was there — not because nothing was looked for, or because two
sources disagreed and neither won.

That misreading is what this module exists to prevent. It names four distinct
ways intelligence can fail to be intelligence, and the distinction between them
is the whole value:

**Unknown.** Nothing was found. The honest zero. Worth stating because the
absence is itself actionable: it tells an operator where to look next, and it
tells a reader not to infer anything from the silence.

**Weak.** Something was found, but one low-reliability source said it once. It
is in the graph and it should not be relied on. This is the most dangerous
category to leave unmarked, because a weak finding and a corroborated one look
identical in a report that does not separate them.

**Conflicting.** Sources disagree and the disagreement is real — the
contradiction engine already made that call, and this module reads its verdict
rather than re-deriving it.

**Unverified.** Supported well enough, but nothing independent confirmed it.
Distinct from weak: a single high-reliability source is not weak, it is
unconfirmed, and conflating the two would either overstate the first or
understate the second.

One rule governs the whole module: **a gap is an observation about the
investigation, never a claim about the subject.** "No employer found" says
something about our collection, not about the person's employment. Every string
this module produces is phrased to keep that distinction visible, because a
reader who loses it starts treating absence as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.models import SourceReliability


class GapKind(StrEnum):
    """Why a piece of intelligence cannot be relied on.

    Ordered by how much an operator can act on it: an unknown is a place to
    look, a conflict is a question to settle, and the two middle states are
    findings that need shoring up before anyone builds on them.
    """

    #: Nothing was found at all.
    UNKNOWN = "unknown"
    #: Found, but thinly supported — one weak source, or very low confidence.
    WEAK = "weak"
    #: Sources genuinely disagree, per the contradiction engine.
    CONFLICTING = "conflicting"
    #: Adequately supported, but nothing independent confirmed it.
    UNVERIFIED = "unverified"


class GapPriority(StrEnum):
    """How much closing this gap would change the picture.

    Priority is about the gap's effect on the *investigation*, not about how
    interesting the missing fact is. A missing identity anchor matters more
    than a missing hobby regardless of which is more curious.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True, slots=True)
class IntelligenceArea:
    """One category of intelligence the platform knows how to look for.

    Areas are declared rather than derived from what was found, which is the
    only way an unknown can exist at all: a category nobody declared cannot be
    reported as missing, because nothing would know it was expected.
    """

    name: str
    #: Graph relations that would populate this area, by their stored name.
    relations: frozenset[str]
    #: How much this area's absence matters to the investigation overall.
    priority: GapPriority = GapPriority.MEDIUM
    #: What an operator could do about it, in one line.
    suggestion: str = ""


@dataclass(slots=True)
class Gap:
    """One thing the investigation cannot currently support.

    Carries the evidence behind whatever *was* found, so a weak or unverified
    gap can be inspected rather than merely believed. An unknown cites nothing
    because there is nothing to cite — that emptiness is the finding.
    """

    area: str
    kind: GapKind
    priority: GapPriority
    #: What is missing or shaky, phrased as a statement about the
    #: investigation rather than about the subject.
    detail: str
    #: What would close it. Empty when nothing obvious would.
    suggestion: str = ""
    #: The value in question, when there is one. Unknowns have none.
    value: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    #: Confidence in the underlying claim, where one exists. Not confidence in
    #: the gap itself — a gap is an observation, and observations are certain.
    confidence: float = 0.0

    @property
    def is_actionable(self) -> bool:
        """Whether an operator has something concrete to do about this."""
        return bool(self.suggestion)

    def describe(self) -> str:
        where = f" ({self.value})" if self.value else ""
        return f"{self.area}{where}: {self.detail}"


@dataclass(slots=True)
class GapReport:
    """Everything the investigation cannot currently support.

    The counts matter as much as the list. An investigation with forty findings
    and thirty gaps is a different object from one with forty findings and two,
    and a report that shows only the findings makes them look the same.
    """

    gaps: list[Gap] = field(default_factory=list)
    #: Areas that came back adequately supported. Kept so coverage can be
    #: stated as a fraction rather than as an unanchored count of problems.
    covered_areas: list[str] = field(default_factory=list)

    def of_kind(self, kind: GapKind) -> list[Gap]:
        return [g for g in self.gaps if g.kind is kind]

    @property
    def unknown(self) -> list[Gap]:
        return self.of_kind(GapKind.UNKNOWN)

    @property
    def weak(self) -> list[Gap]:
        return self.of_kind(GapKind.WEAK)

    @property
    def conflicting(self) -> list[Gap]:
        return self.of_kind(GapKind.CONFLICTING)

    @property
    def unverified(self) -> list[Gap]:
        return self.of_kind(GapKind.UNVERIFIED)

    @property
    def high_priority(self) -> list[Gap]:
        return [g for g in self.gaps if g.priority is GapPriority.HIGH]

    @property
    def actionable(self) -> list[Gap]:
        """Gaps an operator could actually do something about."""
        return [g for g in self.gaps if g.is_actionable]

    @property
    def coverage(self) -> float:
        """Fraction of expected areas that came back adequately supported.

        Deliberately counts areas rather than findings: fifty repositories from
        one collector is breadth in one area, not coverage of the picture, and
        a metric that rewarded volume would make a narrow investigation look
        thorough.
        """
        areas = len(self.covered_areas) + len({g.area for g in self.unknown})
        if areas == 0:
            return 0.0
        return round(len(self.covered_areas) / areas, 3)

    def by_area(self) -> dict[str, list[Gap]]:
        grouped: dict[str, list[Gap]] = {}
        for gap in self.gaps:
            grouped.setdefault(gap.area, []).append(gap)
        return grouped

    def __len__(self) -> int:
        return len(self.gaps)


#: Reliability levels that cannot on their own carry a finding. A search
#: snippet or a random repost is a lead, not support, and a claim resting on
#: one is weak however confidently it was phrased.
WEAK_RELIABILITY: frozenset[SourceReliability] = frozenset({SourceReliability.LOW})

#: Below this, a claim is weak regardless of where it came from. Set at the
#: graph's own default for a single uncorroborated observation, so anything
#: that never gained support from a second source lands here.
WEAK_CONFIDENCE = 0.5

#: At or above this, a single-source claim is unverified rather than weak: the
#: support is real, it simply stands alone.
SOLID_CONFIDENCE = 0.7
