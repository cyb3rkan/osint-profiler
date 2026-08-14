"""Deciding whether two competing claims actually conflict.

The engine's job is mostly to say "no". Two values for an attribute is the
normal state of an investigation, and the useful output is the small subset
that genuinely competes.

The decision runs in a fixed order, cheapest and most conclusive first:

1. **Same value?** Then there is nothing to resolve.
2. **Multi-valued attribute?** Then two values coexist. An email and another
   email are both true.
3. **Do the time windows overlap?** If the evidence places them in different
   periods, this is succession — someone moved, changed jobs, graduated.
4. **Is either claim unsupported or undated?** Then the honest answer is
   unresolved. Declaring a contradiction on evidence that cannot say when
   something was true is inventing a conflict out of a gap.
5. **Otherwise** it is a contradiction, and its severity depends on how well
   each side is supported and how much the attribute matters to identity.

The temporal step is the one that does the most work, and it is deliberately
generous: claims are treated as sequential when the evidence *permits* that
reading, not only when it proves it. The alternative — demanding proof of
succession before accepting one — would report every career move as a conflict.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from osint_profiler.core.contradiction.model import (
    IDENTITY_CRITICAL,
    Cardinality,
    Claim,
    Conflict,
    ConflictKind,
    ContradictionReport,
    Severity,
    cardinality_of,
)
from osint_profiler.core.timeline.model import (
    PRECISION_WINDOW_DAYS,
    TimePoint,
    TimePrecision,
)

#: Confidence below which a claim is too weak to contradict anything. A
#: low-reliability observation disagreeing with a strong one is a weak source,
#: not a conflict in the record.
WEAK_CLAIM_CONFIDENCE = 0.35

#: How close two claims' confidences must be before a contradiction counts as
#: genuinely unsettled. When one side is much better supported, the conflict
#: is really a weak source and is reported as lower severity.
BALANCED_CONFIDENCE_GAP = 0.25


class ContradictionEngine:
    """Classifies competing claims as conflicts, successions or coexistence."""

    def __init__(
        self,
        *,
        weak_confidence: float = WEAK_CLAIM_CONFIDENCE,
        balanced_gap: float = BALANCED_CONFIDENCE_GAP,
    ) -> None:
        self.weak_confidence = weak_confidence
        self.balanced_gap = balanced_gap

    def analyse(self, claims: list[Claim]) -> ContradictionReport:
        """Compare every pair of claims about the same attribute."""
        report = ContradictionReport()

        by_attribute: dict[str, list[Claim]] = defaultdict(list)
        for claim in claims:
            by_attribute[claim.attribute.strip().lower()].append(claim)

        for attribute, group in by_attribute.items():
            for left, right in combinations(group, 2):
                conflict = self.compare(left, right, attribute=attribute)
                if conflict is not None:
                    report.conflicts.append(conflict)

        return report

    def compare(
        self, left: Claim, right: Claim, *, attribute: str | None = None
    ) -> Conflict | None:
        """Classify one pair of claims, or return None if they agree.

        Returns None rather than a zero-severity conflict for identical
        values: agreement is not a finding, and recording it would bury the
        disagreements in a list of non-events.
        """
        name = (attribute or left.attribute).strip().lower()
        # The namespace keeps two people's claims apart; it means nothing to a
        # reader, so explanations use the bare attribute.
        shown = left.display_attribute

        if _same_value(left, right):
            return None

        # Cardinality is a property of the attribute, not of whose it is, so
        # it is looked up on the bare name. Using the namespaced one would put
        # every attribute in the unknown branch and lose the multi-valued ones
        # entirely — two email addresses would read as a disagreement.
        cardinality = cardinality_of(shown)
        evidence = sorted({*left.evidence_ids, *right.evidence_ids})

        if cardinality is Cardinality.MULTIPLE:
            return Conflict(
                attribute=name,
                left=left,
                right=right,
                kind=ConflictKind.COEXISTENCE,
                severity=Severity.INFORMATIONAL,
                explanation=(
                    f"a person holds several values for {shown} at once; "
                    "a second value is not a competing claim"
                ),
                evidence_ids=evidence,
                classification_confidence=0.95,
            )

        separation = self._temporal_separation(left, right)
        if separation is not None:
            return Conflict(
                attribute=name,
                left=left,
                right=right,
                kind=ConflictKind.SUCCESSION,
                severity=Severity.INFORMATIONAL,
                explanation=separation.explanation,
                evidence_ids=evidence,
                classification_confidence=separation.confidence,
            )

        unresolved = self._why_unresolved(left, right, shown)
        if unresolved is not None:
            return Conflict(
                attribute=name,
                left=left,
                right=right,
                kind=ConflictKind.UNRESOLVED,
                severity=Severity.MEDIUM,
                explanation=unresolved,
                evidence_ids=evidence,
                classification_confidence=0.6,
            )

        return Conflict(
            attribute=name,
            left=left,
            right=right,
            kind=ConflictKind.CONTRADICTION,
            severity=self._severity(left, right, shown),
            explanation=(
                f"both claims about {shown} are supported and overlap in time, "
                "so they cannot both describe the subject"
            ),
            evidence_ids=evidence,
            classification_confidence=0.8,
        )

    # -- temporal ----------------------------------------------------------

    def _temporal_separation(
        self, left: Claim, right: Claim
    ) -> _Separation | None:
        """Decide whether time explains the disagreement.

        Generous by design: succession is accepted when the evidence permits
        it, not only when it proves it. Demanding proof would report every
        relocation and every career move as a conflict.
        """
        if not (left.is_dated and right.is_dated):
            return None

        earlier, later = _in_order(left, right)

        # The clean case: one claim ends before the other begins.
        if (
            earlier.valid_to is not None
            and later.valid_from is not None
            and _ends_before(earlier.valid_to, later.valid_from)
        ):
            return _Separation(
                explanation=(
                    f"{earlier.value!r} ended before {later.value!r} began; "
                    "this is a change over time, not a conflict"
                ),
                confidence=0.9,
            )

        # Both open-ended but starting at clearly different times: the later
        # claim most likely superseded the earlier one. Weaker, so the
        # explanation says so.
        if (
            earlier.valid_from is not None
            and later.valid_from is not None
            and earlier.valid_to is None
            and later.valid_to is None
            and _ends_before(earlier.valid_from, later.valid_from)
        ):
            return _Separation(
                explanation=(
                    f"{later.value!r} is dated later than {earlier.value!r}; "
                    "most likely a change over time, though neither claim "
                    "states when it ended"
                ),
                confidence=0.6,
            )

        return None

    def _why_unresolved(
        self, left: Claim, right: Claim, attribute: str
    ) -> str | None:
        """Return why this cannot be settled, or None if it can be.

        Undated claims are the common case, and the temptation is to call them
        contradictions. That would turn a gap in the evidence into a finding
        about the subject.
        """
        if not left.is_supported or not right.is_supported:
            return (
                f"one of the {attribute} claims cites no evidence, so the "
                "disagreement cannot be assessed"
            )

        if not (left.is_dated and right.is_dated):
            return (
                f"the {attribute} claims disagree but nothing dates them, so "
                "whether they overlap in time cannot be established"
            )

        if min(left.confidence, right.confidence) < self.weak_confidence:
            return (
                f"the {attribute} claims disagree, but one rests on weak "
                "evidence; this may be a poor source rather than a conflict"
            )

        return None

    def _severity(self, left: Claim, right: Claim, attribute: str) -> Severity:
        """Grade how much a genuine contradiction matters.

        Identity-critical attributes are raised: two graduation years is more
        likely to mean the evidence describes two people than that one record
        is wrong, and a wrong merge is this platform's worst failure.
        """
        if attribute in IDENTITY_CRITICAL:
            return Severity.HIGH

        gap = abs(left.confidence - right.confidence)
        if gap > self.balanced_gap:
            # One side is much better supported. Worth noting, but this is a
            # weak source disagreeing rather than an unsettled question.
            return Severity.LOW

        if min(left.confidence, right.confidence) >= 0.7:
            return Severity.HIGH
        return Severity.MEDIUM


@dataclass(frozen=True, slots=True)
class _Separation:
    """Why two claims are separated in time, and how sure the engine is."""

    explanation: str
    confidence: float


def _same_value(left: Claim, right: Claim) -> bool:
    """Whether two claims assert the same thing."""
    return _fold(left.value) == _fold(right.value)


def _fold(value: str) -> str:
    """Compare values case-insensitively, Turkish casing included."""
    return " ".join(value.translate(_TR_LOWER).lower().split())


def _in_order(left: Claim, right: Claim) -> tuple[Claim, Claim]:
    """Return the two claims with the earlier-starting one first."""
    left_start = left.valid_from or left.valid_to
    right_start = right.valid_from or right.valid_to

    if left_start is None or right_start is None:
        return left, right
    return (left, right) if left_start.when <= right_start.when else (right, left)


def _ends_before(end: TimePoint, start: TimePoint) -> bool:
    """Whether one window closes before another opens.

    Precision-aware, but not naively so. The overlap window says how far apart
    two dates must be before they can be ordered at all — and applying it
    directly here would refuse the most ordinary succession there is: a period
    ending one month and the next beginning the following month. Those are 30
    days apart, inside a month-precision window, yet plainly sequential.

    So the two are treated as separated when the claims fall in different
    periods at their own precision. Two dates inside the same month, or the
    same year when that is all that is known, still cannot be ordered.
    """
    if end.when > start.when:
        return False
    return not _same_period(end, start)


def _same_period(end: TimePoint, start: TimePoint) -> bool:
    """Whether two dates fall in the same indistinguishable period.

    Uses the coarser of the two precisions: a date known only to the year
    cannot be ordered against one known to the day within that year.
    """
    coarsest = max(
        (end.precision, start.precision),
        key=lambda precision: PRECISION_WINDOW_DAYS[precision],
    )

    if coarsest is TimePrecision.YEAR:
        return end.when.year == start.when.year
    if coarsest is TimePrecision.MONTH:
        return (end.when.year, end.when.month) == (start.when.year, start.when.month)
    if coarsest is TimePrecision.UNKNOWN:
        # Nothing pinned this down; ordering it would be invention.
        return True
    return end.when.date() == start.when.date()


_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
