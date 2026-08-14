"""Deciding whether two sets of evidence describe the same person.

This is the component whose failure mode the platform treats as worst. Merging
two people produces a report that reads as coherent and is wrong throughout —
one person's employer attached to another's location, a stranger's repositories
listed as the target's technical footprint. Nothing downstream can detect it,
because by then the join has already happened and the graph looks consistent.

So the resolver is built around four commitments.

**Deterministic and explainable.** No model, no opaque similarity score. Every
decision is a list of named signals with weights, and the caller can print
exactly why a verdict was reached. When a resolution is wrong, it must be
possible to see which signal was wrong.

**Asymmetric between merging and separating.** The threshold to call two
records the same person is high; the threshold to call them different is low.
Given ambiguity the answer is UNCERTAIN, not a guess. An unresolved identity is
a gap in a report; a wrong merge is a false report.

**Corroboration over accumulation.** Ten weak signals do not add up to one
strong one. A merge requires at least one genuinely distinctive match — an
address, a domain, a profile — because a hundred people share a city and a
language and a common name, and summing those is precisely how strangers get
joined.

**Conflicts are asymmetric too.** Two different email addresses mean nothing;
people have several. Two different names mean a little. Nothing here treats a
second value for an attribute as proof of a second person, because the temporal
layer has not yet had its say.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.entities.claims import (
    CONFLICT_WEIGHTS,
    ClaimType,
    IdentityClaim,
    claims_from_evidence,
)
from osint_profiler.core.models import Evidence

#: Claim types distinctive enough that matching one is real evidence of a
#: shared person rather than a coincidence.
DISTINCTIVE_TYPES: frozenset[ClaimType] = frozenset(
    {ClaimType.EMAIL, ClaimType.DOMAIN, ClaimType.PROFILE_URL, ClaimType.USERNAME}
)

#: Score at or above which two records are called the same person. Set high:
#: this is the threshold for a join that nothing downstream can undo.
SAME_THRESHOLD = 0.85

#: Score at or above which they are probably the same, pending verification.
PROBABLE_THRESHOLD = 0.60

#: Score at or below which they are probably different people.
PROBABLY_DIFFERENT_THRESHOLD = 0.15

#: Conflict score at or above which the records are called different outright,
#: whatever they have in common.
#:
#: Reachable only by several attributes disagreeing at once: one differing
#: name or city never gets here, because either could be a nickname or a move.
#: Three independent disagreements is a different matter.
DIFFERENT_CONFLICT_THRESHOLD = 0.25

#: The strongest single match required before any merge is allowed. Without
#: this, enough weak agreement would reach the threshold on its own.
MIN_DISTINCTIVE_MATCH = 0.40

#: Source confidence at or above which a match counts for its full weight.
#: Ordinary collected evidence sits here; the discount below is reserved for
#: evidence that is genuinely weak.
FULL_TRUST_CONFIDENCE = 0.7

#: Floor on the trust discount, so even the weakest source contributes
#: something rather than a match silently vanishing.
MIN_TRUST_FACTOR = 0.4


def _trust_factor(confidence: float) -> float:
    """Scale a match by how far below ordinary its evidence falls.

    Deliberately not a straight multiplication by confidence: doing that would
    tax every match on ordinary 0.8-confidence evidence by a fifth, and the
    thresholds would then be calibrated against a number no real match ever
    reaches. Only evidence below the ordinary band is discounted.
    """
    if confidence >= FULL_TRUST_CONFIDENCE:
        return 1.0
    scaled = confidence / FULL_TRUST_CONFIDENCE
    return max(MIN_TRUST_FACTOR, scaled)


class Verdict(StrEnum):
    """How confidently two sets of evidence describe one person."""

    SAME_PERSON = "same_person"
    PROBABLY_SAME = "probably_same"
    UNCERTAIN = "uncertain"
    PROBABLY_DIFFERENT = "probably_different"
    DIFFERENT = "different"


@dataclass(frozen=True, slots=True)
class Signal:
    """One named reason contributing to a verdict.

    Every signal is reportable: the operator sees the claim type, the value
    that matched or conflicted, and how much it counted.
    """

    claim_type: ClaimType
    value: str
    weight: float
    agreed: bool
    detail: str

    def describe(self) -> str:
        """One line an operator can read in a report."""
        direction = "match" if self.agreed else "conflict"
        return f"{self.claim_type.value} {direction} ({self.weight:+.2f}): {self.detail}"


@dataclass(slots=True)
class Resolution:
    """The outcome of comparing two identity candidates, with its reasoning."""

    verdict: Verdict
    score: float
    signals: list[Signal] = field(default_factory=list)
    #: Evidence backing every signal, so a resolution can be traced.
    evidence_ids: list[str] = field(default_factory=list)
    summary: str = ""

    @property
    def matches(self) -> list[Signal]:
        return [s for s in self.signals if s.agreed]

    @property
    def conflicts(self) -> list[Signal]:
        return [s for s in self.signals if not s.agreed]

    @property
    def is_merge(self) -> bool:
        """Whether this verdict permits joining the two into one entity.

        PROBABLY_SAME deliberately does not. A merge is irreversible in
        practice, so it waits for verification rather than acting on a
        probability.
        """
        return self.verdict is Verdict.SAME_PERSON

    def explain(self) -> list[str]:
        """The full reasoning, one line per signal."""
        return [self.summary, *[s.describe() for s in self.signals]]


@dataclass(slots=True)
class IdentityCandidate:
    """A set of evidence that might describe one person.

    Built from evidence rather than asserted: the candidate is only ever what
    some collector actually observed.
    """

    key: str
    claims: list[IdentityClaim] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_evidence(cls, key: str, evidence: list[Evidence]) -> IdentityCandidate:
        """Reduce a set of evidence records to their identity claims."""
        claims: list[IdentityClaim] = []
        for item in evidence:
            claims.extend(claims_from_evidence(item))
        return cls(
            key=key,
            claims=claims,
            evidence_ids=[item.id for item in evidence],
        )

    def values_of(self, claim_type: ClaimType) -> set[str]:
        """Return the distinct values claimed for one type."""
        return {c.value for c in self.claims if c.claim_type is claim_type}

    def claim_types(self) -> set[ClaimType]:
        return {c.claim_type for c in self.claims}


class EntityResolver:
    """Decides whether two identity candidates are the same person."""

    def __init__(
        self,
        *,
        same_threshold: float = SAME_THRESHOLD,
        probable_threshold: float = PROBABLE_THRESHOLD,
        min_distinctive_match: float = MIN_DISTINCTIVE_MATCH,
    ) -> None:
        self.same_threshold = same_threshold
        self.probable_threshold = probable_threshold
        self.min_distinctive_match = min_distinctive_match

    def resolve(
        self, left: IdentityCandidate, right: IdentityCandidate
    ) -> Resolution:
        """Compare two candidates and return a verdict with its reasoning."""
        signals = [*self._matches(left, right), *self._conflicts(left, right)]

        if not signals:
            return Resolution(
                verdict=Verdict.UNCERTAIN,
                score=0.0,
                summary=(
                    "nothing comparable: the two sets of evidence share no "
                    "identifier of any kind"
                ),
            )

        agreement = self._combine([s.weight for s in signals if s.agreed])
        conflict = self._combine([s.weight for s in signals if not s.agreed])
        strongest = self._strongest_distinctive(signals)

        # Conflict erodes agreement proportionally rather than being subtracted
        # from it, and a distinctive match blunts it further. A differing city
        # alongside a confirmed shared address is a person who moved, not two
        # people; letting that cancel a fifth of the match would make anyone
        # who relocated stop being themselves.
        score = agreement * (1.0 - conflict * self._conflict_relevance(strongest))
        verdict, summary = self._decide(score, conflict, strongest, signals)

        return Resolution(
            verdict=verdict,
            score=round(score, 3),
            signals=signals,
            evidence_ids=sorted(
                {
                    claim.evidence_id
                    for candidate in (left, right)
                    for claim in candidate.claims
                }
            ),
            summary=summary,
        )

    # -- signal extraction -------------------------------------------------

    def _matches(
        self, left: IdentityCandidate, right: IdentityCandidate
    ) -> list[Signal]:
        """Find the identifiers both candidates claim."""
        by_type_left = self._group(left)
        by_type_right = self._group(right)

        signals: list[Signal] = []
        for claim_type, left_claims in by_type_left.items():
            right_claims = by_type_right.get(claim_type)
            if not right_claims:
                continue

            shared = {c.value for c in left_claims} & {c.value for c in right_claims}
            for value in sorted(shared):
                claim = next(c for c in left_claims if c.value == value)
                other = next(c for c in right_claims if c.value == value)

                # Trust discounts a match, it does not scale every match down.
                # A match on two ordinary sources should count for what the
                # claim type is worth; only genuinely weak evidence is
                # penalised, and the weaker side governs — one trustworthy
                # source does not vouch for an untrustworthy one.
                trust = min(claim.source_confidence, other.source_confidence)
                weight = claim.match_weight * _trust_factor(trust)

                signals.append(
                    Signal(
                        claim_type=claim_type,
                        value=value,
                        weight=round(weight, 3),
                        agreed=True,
                        detail=f"both sources give {claim.raw_value!r}",
                    )
                )

        return signals

    def _conflicts(
        self, left: IdentityCandidate, right: IdentityCandidate
    ) -> list[Signal]:
        """Find attributes where the two disagree.

        Only types where holding two values at once is genuinely unusual are
        considered. Two email addresses or two handles are not a conflict — a
        person has several — so those carry a conflict weight of zero and are
        skipped entirely.
        """
        signals: list[Signal] = []

        for claim_type in (ClaimType.DISPLAY_NAME, ClaimType.LOCATION, ClaimType.AFFILIATION):
            left_values = left.values_of(claim_type)
            right_values = right.values_of(claim_type)
            if not left_values or not right_values or (left_values & right_values):
                continue

            weight = CONFLICT_WEIGHTS.get(claim_type, 0.0)
            if weight <= 0:
                continue

            signals.append(
                Signal(
                    claim_type=claim_type,
                    value=f"{sorted(left_values)[0]} vs {sorted(right_values)[0]}",
                    weight=round(weight, 3),
                    agreed=False,
                    detail=(
                        f"{sorted(left_values)[0]!r} against "
                        f"{sorted(right_values)[0]!r}; may also be a change over time"
                    ),
                )
            )

        return signals

    @staticmethod
    def _group(
        candidate: IdentityCandidate,
    ) -> dict[ClaimType, list[IdentityClaim]]:
        grouped: dict[ClaimType, list[IdentityClaim]] = defaultdict(list)
        for claim in candidate.claims:
            grouped[claim.claim_type].append(claim)
        return grouped

    # -- scoring -----------------------------------------------------------

    @staticmethod
    def _combine(weights: list[float]) -> float:
        """Combine independent signals into one score.

        Treated as independent chances of being wrong, so each signal reduces
        the remaining doubt rather than adding to a total. Two 0.5 signals
        reach 0.75, and no number of weak signals ever reaches certainty —
        which is exactly the property that stops accumulation from
        substituting for corroboration.
        """
        remaining = 1.0
        for weight in weights:
            remaining *= 1.0 - max(0.0, min(1.0, weight))
        return 1.0 - remaining

    @staticmethod
    def _conflict_relevance(strongest_distinctive: float) -> float:
        """How much weight a soft conflict keeps, given what else matched.

        The conflicts this resolver can see — a different name, city or
        employer — are all attributes that legitimately change or vary. When
        nothing distinctive ties the two records together, such a disagreement
        is the main evidence available and counts fully. When a shared address
        or domain already ties them, it is far more likely to be a move, a
        nickname or a job change than a second person.
        """
        if strongest_distinctive <= 0.0:
            return 1.0
        return max(0.25, 1.0 - strongest_distinctive)

    @staticmethod
    def _strongest_distinctive(signals: list[Signal]) -> float:
        """Return the weight of the strongest distinctive match found."""
        distinctive = [
            s.weight
            for s in signals
            if s.agreed and s.claim_type in DISTINCTIVE_TYPES
        ]
        return max(distinctive, default=0.0)

    def _decide(
        self,
        score: float,
        conflict: float,
        strongest: float,
        signals: list[Signal],
    ) -> tuple[Verdict, str]:
        """Turn the scores into a verdict, and say why in one sentence."""
        match_count = len([s for s in signals if s.agreed])

        if conflict >= DIFFERENT_CONFLICT_THRESHOLD:
            return (
                Verdict.DIFFERENT,
                "attributes that rarely differ for one person disagree here",
            )

        if score >= self.same_threshold:
            if strongest >= self.min_distinctive_match:
                return (
                    Verdict.SAME_PERSON,
                    f"{match_count} matching identifiers including a distinctive one",
                )
            # High score built only from weak agreement. This is the case the
            # rule exists for: shared city, shared language, common name. It
            # describes thousands of people, not one.
            return (
                Verdict.PROBABLY_SAME,
                "much in common, but nothing distinctive enough to merge on; "
                "the same could be said of many people",
            )

        if score >= self.probable_threshold:
            return (
                Verdict.PROBABLY_SAME,
                f"{match_count} matching identifiers, short of certainty",
            )

        if score <= PROBABLY_DIFFERENT_THRESHOLD and conflict > 0:
            return (
                Verdict.PROBABLY_DIFFERENT,
                "little in common and at least one attribute disagrees",
            )

        return (
            Verdict.UNCERTAIN,
            "too little overlap to decide either way",
        )
