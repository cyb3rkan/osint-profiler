"""Seed strength scoring and the intelligence gate.

This is the gate that decides whether an investigation may proceed past
identity resolution. It exists because the alternative — starting a broad
automated search from a common name — profiles the wrong people.

The scoring rule that matters: strength comes from *distinctiveness*, not from
the number of seeds supplied. Ten weak seeds do not add up to an identity, and
a weak seed beside a strong one does not corroborate it.
Every score carries the reasons behind it, because an operator has to be able
to argue with the gate's decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.models import Seed, SeedType
from osint_profiler.core.scoring import distinctiveness

#: Below this, the seed set cannot single out a person.
INSUFFICIENT_THRESHOLD = 0.35

#: At or above this, the seed set is specific enough to open intelligence mode.
STRONG_THRESHOLD = 0.75

#: Ceiling applied when the seed set is structurally unable to confirm an
#: identity — a lone seed, or context with nothing to anchor it to. Held just
#: under the default gate so such a set cannot pass on distinctiveness alone.
#: It is a property of the evidence, not of the threshold, so it stays fixed
#: even when the gate is retuned.
UNCONFIRMABLE_CEILING = 0.70

#: Seed types that, on their own, can anchor an identity. A seed set built
#: only from context (city, school, employer) describes a group, not a person.
ANCHOR_TYPES: frozenset[SeedType] = frozenset(
    {
        SeedType.USERNAME,
        SeedType.EMAIL,
        SeedType.DOMAIN,
        SeedType.WEBSITE,
        SeedType.PUBLIC_SOCIAL_PROFILE,
        SeedType.PUBLIC_DOCUMENT,
        SeedType.KNOWN_ALIAS,
    }
)

#: What a seed that is no identifier itself must reach to corroborate another.
#: A city (0.1), a lone first name (0.15) or a name made only of very common
#: parts (0.2) fits too many people to say that a handle belongs to the right
#: one. A school or employer (0.25) or a less common name (0.3) can.
MIN_CORROBORATION = 0.25

#: Seeds worth suggesting when the set is too weak, in the order we ask for them.
SUGGESTED_TYPES: tuple[SeedType, ...] = (
    SeedType.USERNAME,
    SeedType.PUBLIC_SOCIAL_PROFILE,
    SeedType.EMAIL,
    SeedType.DOMAIN,
    SeedType.FULL_NAME,
    SeedType.CITY,
)

#: The lowest score a seed of each type can get. Used to say which ones would
#: open a closed gate, whatever their value turns out to be.
_LEAST_DISTINCTIVE: dict[SeedType, float] = {
    SeedType.USERNAME: 0.15,
    SeedType.EMAIL: 0.65,
    SeedType.DOMAIN: 0.8,
    SeedType.SCHOOL: 0.25,
    SeedType.COMPANY: 0.25,
}


class SeedStrengthLevel(StrEnum):
    """How well the seed set pins down a single person."""

    INSUFFICIENT_SEED = "insufficient_seed"
    MODERATE = "moderate"
    STRONG = "strong"


@dataclass(frozen=True, slots=True)
class SeedContribution:
    """What one seed contributed, and why."""

    seed_id: str
    seed_type: SeedType
    value: str
    distinctiveness: float
    reason: str


@dataclass(frozen=True, slots=True)
class SeedStrengthResult:
    """Outcome of evaluating a seed set.

    `reasons` and `contributions` exist so the verdict can be explained rather
    than merely asserted.
    """

    strength: SeedStrengthLevel
    score: float
    identity_confidence: float
    missing_useful_seeds: list[str]
    reasons: list[str] = field(default_factory=list)
    contributions: list[SeedContribution] = field(default_factory=list)

    @property
    def opens_intelligence_mode(self) -> bool:
        """Whether this seed set may proceed to automated discovery."""
        return self.strength is SeedStrengthLevel.STRONG


class SeedStrengthScorer:
    """Explainable scorer for seed quality.

    Weights are kept as named constants and the reasoning is returned with the
    result, so the thresholds can be tuned against real cases later without
    the scorer becoming a black box.
    """

    def __init__(
        self,
        *,
        insufficient_threshold: float = INSUFFICIENT_THRESHOLD,
        strong_threshold: float = STRONG_THRESHOLD,
    ) -> None:
        self.insufficient_threshold = insufficient_threshold
        self.strong_threshold = strong_threshold

    def score(self, seeds: list[Seed]) -> SeedStrengthResult:
        """Evaluate a seed set and decide whether it opens intelligence mode."""
        if not seeds:
            return SeedStrengthResult(
                strength=SeedStrengthLevel.INSUFFICIENT_SEED,
                score=0.0,
                identity_confidence=0.0,
                missing_useful_seeds=[t.value for t in SUGGESTED_TYPES[:4]],
                reasons=["No seeds supplied."],
            )

        contributions: list[SeedContribution] = []
        for seed in seeds:
            assessed = distinctiveness.assess(seed.seed_type, seed.value)
            contributions.append(
                SeedContribution(
                    seed_id=seed.id,
                    seed_type=seed.seed_type,
                    value=seed.value,
                    distinctiveness=assessed.value,
                    reason=assessed.reason,
                )
            )

        signals = _independent_signals(contributions)
        corroborating = [signal for signal in signals if _corroborates(signal)]
        bonus = distinctiveness.corroboration_bonus(len(corroborating))
        # Weak signals stay out of the sum too. Small as each is, enough of
        # them would carry a closed set over the threshold.
        values = [
            max(c.distinctiveness for c in signal) for signal in corroborating or signals
        ]
        raw_score = min(1.0, distinctiveness.combine(values) + bonus)

        present_types = {seed.seed_type for seed in seeds}
        has_anchor = bool(present_types & ANCHOR_TYPES)

        reasons: list[str] = []
        strongest = max(contributions, key=lambda c: c.distinctiveness)
        reasons.append(f"Strongest signal: {strongest.reason}.")

        if bonus > 0:
            reasons.append(
                f"{len(corroborating)} independent seeds corroborate each other."
            )

        weak = [c for signal in signals if not _corroborates(signal) for c in signal]
        if weak and len(signals) > 1:
            reasons.append(
                f"{', '.join(repr(c.value) for c in weak)} fits too many people, "
                "so it corroborates no one."
            )

        for signal in signals:
            if len(signal) > 1:
                named = ", ".join(repr(c.value) for c in signal)
                reasons.append(f"{named} carry the same handle, so they count once.")

        score = raw_score

        if len(corroborating) <= 1:
            # One seed is a lead, not a confirmed identity. However specific a
            # single handle looks, nothing corroborates that it belongs to the
            # person named in the engagement — so it cannot open the gate.
            score = min(score, UNCONFIRMABLE_CEILING)
        if len(corroborating) == 1 or len(signals) == 1:
            reasons.append(
                f"Only one seed {'supplied' if len(contributions) == 1 else 'counts'}; "
                "nothing corroborates that it belongs "
                "to the intended person."
            )

        if not has_anchor:
            # Context without an anchor describes a group. Cap the score below
            # the gate so no amount of city/school/employer detail can open
            # intelligence mode by itself.
            score = min(score, UNCONFIRMABLE_CEILING)
            reasons.append(
                "No anchoring seed (username, email, domain or profile URL); "
                "the seed set describes a group rather than a person."
            )

        strength = self._classify(score)
        missing = [t.value for t in SUGGESTED_TYPES if t not in present_types]

        if weak and corroborating and has_anchor and strength is not SeedStrengthLevel.STRONG:
            has_handle = any(_handle_of(c) for c in contributions)
            would_open = [
                t.value
                for t, least in _LEAST_DISTINCTIVE.items()
                if t not in present_types
                and not (t is SeedType.USERNAME and has_handle)
                and distinctiveness.combine([*values, least])
                + distinctiveness.corroboration_bonus(len(values) + 1)
                >= self.strong_threshold
            ]
            if would_open:
                missing = would_open
                reasons.append(f"Any one of these would open the gate: {', '.join(would_open)}.")

        if strength is SeedStrengthLevel.INSUFFICIENT_SEED:
            reasons.append(
                "Seed set is too generic to single out one person; "
                "add a more specific identifier."
            )

        return SeedStrengthResult(
            strength=strength,
            score=round(score, 2),
            identity_confidence=round(score, 2),
            missing_useful_seeds=missing,
            reasons=reasons,
            contributions=contributions,
        )

    def _classify(self, score: float) -> SeedStrengthLevel:
        """Map a score onto a gate decision."""
        if score >= self.strong_threshold:
            return SeedStrengthLevel.STRONG
        if score >= self.insufficient_threshold:
            return SeedStrengthLevel.MODERATE
        return SeedStrengthLevel.INSUFFICIENT_SEED


def _independent_signals(
    contributions: list[SeedContribution],
) -> list[list[SeedContribution]]:
    """Group the seeds that say the same thing.

    A username and the URL of the account it names are one fact written twice:
    whoever knows the first can write down the second. So everything carrying
    one handle is one signal, as strong as its strongest member. The same
    handle on two platforms is one signal too. It may well be one person, but
    the handle is all that says so.
    """
    signals: dict[str, list[SeedContribution]] = {}
    for contribution in contributions:
        handle = _handle_of(contribution)
        key = f"handle:{handle}" if handle else f"seed:{len(signals)}"
        signals.setdefault(key, []).append(contribution)
    return list(signals.values())


def _corroborates(signal: list[SeedContribution]) -> bool:
    """Whether a signal is specific enough to back up another one."""
    return any(
        c.seed_type in ANCHOR_TYPES or c.distinctiveness >= MIN_CORROBORATION for c in signal
    )


def _handle_of(contribution: SeedContribution) -> str | None:
    if contribution.seed_type in (SeedType.USERNAME, SeedType.KNOWN_ALIAS):
        return contribution.value.lower().lstrip("@")
    if contribution.seed_type in (SeedType.PUBLIC_SOCIAL_PROFILE, SeedType.WEBSITE):
        return distinctiveness.profile_handle(contribution.value)
    return None
