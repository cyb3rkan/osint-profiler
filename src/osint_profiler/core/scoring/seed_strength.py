"""Seed strength scoring and the intelligence gate.

This is the gate that decides whether an investigation may proceed past
identity resolution. It exists because the alternative — starting a broad
automated search from a name — profiles the wrong people.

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
#: A city (0.1), a first name (0.15) or a full name (0.2) can be true of someone
#: else, so none says that a handle belongs to the right person. A school or
#: employer (0.25) can.
MIN_CORROBORATION = 0.25

#: Handles standing for the plainest a username can be: one of ordinary length,
#: and one short enough to belong to many accounts.
_PLAIN_HANDLE = "a" * (distinctiveness.SHORT_HANDLE_LENGTH + 1)
_SHORT_HANDLE = "a" * distinctiveness.SHORT_HANDLE_LENGTH

#: Seeds that may be worth suggesting, in the order we ask for them, each with
#: the least distinctive values it can have. Which ones are suggested is decided
#: by scoring these, so a suggestion holds whatever the operator's own value is.
#: `{handle}` is the handle already supplied: a profile is most likely its own.
_CANDIDATES: dict[SeedType, tuple[str, ...]] = {
    SeedType.USERNAME: (_PLAIN_HANDLE,),
    SeedType.PUBLIC_SOCIAL_PROFILE: ("https://github.com/{handle}", "https://a.example/a"),
    SeedType.EMAIL: ("a@gmail.com",),
    SeedType.DOMAIN: ("a.example",),
    SeedType.SCHOOL: ("a",),
    SeedType.COMPANY: ("a",),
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
        contributions = [_contribution(seed.seed_type, seed.value, seed.id) for seed in seeds]
        signals = _independent_signals(contributions)
        corroborating = [signal for signal in signals if _corroborates(signal)]

        present_types = {seed.seed_type for seed in seeds}
        has_anchor = bool(present_types & ANCHOR_TYPES)

        reasons: list[str] = []
        if contributions:
            strongest = max(contributions, key=lambda c: c.distinctiveness)
            reasons.append(f"Strongest signal: {strongest.reason}.")
        else:
            reasons.append("No seeds supplied.")

        if len(corroborating) > 1:
            reasons.append(
                f"{len(corroborating)} independent seeds corroborate each other."
            )

        weak = [c for signal in signals if not _corroborates(signal) for c in signal]
        if weak and len(signals) > 1:
            reasons.append(
                f"{', '.join(repr(c.value) for c in weak)} could describe someone else, "
                "so it corroborates no one."
            )

        for signal in signals:
            if len(signal) > 1:
                named = ", ".join(repr(c.value) for c in signal)
                reasons.append(f"{named} carry the same handle, so they count once.")

        if len(corroborating) == 1 or len(signals) == 1:
            reasons.append(
                f"Only one seed {'supplied' if len(contributions) == 1 else 'counts'}; "
                "nothing corroborates that it belongs "
                "to the intended person."
            )

        if contributions and not has_anchor:
            reasons.append(
                "No anchoring seed (username, email, domain or profile URL); "
                "the seed set describes a group rather than a person."
            )

        score = _measure(contributions)
        strength = self._classify(score)
        missing, notes = self._suggest(contributions, score)
        reasons.extend(notes)

        if contributions and strength is SeedStrengthLevel.INSUFFICIENT_SEED:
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

    def _suggest(
        self, contributions: list[SeedContribution], score: float
    ) -> tuple[list[str], list[str]]:
        """The seed types that would raise `score`, and what to say about them.

        Each is found by adding it and scoring again. When some would open a
        closed gate, only those are named.
        """
        present = {c.seed_type for c in contributions}
        handle = next(filter(None, map(_handle_of, contributions)), None)

        def least_with(seed_type: SeedType, values: tuple[str, ...]) -> float:
            return min(
                _measure([*contributions, _contribution(seed_type, value)]) for value in values
            )

        helpful: list[str] = []
        opening: list[str] = []
        notes: list[str] = []
        for seed_type, values in _CANDIDATES.items():
            # The username of a profile already supplied says nothing new.
            if seed_type in present or (seed_type is SeedType.USERNAME and handle):
                continue
            filled = tuple(v.format(handle=handle or _PLAIN_HANDLE) for v in values)
            reached = least_with(seed_type, filled)
            if round(reached, 2) <= round(score, 2):
                continue
            helpful.append(seed_type.value)
            if seed_type is SeedType.USERNAME:
                shortest = least_with(seed_type, (_SHORT_HANDLE,))
                if round(shortest, 2) <= round(score, 2):
                    notes.append(
                        f"A username of {distinctiveness.SHORT_HANDLE_LENGTH} characters "
                        "or fewer would not help."
                    )
                reached = min(reached, shortest)
            if reached >= self.strong_threshold:
                opening.append(seed_type.value)

        if opening and score < self.strong_threshold:
            return opening, [f"Any one of these would open the gate: {', '.join(opening)}."]
        return helpful, notes

    def _classify(self, score: float) -> SeedStrengthLevel:
        """Map a score onto a gate decision."""
        if score >= self.strong_threshold:
            return SeedStrengthLevel.STRONG
        if score >= self.insufficient_threshold:
            return SeedStrengthLevel.MODERATE
        return SeedStrengthLevel.INSUFFICIENT_SEED


def _contribution(seed_type: SeedType, value: str, seed_id: str = "") -> SeedContribution:
    assessed = distinctiveness.assess(seed_type, value)
    return SeedContribution(
        seed_id=seed_id,
        seed_type=seed_type,
        value=value,
        distinctiveness=assessed.value,
        reason=assessed.reason,
    )


def _measure(contributions: list[SeedContribution]) -> float:
    """The score of a seed set, before rounding."""
    signals = _independent_signals(contributions)
    corroborating = [signal for signal in signals if _corroborates(signal)]
    # Weak signals stay out of the sum too. Small as each is, enough of them
    # would carry a closed set over the threshold.
    values = [max(c.distinctiveness for c in signal) for signal in corroborating or signals]
    bonus = distinctiveness.corroboration_bonus(len(corroborating))
    score = min(1.0, distinctiveness.combine(values) + bonus)

    # One seed is a lead, not a confirmed identity: however specific a handle
    # looks, nothing says it belongs to the person named in the engagement. And
    # context without an anchor describes a group, however much of it there is.
    has_anchor = any(c.seed_type in ANCHOR_TYPES for c in contributions)
    if len(corroborating) <= 1 or not has_anchor:
        score = min(score, UNCONFIRMABLE_CEILING)
    return score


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
