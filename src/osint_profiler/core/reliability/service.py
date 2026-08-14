"""How much weight an observation's source deserves.

Reliability is a property of *where* a claim came from, decided before anyone
looks at what the claim says. Keeping it separate is what stops a plausible
story on an anonymous page from outweighing a dull fact on an official one.

The design deliberately avoids a hard-coded domain allowlist. Domains change
hands, and a list of "trusted sites" ages into a list of wrong answers.
Instead the decision rests on two things the collector actually knows: what
*kind* of source this was, and what the collector was able to establish about
it — whether the target demonstrably controls it, whether the platform
verified the account, whether it merely repeats something published elsewhere.

Unknown sources are treated as low, not medium. An unrecognized source is one
nothing is known about, and defaulting the unknown to "moderately trustworthy"
is how unvetted material acquires unearned weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.models import SourceReliability


class SourceKind(StrEnum):
    """What kind of place an observation came from.

    Chosen to be things a collector can determine mechanically, rather than
    judgements about quality.
    """

    OFFICIAL_INSTITUTION = "official_institution"
    TARGET_OWNED = "target_owned"
    PLATFORM_PROFILE = "platform_profile"
    PROFESSIONAL_PROFILE = "professional_profile"
    CODE_HOSTING = "code_hosting"
    PUBLICATION = "publication"
    PUBLIC_REGISTRY = "public_registry"
    PUBLIC_DOCUMENT = "public_document"
    COMMUNITY_FORUM = "community_forum"
    SOCIAL_POST = "social_post"
    SEARCH_SNIPPET = "search_snippet"
    AGGREGATOR = "aggregator"
    REPOST = "repost"
    AI_INFERENCE = "ai_inference"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class SourceContext:
    """What the collector established about a specific source.

    Every field defaults to the cautious answer, so a collector that knows
    nothing produces a low assessment rather than a flattering one.
    """

    #: The target demonstrably controls this source (verified link back from a
    #: source already tied to them), rather than merely being named on it.
    target_controlled: bool = False

    #: The platform itself vouches for the account (verified badge, official
    #: institutional account).
    platform_verified: bool = False

    #: The content originates here rather than repeating another source.
    primary_source: bool = False

    #: The source names an author or organization answerable for it.
    attributed: bool = False

    #: The content carries a date we can use.
    dated: bool = False

    #: Another independent source already carries this same claim.
    corroborated: bool = False

    #: The collector could not confirm the content is about the right person.
    identity_uncertain: bool = False


#: Baseline reliability per kind, before context adjusts it.
#: Values are on a 0–1 scale so adjustments compose; they map to the coarse
#: SourceReliability levels at the end.
BASE_SCORES: dict[SourceKind, float] = {
    SourceKind.OFFICIAL_INSTITUTION: 0.90,
    SourceKind.TARGET_OWNED: 0.85,
    SourceKind.PUBLIC_REGISTRY: 0.85,
    SourceKind.CODE_HOSTING: 0.70,
    SourceKind.PROFESSIONAL_PROFILE: 0.65,
    SourceKind.PUBLICATION: 0.65,
    SourceKind.PUBLIC_DOCUMENT: 0.60,
    SourceKind.PLATFORM_PROFILE: 0.55,
    SourceKind.COMMUNITY_FORUM: 0.40,
    SourceKind.SOCIAL_POST: 0.40,
    SourceKind.AGGREGATOR: 0.30,
    SourceKind.SEARCH_SNIPPET: 0.25,
    SourceKind.REPOST: 0.20,
    SourceKind.UNKNOWN: 0.25,
    SourceKind.AI_INFERENCE: 0.0,
}

#: Score at or above which a source counts as HIGH.
HIGH_THRESHOLD = 0.70

#: Score at or above which a source counts as MEDIUM.
MEDIUM_THRESHOLD = 0.40


@dataclass(frozen=True, slots=True)
class ReliabilityAssessment:
    """The reliability assigned to a source, with the reasoning behind it."""

    kind: SourceKind
    reliability: SourceReliability
    score: float
    reason: str
    factors: list[str] = field(default_factory=list)


class SourceReliabilityService:
    """Assigns reliability from source kind plus what the collector established."""

    def __init__(
        self,
        *,
        high_threshold: float = HIGH_THRESHOLD,
        medium_threshold: float = MEDIUM_THRESHOLD,
    ) -> None:
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def assess(
        self,
        *,
        kind: SourceKind | str,
        context: SourceContext | None = None,
    ) -> ReliabilityAssessment:
        """Return a reliability assessment for a source."""
        resolved = self._resolve_kind(kind)
        ctx = context or SourceContext()

        # AI output is not a source at any score. Returning early keeps that
        # absolute rather than something context could argue up.
        if resolved is SourceKind.AI_INFERENCE:
            return ReliabilityAssessment(
                kind=resolved,
                reliability=SourceReliability.NOT_A_SOURCE,
                score=0.0,
                reason="AI output is reasoning over evidence, not evidence itself",
                factors=["ai inference is never a source"],
            )

        score = BASE_SCORES[resolved]
        factors: list[str] = [f"{resolved.value} baseline {score:.2f}"]

        for adjustment, delta, note in self._adjustments(ctx):
            if adjustment:
                score += delta
                factors.append(note)

        score = max(0.0, min(1.0, score))

        if ctx.identity_uncertain:
            # Attributing the wrong person's data is the worst failure this
            # system can produce, so an unconfirmed subject caps the source
            # below MEDIUM no matter how authoritative the page itself is.
            score = min(score, self.medium_threshold - 0.05)
            factors.append("capped: subject not confirmed to be the target")

        reliability = self._classify(score)

        return ReliabilityAssessment(
            kind=resolved,
            reliability=reliability,
            score=round(score, 2),
            reason=self._summarize(resolved, ctx, reliability),
            factors=factors,
        )

    @staticmethod
    def _adjustments(ctx: SourceContext) -> list[tuple[bool, float, str]]:
        """Context adjustments, as (applies, delta, human-readable note)."""
        return [
            (ctx.target_controlled, 0.15, "target demonstrably controls the source"),
            (ctx.platform_verified, 0.10, "platform verifies the account"),
            (ctx.primary_source, 0.10, "content originates here"),
            (ctx.attributed, 0.05, "named author or organization"),
            (ctx.dated, 0.05, "carries a usable date"),
            (ctx.corroborated, 0.10, "independently corroborated"),
            # Dominates the positives on purpose: material about the wrong
            # person is worse than no material, however authoritative the page.
            (ctx.identity_uncertain, -0.35, "not confirmed to be the right person"),
        ]

    def _classify(self, score: float) -> SourceReliability:
        """Map a score onto a coarse reliability level."""
        if score >= self.high_threshold:
            return SourceReliability.HIGH
        if score >= self.medium_threshold:
            return SourceReliability.MEDIUM
        return SourceReliability.LOW

    @staticmethod
    def _summarize(
        kind: SourceKind, ctx: SourceContext, reliability: SourceReliability
    ) -> str:
        """One sentence an operator can read in a report."""
        if ctx.identity_uncertain:
            return (
                f"{kind.value} whose subject is not confirmed to be the target; "
                "treated as weak regardless of the source's own standing"
            )
        if ctx.target_controlled:
            return f"{kind.value} the target demonstrably controls"
        if kind is SourceKind.UNKNOWN:
            return "unrecognized source; nothing is known about its standing"
        return f"{kind.value} assessed as {reliability.value} reliability"

    @staticmethod
    def _resolve_kind(kind: SourceKind | str) -> SourceKind:
        """Accept a kind or its string form; unrecognized names become UNKNOWN."""
        if isinstance(kind, SourceKind):
            return kind
        try:
            return SourceKind(kind.strip().lower())
        except ValueError:
            return SourceKind.UNKNOWN
