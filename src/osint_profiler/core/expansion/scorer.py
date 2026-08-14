"""Deciding which leads are worth following.

The scoring is multiplicative in its core and additive only at the margins, and
that shape is the whole design. A sum lets a lead compensate for being unrelated
to the subject by being cheap and interesting; a product does not. Something
that scores 0.9 on information gain and 0.1 on identity relevance is a fascinating
fact about a stranger, and the arithmetic has to say so.

The four core factors multiply:

    evidence confidence × identity relevance × information gain × reliability

Then cost and ambiguity are subtracted. They are penalties rather than divisors
because a lead can be genuinely free — an image already in hand costs nothing to
analyse — and dividing by zero cost would make it infinitely attractive.

**Identity relevance is checked twice.** Once inside the product, and again as a
floor below which a lead is refused whatever else it has going for it. The
second check exists because the product alone can be rescued: a lead with
relevance 0.2 and everything else at 1.0 still scores 0.2, which some threshold
somewhere might admit. The floor makes "we cannot establish this is about the
subject" disqualifying rather than merely expensive.

**Ambiguity is disqualifying at the top end** for the same reason. A lead
strongly suggesting a *different* person with a similar handle is exactly the
input that produces a wrong merge downstream, and this platform treats that as
its worst failure.

The weights below are starting points. The prompt is explicit that the formula
should be modelled and tested before its constants are fixed, so they sit in one
place, named, and every score reports the terms that produced it.
"""

from __future__ import annotations

from osint_profiler.core.expansion.model import (
    Decision,
    Lead,
    PruneReason,
    ScoredLead,
)
from osint_profiler.core.models import SourceReliability

#: Score at or above which a lead is worth following.
EXPAND_THRESHOLD = 0.25

#: The threshold a DEEP run uses instead (§43).
#:
#: DEEP means "look further", and looking further has to mean following leads a
#: shallower run would leave. The default threshold is calibrated so that a
#: correctly cautious observation does not licence a hop: a collector that
#: found a profile by handle alone reports it as low-reliability, and that is
#: right — a matching handle is not a matching person. But the product of an
#: honestly low confidence and an honest reliability discount lands under 0.25
#: for essentially every collected node, so at the default no run of any depth
#: ever took a second hop. DEEP was STANDARD with unreachable ceilings.
#:
#: Lowered rather than removed, and only for the depth the operator explicitly
#: asked for. The disqualifications above it — identity relevance, ambiguity,
#: scope — are untouched: DEEP follows weaker leads, never leads it cannot
#: establish are about the subject. That distinction is the whole safety
#: property, and a threshold is the only part of it that should move.
DEEP_EXPAND_THRESHOLD = 0.05

#: Identity relevance below which a lead is refused outright, whatever else it
#: scores. Not a soft penalty: "we cannot establish this is about the subject"
#: is the drift that turns an investigation into a tour of the open web.
MIN_IDENTITY_RELEVANCE = 0.3

#: Ambiguity at or above which a lead is refused outright. A lead that probably
#: belongs to a different person with a similar name is the direct input to a
#: wrong merge, which this platform treats as its worst failure.
MAX_AMBIGUITY = 0.6

#: Information gain below which a lead is not worth following however well it
#: is supported — we already know what it would tell us.
MIN_INFORMATION_GAIN = 0.1

#: How much each reliability level multiplies a lead's score. A search snippet
#: is a lead worth following at a discount, not a source worth trusting.
RELIABILITY_FACTOR: dict[SourceReliability, float] = {
    SourceReliability.HIGH: 1.0,
    SourceReliability.MEDIUM: 0.8,
    SourceReliability.LOW: 0.5,
    # An AI-suggested lead is still a lead — a model may reasonably propose
    # somewhere to look — but it carries no support of its own, so it must
    # earn its place from the other factors.
    SourceReliability.NOT_A_SOURCE: 0.4,
}

#: How heavily cost counts against a lead.
COST_WEIGHT = 0.3

#: How heavily ambiguity counts against a lead, below the disqualifying level.
AMBIGUITY_WEIGHT = 0.5

#: Penalty applied per hop of depth. Compounding rather than flat: each hop
#: away from a seed multiplies the chance that one wrong step earlier has
#: carried the investigation somewhere it does not belong.
DEPTH_DECAY = 0.75

#: Score floor for an unsupported lead. A lead with no evidence behind it is
#: a guess, and a guess should need a very good reason to be followed.
UNSUPPORTED_PENALTY = 0.5


class LeadScorer:
    """Scores leads and decides which to follow, explainably."""

    def __init__(
        self,
        *,
        expand_threshold: float = EXPAND_THRESHOLD,
        min_identity_relevance: float = MIN_IDENTITY_RELEVANCE,
        max_ambiguity: float = MAX_AMBIGUITY,
        min_information_gain: float = MIN_INFORMATION_GAIN,
        max_depth: int | None = None,
    ) -> None:
        self.expand_threshold = expand_threshold
        self.min_identity_relevance = min_identity_relevance
        self.max_ambiguity = max_ambiguity
        self.min_information_gain = min_information_gain
        self.max_depth = max_depth

    def score(self, lead: Lead) -> ScoredLead:
        """Score one lead and decide whether to follow it.

        Disqualifications are checked before the arithmetic. A lead that
        cannot be established as being about the subject should not be
        rescued by a high score elsewhere, and running the product first
        would invite exactly that.
        """
        disqualified = self._disqualify(lead)
        if disqualified is not None:
            return disqualified

        factors: list[tuple[str, float]] = []

        core = 1.0
        for name, value in (
            ("evidence confidence", _clamp(lead.evidence_confidence)),
            ("identity relevance", _clamp(lead.identity_relevance)),
            ("information gain", _clamp(lead.information_gain)),
            ("source reliability", RELIABILITY_FACTOR[lead.source_reliability]),
        ):
            core *= value
            factors.append((name, value))

        if not lead.is_supported:
            core *= UNSUPPORTED_PENALTY
            factors.append(("unsupported", UNSUPPORTED_PENALTY))

        if lead.depth > 0:
            decay = DEPTH_DECAY**lead.depth
            core *= decay
            factors.append((f"depth {lead.depth}", decay))

        # Subtracted rather than divided: a lead can genuinely be free, and
        # dividing by zero cost would make it infinitely attractive.
        cost_penalty = _clamp(lead.cost) * COST_WEIGHT
        ambiguity_penalty = _clamp(lead.ambiguity) * AMBIGUITY_WEIGHT
        factors.append(("cost", -cost_penalty))
        factors.append(("ambiguity", -ambiguity_penalty))

        score = max(0.0, core - cost_penalty - ambiguity_penalty)

        if score < self.expand_threshold:
            return ScoredLead(
                lead=lead,
                score=round(score, 3),
                decision=Decision.PRUNE,
                factors=factors,
                prune_reason=PruneReason.LOW_SCORE,
                explanation=(
                    f"score {score:.2f} is below the {self.expand_threshold:.2f} "
                    "threshold for following a lead"
                ),
            )

        return ScoredLead(
            lead=lead,
            score=round(score, 3),
            decision=Decision.EXPAND,
            factors=factors,
            explanation=self._why_worth_it(lead, score),
        )

    def _disqualify(self, lead: Lead) -> ScoredLead | None:
        """Refuse a lead on grounds no other factor may overrule."""
        if self.max_depth is not None and lead.depth > self.max_depth:
            return self._refused(
                lead,
                PruneReason.TOO_DEEP,
                f"{lead.depth} hops from a seed, past the limit of {self.max_depth}",
            )

        if lead.identity_relevance < self.min_identity_relevance:
            return self._refused(
                lead,
                PruneReason.WEAK_IDENTITY_LINK,
                (
                    f"identity relevance {lead.identity_relevance:.2f} does not "
                    "establish this is about the subject"
                ),
            )

        if lead.ambiguity >= self.max_ambiguity:
            return self._refused(
                lead,
                PruneReason.AMBIGUOUS,
                (
                    f"ambiguity {lead.ambiguity:.2f} suggests this is a different "
                    "person with a similar name or handle"
                ),
            )

        if lead.information_gain < self.min_information_gain:
            return self._refused(
                lead,
                PruneReason.NO_INFORMATION_GAIN,
                "we already know what this would tell us",
            )

        return None

    @staticmethod
    def _refused(lead: Lead, reason: PruneReason, explanation: str) -> ScoredLead:
        """A refusal recorded with its ground, and no score to argue with."""
        return ScoredLead(
            lead=lead,
            score=0.0,
            decision=Decision.PRUNE,
            prune_reason=reason,
            explanation=explanation,
        )

    @staticmethod
    def _why_worth_it(lead: Lead, score: float) -> str:
        """Name the factor that carried this lead, not just the total."""
        strongest = max(
            [
                ("well supported", lead.evidence_confidence),
                ("clearly tied to the subject", lead.identity_relevance),
                ("likely to tell us something new", lead.information_gain),
            ],
            key=lambda pair: pair[1],
        )
        return f"{strongest[0]} (score {score:.2f})"


def _clamp(value: float) -> float:
    """Hold a factor inside 0.0–1.0.

    Clamped rather than validated because a caller computing a factor from
    counts can reasonably overshoot, and refusing the lead outright would lose
    an observation over an arithmetic detail.
    """
    return max(0.0, min(1.0, value))
