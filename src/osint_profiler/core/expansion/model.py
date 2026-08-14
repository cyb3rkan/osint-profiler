"""What a lead is, and what makes one worth following.

An investigation that expands adaptively faces one question over and over: this
thing we just found points at something else — do we go and look? Answered
badly in the permissive direction, the run wanders from a person's GitHub bio
to a hotel's website to that hotel chain's corporate filings, and every hop
looks locally reasonable. Answered badly in the restrictive direction, the
investigation never gets past its seeds.

So a lead carries the six things needed to decide, and each is deliberately a
separate number rather than one blended score:

**Evidence confidence** — how well supported the observation that produced this
lead is. A lead derived from a guess inherits the guess.

**Identity relevance** — how firmly this belongs to *the subject* rather than to
someone or something that merely appeared nearby. The single most important
factor, and the one that stops the hotel-website drift: a logo in a background
is not the subject's affiliation.

**Information gain** — how much following it would tell us that we do not
already know. A second source for a fact already corroborated three times is
cheap to fetch and worth almost nothing.

**Source reliability** — what kind of place this would take us to.

**Cost** — what following it would consume, in the budget's terms.

**Ambiguity** — how likely it is that this lead is about a different person with
a similar name or handle. Subtracted rather than folded into relevance, because
it is the factor that most often *should* stop an otherwise attractive lead.

The prompt is explicit that the formula should not be hard-coded before it is
modelled and tested. What is fixed here is the *shape* — the six factors, and
that identity relevance and ambiguity dominate. The weights live in one place
and are expected to move.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.models import SourceReliability


class LeadKind(StrEnum):
    """What following a lead would actually do.

    Kept to things a collector can perform, because a lead nothing can act on
    is a note rather than a lead.
    """

    #: Fetch a specific page.
    FETCH_URL = "fetch_url"
    #: Run a search query.
    SEARCH = "search"
    #: Look up a username across platforms.
    USERNAME = "username"
    #: Investigate a domain — RDAP, DNS, its website.
    DOMAIN = "domain"
    #: Read a public profile on a named platform.
    PROFILE = "profile"
    #: Retrieve and parse a public document.
    DOCUMENT = "document"
    #: Analyse an image already in hand.
    IMAGE = "image"


class Decision(StrEnum):
    """What the engine concluded about a lead."""

    #: Worth following now.
    EXPAND = "expand"
    #: Not worth following. The reason is always recorded.
    PRUNE = "prune"
    #: Worth following, but not affordable right now. Distinct from PRUNE:
    #: a pruned lead was judged not worth it, a deferred one ran out of
    #: budget, and reporting the second as the first would hide that the
    #: investigation was cut short rather than completed.
    DEFER = "defer"


class PruneReason(StrEnum):
    """Why a lead was not followed.

    Named rather than free text so an operator can ask "what did this run
    throw away, and was it right to?" and get an answer they can count.
    """

    LOW_SCORE = "low_score"
    #: Not established to be about the subject.
    WEAK_IDENTITY_LINK = "weak_identity_link"
    #: Likely to be a different person with a similar name or handle.
    AMBIGUOUS = "ambiguous"
    #: We already know what this would tell us.
    NO_INFORMATION_GAIN = "no_information_gain"
    #: Outside what the engagement authorizes.
    OUT_OF_SCOPE = "out_of_scope"
    #: Already followed, or queued.
    ALREADY_SEEN = "already_seen"
    #: Past the configured expansion depth.
    TOO_DEEP = "too_deep"
    #: The run cannot afford it.
    BUDGET = "budget"


@dataclass(slots=True)
class Lead:
    """Something the investigation could look at next.

    `depth` is how many expansion hops from a seed this is. Carried on the lead
    rather than tracked externally because it is the thing that bounds
    recursion, and a counter kept elsewhere is a counter that can be forgotten.
    """

    #: What following this would do.
    kind: LeadKind
    #: The thing to act on: a URL, a query, a handle, a domain.
    target: str
    #: Why this lead exists, in a line an operator can read.
    origin: str = ""
    #: Evidence that produced this lead. A lead with none is a guess, and the
    #: scorer treats it as one.
    evidence_ids: list[str] = field(default_factory=list)

    #: How well supported the observation behind this lead is, 0.0–1.0.
    evidence_confidence: float = 0.5
    #: How firmly this belongs to the subject rather than to something that
    #: merely appeared nearby, 0.0–1.0.
    identity_relevance: float = 0.5
    #: How much this would tell us that we do not already know, 0.0–1.0.
    information_gain: float = 0.5
    #: What kind of place this would take us to.
    source_reliability: SourceReliability = SourceReliability.MEDIUM
    #: What following it would consume, 0.0–1.0 in budget terms.
    cost: float = 0.1
    #: How likely this is to be a different person, 0.0–1.0.
    ambiguity: float = 0.0

    #: Expansion hops from a seed. Zero means the operator supplied it.
    depth: int = 0
    #: True when this lead is the operator's own assertion rather than
    #: something collection derived. A seed cites no evidence and needs none:
    #: it is what everything else hangs from.
    is_seed: bool = False

    @property
    def is_supported(self) -> bool:
        """Whether anything backs this lead's existence.

        A seed counts as supported. It has no evidence ids — nothing observed
        it, the operator asserted it — and treating that absence as weakness
        would penalise the firmest link the platform has.
        """
        return bool(self.evidence_ids) or self.is_seed

    @property
    def key(self) -> str:
        """Comparable identity, so the same lead found twice is followed once."""
        return f"{self.kind.value}:{self.target.strip().lower()}"

    def describe(self) -> str:
        where = f" — {self.origin}" if self.origin else ""
        return f"{self.kind.value} {self.target}{where}"


@dataclass(frozen=True, slots=True)
class ScoredLead:
    """A lead with the engine's verdict and the arithmetic behind it.

    `factors` holds every term that went into the score, named. That is the
    difference between a decision an operator can argue with and one they can
    only accept: when a run prunes something it should not have, the factor
    that was wrong has to be visible.
    """

    lead: Lead
    score: float
    decision: Decision
    #: Named contributions, in the order they were applied.
    factors: list[tuple[str, float]] = field(default_factory=list)
    prune_reason: PruneReason | None = None
    #: One sentence an operator can read.
    explanation: str = ""

    @property
    def should_expand(self) -> bool:
        return self.decision is Decision.EXPAND

    def describe(self) -> list[str]:
        """The full reasoning, for a report or an audit."""
        lines = [
            f"{self.lead.describe()}",
            f"  {self.decision.value} (score {self.score:.2f}) — {self.explanation}",
        ]
        lines.extend(f"    {name}: {value:+.2f}" for name, value in self.factors)
        return lines


@dataclass(slots=True)
class ExpansionPlan:
    """What an investigation decided to do next, and what it set aside.

    Pruned and deferred leads are carried rather than dropped. A run that
    considered forty leads and followed three is a different object from one
    that only ever found three, and the results alone cannot tell them apart.
    """

    expand: list[ScoredLead] = field(default_factory=list)
    pruned: list[ScoredLead] = field(default_factory=list)
    deferred: list[ScoredLead] = field(default_factory=list)

    @property
    def considered(self) -> int:
        return len(self.expand) + len(self.pruned) + len(self.deferred)

    @property
    def is_empty(self) -> bool:
        return not self.expand

    def pruned_by_reason(self) -> dict[PruneReason, int]:
        """How many leads each reason accounted for."""
        counts: dict[PruneReason, int] = {}
        for scored in self.pruned:
            if scored.prune_reason is not None:
                counts[scored.prune_reason] = counts.get(scored.prune_reason, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self.expand)
