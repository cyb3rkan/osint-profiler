"""Turning a pile of candidate leads into a plan.

The scorer judges one lead in isolation. This engine judges a set of them
against each other and against what the run can actually do, which adds four
concerns the scorer has no business knowing about:

**Deduplication.** The same URL arrives from three collectors. Following it
three times pays for it three times and adds nothing, so leads are collapsed by
identity — and the collapse keeps the *best-scoring* version, because the same
target reached through a stronger link is a stronger lead.

**Scope.** A lead outside the engagement is refused before it is scored. Scoring
it first would produce a tidy number for something nobody authorized, and a
number invites a reader to weigh it.

**Budget.** Leads are admitted in score order until the run cannot afford the
next one. That ordering matters: taking them as they arrive would spend the
budget on whatever a collector happened to emit first.

**Already seen.** A target this investigation has followed before is not new
information, however attractive it looks now.

The distinction between PRUNE and DEFER runs through all of it. A pruned lead
was judged not worth following; a deferred one ran out of budget. Collapsing
them would let a truncated investigation report itself as a thorough one that
found little.
"""

from __future__ import annotations

from collections.abc import Callable

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import Resource
from osint_profiler.core.expansion.model import (
    Decision,
    ExpansionPlan,
    Lead,
    LeadKind,
    PruneReason,
    ScoredLead,
)
from osint_profiler.core.expansion.scorer import LeadScorer

#: Which budget resource each kind of lead consumes. Used to ask the budget
#: whether a lead is affordable in the currency it would actually be paid in.
RESOURCE_BY_KIND: dict[LeadKind, Resource] = {
    LeadKind.FETCH_URL: Resource.FETCH,
    LeadKind.SEARCH: Resource.SEARCH,
    LeadKind.USERNAME: Resource.FETCH,
    LeadKind.DOMAIN: Resource.FETCH,
    LeadKind.PROFILE: Resource.FETCH,
    LeadKind.DOCUMENT: Resource.FETCH,
    LeadKind.IMAGE: Resource.IMAGES,
}


class ExpansionEngine:
    """Plans which leads an investigation follows next."""

    def __init__(
        self,
        *,
        scorer: LeadScorer | None = None,
        budget: BudgetEngine | None = None,
        in_scope: Callable[[str], bool] | None = None,
        seen: set[str] | None = None,
    ) -> None:
        self.scorer = scorer or LeadScorer()
        self.budget = budget
        # Injected rather than imported so the engine does not need an
        # engagement, and so a test can express scope in one line.
        self.in_scope = in_scope
        # Carried across calls: an investigation that expands in rounds must
        # not rediscover and refollow what it already did.
        self.seen: set[str] = seen if seen is not None else set()

    def plan(self, leads: list[Lead]) -> ExpansionPlan:
        """Decide which of `leads` to follow, in what order.

        Every lead ends in exactly one bucket, and nothing is silently
        dropped: a lead that vanished between collection and the plan is a
        lead nobody can ask about later.
        """
        plan = ExpansionPlan()

        candidates = self._deduplicate(self._refuse_known(leads, plan))
        scored = sorted(
            (self.scorer.score(lead) for lead in candidates),
            key=lambda item: item.score,
            reverse=True,
        )

        for item in scored:
            if item.decision is Decision.PRUNE:
                plan.pruned.append(item)
                continue

            affordable = self._afford(item)
            if affordable is None:
                plan.expand.append(item)
                self.seen.add(item.lead.key)
            else:
                plan.deferred.append(affordable)

        return plan

    def _refuse_known(self, leads: list[Lead], plan: ExpansionPlan) -> list[Lead]:
        """Drop out-of-scope and already-followed leads before scoring.

        Scoring them first would attach a tidy number to something nobody
        authorized, and a number invites a reader to weigh it against the
        refusal.
        """
        remaining: list[Lead] = []

        for lead in leads:
            if self.in_scope is not None and not self.in_scope(lead.target):
                plan.pruned.append(
                    _refused(
                        lead,
                        PruneReason.OUT_OF_SCOPE,
                        "outside what this engagement authorizes",
                    )
                )
                continue

            if lead.key in self.seen:
                plan.pruned.append(
                    _refused(
                        lead,
                        PruneReason.ALREADY_SEEN,
                        "this investigation has already followed it",
                    )
                )
                continue

            remaining.append(lead)

        return remaining

    @staticmethod
    def _deduplicate(leads: list[Lead]) -> list[Lead]:
        """Collapse leads pointing at the same thing, keeping the strongest.

        The same target reached through a firmer link is a firmer lead, so the
        best version survives rather than whichever arrived first. Evidence
        from the discarded copies is merged in: two collectors independently
        arriving at one page is corroboration, and losing that would
        under-report how well the lead is supported.
        """
        best: dict[str, Lead] = {}

        for lead in leads:
            existing = best.get(lead.key)
            if existing is None:
                best[lead.key] = lead
                continue

            winner, loser = (
                (lead, existing)
                if _strength(lead) > _strength(existing)
                else (existing, lead)
            )
            for evidence_id in loser.evidence_ids:
                if evidence_id not in winner.evidence_ids:
                    winner.evidence_ids.append(evidence_id)
            best[lead.key] = winner

        return list(best.values())

    def _afford(self, item: ScoredLead) -> ScoredLead | None:
        """Return a deferred copy if the run cannot pay for this lead.

        Returns None when it can, so the caller reads as "nothing stopped it".
        """
        if self.budget is None:
            return None

        resource = RESOURCE_BY_KIND[item.lead.kind]
        decision = self.budget.can_afford(resource)
        if decision.allowed:
            return None

        self.budget.refuse()
        return ScoredLead(
            lead=item.lead,
            score=item.score,
            # Not PRUNE: this lead was judged worth following and the run
            # could not pay for it. Reporting it as pruned would hide that
            # the investigation was cut short rather than completed.
            decision=Decision.DEFER,
            factors=item.factors,
            prune_reason=PruneReason.BUDGET,
            explanation=decision.reason,
        )


def _refused(lead: Lead, reason: PruneReason, explanation: str) -> ScoredLead:
    """A lead refused before scoring, with no score to argue with."""
    return ScoredLead(
        lead=lead,
        score=0.0,
        decision=Decision.PRUNE,
        prune_reason=reason,
        explanation=explanation,
    )


def _strength(lead: Lead) -> tuple[float, int]:
    """How firm a lead's link to the subject is, for choosing between duplicates.

    Identity relevance first, then support. Two leads at the same relevance
    are separated by how much evidence stands behind them.
    """
    return (lead.identity_relevance, len(lead.evidence_ids))
