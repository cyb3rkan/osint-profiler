"""Rebuilding the investigation's route from stored state (§48).

The tree is derived rather than logged, and that is a deliberate trade worth
stating. Logging it during the run would record the route exactly — every lead
followed, in order, with its parent. It would also mean the record only exists
for runs that happened after the logging was added, and a resumed or imported
investigation would have no tree at all.

Deriving it means the tree is available for anything in the store, at the cost
of one link: stored evidence names its collector but not which seed set that
collector going. That link is declared in `tree.py` rather than guessed, and
anything it cannot account for is reported as unattributed. An honest gap in a
tree that always exists is worth more than a perfect tree that usually does
not.

Nothing here re-decides anything. Expansion verdicts come from §27, entity
membership from the evidence each entity already cites, and reliability from
what the collector recorded. This module arranges; it does not judge.
"""

from __future__ import annotations

from collections import defaultdict

from osint_profiler.core.expansion.model import ExpansionPlan
from osint_profiler.core.models import Entity, Evidence, Investigation
from osint_profiler.core.reporting.tree import (
    Branch,
    BranchKind,
    InvestigationTree,
    collectors_for,
    reliability_note,
)

#: How many evidence records to hang under one source before summarising.
#: A run that fetched two hundred pages would otherwise print two hundred
#: lines under one collector, and a tree nobody can scroll through is a tree
#: nobody audits.
MAX_EVIDENCE_PER_SOURCE = 5

#: How many entities to list under one evidence record, for the same reason.
MAX_ENTITIES_PER_EVIDENCE = 3


def build_tree(
    investigation: Investigation,
    *,
    evidence: list[Evidence],
    entities: list[Entity],
    plan: ExpansionPlan | None = None,
) -> InvestigationTree:
    """Trace how this investigation got from its seeds to its findings.

    `plan` is the expansion verdict from §27, when the caller has one. Without
    it the tree still shows seed → source → evidence → entity; the onward
    branch is simply absent rather than invented, because a lead nobody
    recorded deciding on is not a decision this module can report.
    """
    tree = InvestigationTree()

    by_collector = _evidence_by_collector(evidence)
    entities_by_evidence = _entities_by_evidence(entities)
    claimed: set[str] = set()

    for seed in investigation.seeds:
        reachable = collectors_for(seed)
        sources = sorted(name for name in reachable if name in by_collector)

        root = Branch(
            kind=BranchKind.SEED,
            label=seed.value,
            detail=seed.seed_type.value,
        )

        if not sources:
            # A dead input: nothing that ran could act on it. Visible rather
            # than silent, because an operator who supplied a seed and saw no
            # findings needs to know whether nothing was found or nothing was
            # asked.
            root.note = "nothing acted on this seed"
            tree.barren_seeds.append(seed.value)
            tree.roots.append(root)
            continue

        for collector in sources:
            items = by_collector[collector]
            claimed.update(item.id for item in items)
            root.add(
                _source_branch(collector, items, entities_by_evidence)
            )

        tree.roots.append(root)

    tree.unattributed = _unattributed(evidence, claimed)

    if plan is not None:
        tree.roots.append(_expansion_branch(plan))

    return tree


def _source_branch(
    collector: str,
    items: list[Evidence],
    entities_by_evidence: dict[str, list[Entity]],
) -> Branch:
    """One collector, and what it produced."""
    branch = Branch(
        kind=BranchKind.SOURCE,
        label=collector,
        detail=f"{len(items)} observation(s)",
    )

    for item in items[:MAX_EVIDENCE_PER_SOURCE]:
        branch.add(_evidence_branch(item, entities_by_evidence))

    remaining = len(items) - MAX_EVIDENCE_PER_SOURCE
    if remaining > 0:
        # Counted rather than dropped: a reader must not mistake the cap for
        # the collector having produced only what is shown.
        branch.add(
            Branch(
                kind=BranchKind.EVIDENCE,
                label=f"… and {remaining} more observation(s)",
                note="not shown",
            )
        )

    return branch


def _evidence_branch(
    item: Evidence, entities_by_evidence: dict[str, list[Entity]]
) -> Branch:
    """One observation, and what it resolved to."""
    branch = Branch(
        kind=BranchKind.EVIDENCE,
        label=item.normalized_value,
        detail=item.source_url or item.source_type,
        note=reliability_note(item.source_reliability),
        confidence=round(item.confidence.score, 3),
        evidence_ids=(item.id,),
    )

    resolved = entities_by_evidence.get(item.id, [])
    for entity in resolved[:MAX_ENTITIES_PER_EVIDENCE]:
        branch.add(
            Branch(
                kind=BranchKind.ENTITY,
                label=entity.name,
                detail=entity.entity_type,
                confidence=round(entity.confidence.score, 3),
                evidence_ids=tuple(entity.evidence_ids),
            )
        )

    remaining = len(resolved) - MAX_ENTITIES_PER_EVIDENCE
    if remaining > 0:
        branch.add(
            Branch(
                kind=BranchKind.ENTITY,
                label=f"… and {remaining} more entity(s)",
                note="not shown",
            )
        )

    return branch


def _expansion_branch(plan: ExpansionPlan) -> Branch:
    """What the run decided to do with what it found.

    Pruned and deferred leads are shown beside followed ones rather than
    filtered out. §27 records why each was set aside, and that record is the
    whole reason an operator can ask "what did this run throw away, and was it
    right to?" — a tree showing only what was followed answers a question
    nobody asked.
    """
    branch = Branch(
        kind=BranchKind.LEAD,
        label="onward research",
        detail=f"{plan.considered} lead(s) considered",
    )

    for scored in plan.expand:
        branch.add(
            Branch(
                kind=BranchKind.LEAD,
                label=scored.lead.describe(),
                detail=f"score {scored.score:.2f}",
                note="followed",
                confidence=round(scored.score, 3),
                evidence_ids=tuple(scored.lead.evidence_ids),
            )
        )

    for scored in plan.deferred:
        # Distinct from pruned: this one was worth following and could not be
        # afforded, which says the run was cut short rather than finished.
        branch.add(
            Branch(
                kind=BranchKind.LEAD,
                label=scored.lead.describe(),
                detail=f"score {scored.score:.2f}",
                note="deferred — ran out of budget",
                confidence=round(scored.score, 3),
            )
        )

    for scored in plan.pruned:
        reason = (
            scored.prune_reason.value
            if scored.prune_reason is not None
            else "not worth following"
        )
        branch.add(
            Branch(
                kind=BranchKind.LEAD,
                label=scored.lead.describe(),
                detail=f"score {scored.score:.2f}",
                note=f"pruned — {reason}",
                confidence=round(scored.score, 3),
            )
        )

    return branch


def _evidence_by_collector(
    evidence: list[Evidence],
) -> dict[str, list[Evidence]]:
    """Group observations by what produced them."""
    grouped: dict[str, list[Evidence]] = defaultdict(list)
    for item in evidence:
        grouped[item.collector].append(item)
    return dict(grouped)


def _entities_by_evidence(entities: list[Entity]) -> dict[str, list[Entity]]:
    """Index entities by each evidence record they cite."""
    grouped: dict[str, list[Entity]] = defaultdict(list)
    for entity in entities:
        for evidence_id in entity.evidence_ids:
            grouped[evidence_id].append(entity)
    return dict(grouped)


def _unattributed(evidence: list[Evidence], claimed: set[str]) -> dict[str, int]:
    """Observations no seed can account for, counted by source.

    Not an error and not hidden. Evidence arrives this way legitimately — an
    expansion hop reaches a collector no seed could have started — and the
    honest report is that the tree cannot show where it came in, rather than
    attaching it to whichever seed looks plausible.
    """
    counts: dict[str, int] = defaultdict(int)
    for item in evidence:
        if item.id not in claimed:
            counts[item.collector] += 1
    return dict(sorted(counts.items()))
