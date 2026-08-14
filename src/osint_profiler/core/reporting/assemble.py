"""Building a dashboard from stored investigation state (§47).

The whole module is one function and its helpers, and the reason it exists
separately from `dashboard.py` is dependency direction: the dataclasses there
know nothing about storage, so they can be constructed in a test, returned by
an API handler, or assembled from a live run without dragging a database in.

The ordering below is not arbitrary. Contradictions are derived first and
handed to the gap engine rather than each deriving its own, because §24 already
owns the question of what conflicts and a second opinion from §25 would let the
two commands disagree. The same rule applies throughout: every engine is called
once, and nothing here re-decides what an engine already decided.
"""

from __future__ import annotations

from collections import Counter

from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.exposure.derive import derive_implications
from osint_profiler.core.exposure.engine import score_exposure
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.graph.model import NodeType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import (
    Entity,
    Evidence,
    Investigation,
    Relation,
    VerificationState,
)
from osint_profiler.core.reporting.dashboard import (
    Dashboard,
    EvidenceBreakdown,
    IdentityStanding,
)
from osint_profiler.core.timeline.service import TimelineBuilder


def build_dashboard(
    investigation: Investigation,
    *,
    evidence: list[Evidence],
    entities: list[Entity],
    relations: list[Relation],
    known_collectors: list[str] | None = None,
) -> Dashboard:
    """Gather everything one investigation can say about itself.

    `known_collectors` is the roster this investigation's depth would run. It
    is passed in rather than looked up so that the caller's own view of which
    collectors were in play — narrowed by `--collector`, say — is what gets
    reported. Without it, no collector can be called silent, since nothing
    would know which ones were expected.
    """
    graph = build_graph(
        investigation,
        evidence=evidence,
        entities=entities,
        relations=relations,
    )

    # Derived once and shared: §24 owns what conflicts, and §25 reads its
    # verdict rather than forming a second one.
    contradictions = ContradictionEngine().analyse(claims_from_graph(graph))
    gaps = GapEngine().analyse(
        graph, evidence=evidence, contradictions=contradictions
    )
    exposure = score_exposure(graph, evidence_count=len(evidence))

    return Dashboard(
        investigation=investigation,
        identity=_identity_standing(investigation, graph),
        evidence=_evidence_breakdown(evidence),
        graph=graph.summary(),
        gaps=gaps,
        contradictions=contradictions,
        exposure=exposure,
        implications=derive_implications(exposure),
        timeline=TimelineBuilder().from_graph(graph, evidence),
        silent_collectors=_silent_collectors(evidence, known_collectors),
    )


def _identity_standing(
    investigation: Investigation, graph: KnowledgeGraph
) -> IdentityStanding:
    """How firmly the investigation knows who it is about.

    Confidence comes from the best-supported person node rather than from an
    average over all of them. Averaging would let a well-established subject be
    dragged down by a namesake the collectors picked up in passing — and worse,
    it would hide that the namesake exists. `candidates` reports that instead,
    where it stays visible.
    """
    people = graph.nodes(node_type=NodeType.PERSON)

    if not people:
        return IdentityStanding(status=investigation.status)

    best = max(people, key=lambda node: node.confidence.score)

    return IdentityStanding(
        status=investigation.status,
        confidence=round(best.confidence.score, 3),
        is_resolved=True,
        candidates=len(people),
    )


def _evidence_breakdown(evidence: list[Evidence]) -> EvidenceBreakdown:
    """Count observations by how firmly each is held."""
    counts = Counter(item.verification_state for item in evidence)

    return EvidenceBreakdown(
        total=len(evidence),
        verified=counts[VerificationState.VERIFIED],
        unverified=counts[VerificationState.UNVERIFIED],
        conflicting=counts[VerificationState.CONFLICTING],
        weak=counts[VerificationState.WEAK],
    )


def _silent_collectors(
    evidence: list[Evidence], known: list[str] | None
) -> list[str]:
    """Collectors that were expected but produced nothing.

    §24's distinction, applied to sources: a collector that ran and found
    nothing and a collector that never ran leave the same absence in every
    count, and only naming them separates the two. Without a roster to compare
    against, nothing can be called silent — an empty list here means "we do
    not know what was expected", not "every source spoke".
    """
    if not known:
        return []

    heard = {item.collector for item in evidence}
    return sorted(name for name in known if name not in heard)
