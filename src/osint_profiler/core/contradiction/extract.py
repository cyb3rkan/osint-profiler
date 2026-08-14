"""Turning graph relations into the claims the engine compares.

The engine works on `Claim` objects, and the graph holds edges. This module is
the join between them, and it is deliberately thin: it reads what the graph
already recorded — the value, the evidence, the validity window, the
confidence — and reshapes it. It computes nothing.

That thinness matters. A module here that could infer a date or strengthen a
claim would be inventing the very inputs the contradiction engine is supposed
to reason over, and its conclusions would then be circular.

Only relations whose disagreement means something are extracted. Two
`OWNS_PROFILE` edges are not a conflict in any reading, so turning them into
claims would only give the engine work to do before it decided the same thing.
"""

from __future__ import annotations

from datetime import datetime

from osint_profiler.core.contradiction.model import Claim
from osint_profiler.core.graph.model import RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.timeline.model import TimeBasis, TimePoint, utc
from osint_profiler.core.timeline.service import infer_precision

#: Relations worth checking for contradictions, mapped to the attribute name
#: the engine knows. Everything absent from this map is multi-valued in a way
#: that makes disagreement meaningless.
ATTRIBUTE_BY_RELATION: dict[RelationType, str] = {
    RelationType.CLAIMS_LOCATION: "location",
    RelationType.CLAIMS_EMPLOYER: "employer",
    RelationType.CLAIMS_EDUCATION: "education",
    RelationType.MEMBER_OF: "membership",
    RelationType.HAS_EMAIL: "email",
    RelationType.USES_ALIAS: "username",
    RelationType.OWNS_DOMAIN: "domain",
    RelationType.USES_TECHNOLOGY: "technology",
}


def claims_from_graph(graph: KnowledgeGraph) -> list[Claim]:
    """Extract the claims a graph makes about its subject.

    Claims are read per source node, so two different people in one graph do
    not have their attributes compared against each other. Doing that would
    report every two-person graph as riddled with contradictions.
    """
    claims: list[Claim] = []

    for edge in graph.edges():
        attribute = ATTRIBUTE_BY_RELATION.get(edge.relation_type)
        if attribute is None:
            continue

        target = graph.node(edge.target)
        if target is None:
            continue

        claims.append(
            Claim(
                # Namespaced by subject so claims about two different people
                # are never compared with each other.
                attribute=_namespaced(edge.source, attribute),
                value=target.label,
                evidence_ids=list(edge.evidence_ids),
                confidence=edge.confidence.score,
                valid_from=_point(edge.valid_from, TimeBasis.VALID_FROM),
                valid_to=_point(edge.valid_to, TimeBasis.VALID_TO),
            )
        )

    return claims


def _namespaced(subject_id: str, attribute: str) -> str:
    return f"{subject_id}::{attribute}"


def _point(moment: datetime | None, basis: TimeBasis) -> TimePoint | None:
    """Wrap a stored datetime as a time point, preserving its precision."""
    if moment is None:
        return None

    aware = utc(moment)
    return TimePoint(when=aware, basis=basis, precision=infer_precision(aware))
