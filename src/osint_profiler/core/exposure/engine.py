"""Scoring what a run found, from the graph it built.

Every dimension is computed from nodes and edges that exist, and each carries
the evidence ids behind it. Nothing is estimated: a dimension the graph cannot
speak to is reported as unexamined rather than scored zero, because those are
different facts and only one of them is reassuring.

The arithmetic is deliberately simple — counts against small ceilings, no
weighting between dimensions. A weighted score implies the weights mean
something, and any weighting here would encode a claim about which exposures
matter most to a person the platform has never met. The subject is better
placed to decide that than a table of coefficients.
"""

from __future__ import annotations

from osint_profiler.core.exposure.model import (
    Dimension,
    DimensionScore,
    ExposureReport,
)
from osint_profiler.core.graph.model import (
    GraphEdge,
    GraphNode,
    NodeType,
    RelationType,
)
from osint_profiler.core.graph.service import KnowledgeGraph

#: Node counts at which a dimension is considered fully exposed. Small,
#: because these are counts of distinct public facts about one person: two
#: platforms carrying the same handle is already the finding, and a ceiling of
#: ten would make a real exposure look like a rounding error.
#: Some dimensions are binary — a name is readable or it is not, and there is
#: no such thing as a second name making it more readable. Those get a ceiling
#: of one occurrence but a score below 1.0, because a single corroborating
#: source is not the same as the fact being unavoidable. `BINARY_SCORE` is what
#: they score when present.
FULL_AT: dict[Dimension, int] = {
    Dimension.IDENTITY: 1,
    Dimension.HANDLE_REUSE: 4,
    Dimension.AFFILIATION: 2,
    Dimension.LOCATION: 1,
    Dimension.WORK: 5,
    Dimension.PRESENCE: 3,
}

#: Dimensions that are present-or-absent rather than accumulating.
_BINARY: frozenset[Dimension] = frozenset({Dimension.IDENTITY, Dimension.LOCATION})

#: What a binary dimension scores when a single source carries it.
#:
#: Deliberately not 1.0. One profile stating a city is a real exposure and a
#: reader should see it, but calling it `broad` claims the fact is
#: everywhere — and a score that reports its firmest possible reading from one
#: observation has nowhere left to go when a second source corroborates it.
BINARY_SCORE = 0.6

#: What a binary dimension scores when more than one source carries it.
BINARY_CORROBORATED_SCORE = 1.0

#: Dimensions where one occurrence is not yet the exposure the dimension
#: describes, and the count has to clear it before anything is reported.
#:
#: Handle reuse is the case that named this: reuse means a handle appears in
#: more than one place, so a single profile is not weak reuse — it is no reuse
#: at all, and scoring it as `limited` would report a finding that has not
#: happened. Presence is the same shape: one website is a website, and
#: "presence" is about a surface spread across more than one place.
MINIMUM_TO_REPORT: dict[Dimension, int] = {
    Dimension.HANDLE_REUSE: 2,
    Dimension.PRESENCE: 2,
}

#: Which node types feed which dimension.
NODES_FOR: dict[Dimension, frozenset[NodeType]] = {
    Dimension.IDENTITY: frozenset({NodeType.PERSON}),
    Dimension.HANDLE_REUSE: frozenset({NodeType.PROFILE, NodeType.USERNAME}),
    Dimension.AFFILIATION: frozenset({NodeType.ORGANIZATION}),
    Dimension.LOCATION: frozenset({NodeType.LOCATION}),
    Dimension.WORK: frozenset({NodeType.PROJECT, NodeType.DOCUMENT}),
    Dimension.PRESENCE: frozenset({NodeType.DOMAIN, NodeType.WEBSITE}),
}

#: Relations that establish a dimension even when the node count is thin. An
#: employer stated on a profile is an affiliation whether or not the graph
#: managed to build an organization node for it.
EDGES_FOR: dict[Dimension, frozenset[RelationType]] = {
    Dimension.AFFILIATION: frozenset(
        {RelationType.CLAIMS_EMPLOYER, RelationType.CLAIMS_EDUCATION}
    ),
    Dimension.LOCATION: frozenset({RelationType.CLAIMS_LOCATION}),
}


def score_exposure(graph: KnowledgeGraph, *, evidence_count: int = 0) -> ExposureReport:
    """Score what this graph makes findable.

    A dimension with nothing behind it goes to `unexamined`, not to a zero.
    The distinction is the report's central honesty: a run that never looked
    at affiliations must not tell someone their employer is not discoverable.
    """
    report = ExposureReport(evidence_count=evidence_count)

    for dimension in Dimension:
        nodes = _nodes_for(graph, dimension)
        edges = _edges_for(graph, dimension)

        if not nodes and not edges:
            report.unexamined.append(dimension)
            continue

        evidence_ids = _evidence_of(nodes, edges)
        if not evidence_ids:
            # Present in the graph but citing nothing — a seed the operator
            # supplied, typically. Not an exposure: the platform was told it
            # rather than finding it, and reporting the operator's own input
            # back to them as a discovery would be circular.
            report.unexamined.append(dimension)
            continue

        count = max(len(nodes), len(edges))

        if count < MINIMUM_TO_REPORT.get(dimension, 1):
            # Below the floor the dimension's own name implies. Not a zero —
            # something was seen, it just is not the thing this dimension
            # describes — so it goes to unexamined rather than reporting a
            # finding that has not happened.
            report.unexamined.append(dimension)
            continue

        if dimension in _BINARY:
            # Counted by corroborating sources rather than by occurrences: a
            # name does not become more readable by being written twice in one
            # place, but two independent sources carrying it is a different
            # fact about how findable it is.
            score = (
                BINARY_CORROBORATED_SCORE
                if len(evidence_ids) > 1
                else BINARY_SCORE
            )
        else:
            score = min(1.0, count / FULL_AT[dimension])

        report.dimensions.append(
            DimensionScore(
                dimension=dimension,
                score=round(score, 3),
                finding=_finding_for(dimension, count, nodes),
                evidence_ids=tuple(sorted(evidence_ids)),
            )
        )

    return report


def _nodes_for(graph: KnowledgeGraph, dimension: Dimension) -> list[GraphNode]:
    """Nodes of the types this dimension counts, excluding seeds.

    Seeds are excluded because they are what the operator already knew. An
    exposure score built partly from its own inputs would rise with how much
    the operator typed in, which measures the operator rather than the web.
    """
    wanted = NODES_FOR[dimension]
    return [
        node
        for node in graph.nodes()
        if node.node_type in wanted and not node.is_seed
    ]


def _edges_for(graph: KnowledgeGraph, dimension: Dimension) -> list[GraphEdge]:
    """Edges that establish this dimension, when any are defined for it."""
    wanted = EDGES_FOR.get(dimension)
    if not wanted:
        return []
    return [edge for edge in graph.edges() if edge.relation_type in wanted]


def _evidence_of(nodes: list[GraphNode], edges: list[GraphEdge]) -> set[str]:
    """Every evidence id backing this dimension."""
    ids: set[str] = set()
    for node in nodes:
        ids.update(node.evidence_ids)
    for edge in edges:
        ids.update(edge.evidence_ids)
    return ids


def _finding_for(
    dimension: Dimension, count: int, nodes: list[GraphNode]
) -> str:
    """What was found, phrased for the person it is about.

    Written as an observation rather than a warning. "Your name is readable
    from a public profile" is something someone can act on; "your name exposes
    you to impersonation" tells them what to be afraid of, which is not this
    module's business and not something the evidence supports.
    """
    if dimension is Dimension.IDENTITY:
        return "a real name is readable from public sources"

    if dimension is Dimension.HANDLE_REUSE:
        if count == 1:
            return "one public profile carries this handle"
        return f"the same handle appears on {count} public profiles"

    if dimension is Dimension.AFFILIATION:
        return "an employer or school is stated publicly"

    if dimension is Dimension.LOCATION:
        return "a place is stated publicly"

    if dimension is Dimension.WORK:
        labels = ", ".join(node.label for node in nodes[:2])
        suffix = f" ({labels}…)" if labels else ""
        return f"{count} piece(s) of attributable public work{suffix}"

    return f"{count} public web presence(s) tied to this identity"
