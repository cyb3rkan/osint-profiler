"""Where leads come from.

Two sources, and the difference between them is the difference between
following what we found and going after what we are missing.

**From the graph.** A node the investigation reached but has not yet worked
from: a username nobody looked up, a domain nobody queried, a website nobody
fetched. These leads inherit their factors from the node — a node the graph
holds at 0.4 confidence produces a lead at 0.4, and inflating it here would let
a thin observation licence a firm expansion.

**From the gaps.** An area the investigation reached nothing in. These are
searches rather than fetches, because a gap by definition has no target to
fetch, and they carry lower identity relevance for the same reason: a query
built from a name will return other people with that name, and the ambiguity is
real rather than pessimism.

Nothing here computes a factor it could instead read. That restriction is what
keeps the expansion engine's decisions traceable to observations: a derivation
layer free to invent confidence would be manufacturing the inputs to its own
reasoning.
"""

from __future__ import annotations

from osint_profiler.core.expansion.model import Lead, LeadKind
from osint_profiler.core.gaps.model import GapKind, GapPriority, GapReport
from osint_profiler.core.graph.model import GraphNode, NodeType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import SourceReliability

#: Node types worth working from, and what following one would do. A node type
#: absent here is one nothing can act on: an ORGANIZATION is a fact about the
#: subject, not somewhere to go.
LEAD_KIND_BY_NODE: dict[NodeType, LeadKind] = {
    NodeType.USERNAME: LeadKind.USERNAME,
    NodeType.DOMAIN: LeadKind.DOMAIN,
    NodeType.WEBSITE: LeadKind.FETCH_URL,
    NodeType.PROFILE: LeadKind.PROFILE,
    NodeType.DOCUMENT: LeadKind.DOCUMENT,
}

#: What following a lead of each kind costs, roughly, on a 0–1 scale. Relative
#: rather than absolute: the budget engine holds the real accounting, and these
#: only need to rank a username sweep above a single page fetch.
COST_BY_KIND: dict[LeadKind, float] = {
    LeadKind.FETCH_URL: 0.1,
    LeadKind.PROFILE: 0.1,
    LeadKind.DOCUMENT: 0.2,
    LeadKind.DOMAIN: 0.2,
    LeadKind.SEARCH: 0.3,
    LeadKind.USERNAME: 0.5,
    LeadKind.IMAGE: 0.1,
}

#: How much a seed-supplied node is trusted to be about the subject. Seeds are
#: the operator's own assertion, which is the firmest link the platform has.
SEED_RELEVANCE = 0.95

#: How well supported a seed counts as. Matched to the confidence the graph
#: builder gives a seed node, so the two layers cannot drift into disagreeing
#: about how much an operator's own assertion is worth.
SEED_CONFIDENCE = 0.9

#: Information gain for a node nothing has been derived from yet. High because
#: an unworked node is, by construction, one whose contents we do not have.
UNWORKED_GAIN = 0.8

#: Information gain for a search aimed at an area with nothing in it.
UNKNOWN_AREA_GAIN = 0.7

#: Identity relevance for a search built from what we know about the subject.
#: Well below a node's, because a query returns whoever matches it, and other
#: people with the same name are among them.
SEARCH_RELEVANCE = 0.5

#: Ambiguity carried by a name-based search, for the same reason.
SEARCH_AMBIGUITY = 0.3

#: Identity relevance for a collected node that carries a seed's own value —
#: a profile at the handle the operator supplied, a domain named in it. Below a
#: seed's, because the platform observed this rather than being told it, but
#: above a node whose only link to the subject is that it turned up in the same
#: run.
#:
#: This exists because identity relevance used to be read from
#: `node.confidence.score` — the same value already used as evidence
#: confidence, which the scorer then multiplies by it. One signal was being
#: squared. Confidence answers "is this observation right"; relevance answers
#: "is it about the subject at all". They are different questions and a node
#: can score very differently on them: a GitHub profile at the operator's own
#: handle is firmly relevant while remaining, correctly, low-confidence — the
#: collector cannot establish that the handle's owner is the subject.
DERIVED_SEED_RELEVANCE = 0.75

#: Floor for a collected node with no seed value in it. Deliberately cautious:
#: appearing in the same run is not evidence of belonging to the subject, and
#: treating it as such is how an investigation drifts onto someone else.
#:
#: A floor rather than a fixed value. A node the graph is confident about —
#: a website an entity is recorded as owning, say — is more likely to be about
#: the subject than a bare mention, and flattening the two would throw away a
#: signal the graph already has. What the floor prevents is the opposite error:
#: a thin observation scoring itself down to nothing on relevance as well as
#: confidence, which is the squaring this constant exists to stop.
DERIVED_RELEVANCE = 0.4


def leads_from_graph(
    graph: KnowledgeGraph, *, depth: int = 1, worked: set[str] | None = None
) -> list[Lead]:
    """Leads for graph nodes nothing has been derived from yet.

    `worked` names the node keys already followed. Passed in rather than
    inferred from the graph's shape: a node with no outgoing edges may have
    been followed and found nothing, and treating that as unworked would make
    the investigation redo it every round.
    """
    already = worked or set()
    seed_values = _seed_values(graph)
    leads: list[Lead] = []

    for node in graph.nodes():
        kind = LEAD_KIND_BY_NODE.get(node.node_type)
        if kind is None or node.key in already:
            continue

        leads.append(
            Lead(
                kind=kind,
                target=node.label,
                origin=_origin_of(node),
                evidence_ids=list(node.evidence_ids),
                # Read from the node rather than computed: a thin observation
                # must not licence a firm expansion. A seed is the exception —
                # it carries the operator's own assertion, which is firmer
                # than anything collection produces.
                evidence_confidence=(
                    SEED_CONFIDENCE if node.is_seed else node.confidence.score
                ),
                identity_relevance=_relevance_of(node, seed_values),
                information_gain=UNWORKED_GAIN,
                source_reliability=(
                    SourceReliability.HIGH if node.is_seed else SourceReliability.MEDIUM
                ),
                cost=COST_BY_KIND[kind],
                depth=0 if node.is_seed else depth,
                is_seed=node.is_seed,
            )
        )

    return leads


def _seed_values(graph: KnowledgeGraph) -> set[str]:
    """The values the operator asserted, lowercased for comparison."""
    return {
        node.label.strip().lower() for node in graph.nodes() if node.is_seed
    } - {""}


def _relevance_of(node: GraphNode, seed_values: set[str]) -> float:
    """How firmly this node belongs to the subject rather than to the run.

    Computed from whether the node carries a seed's value, not from its
    confidence score. The two answer different questions — confidence is how
    sure we are the observation is right, relevance is whether it is about the
    subject at all — and using one number for both squares a single signal.

    Substring matching is used deliberately and only in this direction: a
    profile URL contains the handle it belongs to, and a domain named in a
    seed's page contains nothing of the seed. That asymmetry is the signal.
    Nothing is merged on this basis — it decides what is worth reading next,
    never who someone is.
    """
    if node.is_seed:
        return SEED_RELEVANCE

    label = node.label.strip().lower()
    if any(value in label for value in seed_values):
        return DERIVED_SEED_RELEVANCE

    # The graph's own confidence, floored. A node the graph is sure about is
    # more likely to be about the subject than a bare mention, and the floor
    # keeps a thin one from being penalised twice for the same weakness.
    return max(DERIVED_RELEVANCE, node.confidence.score)


def leads_from_gaps(
    report: GapReport, *, subject: str, depth: int = 1
) -> list[Lead]:
    """Searches aimed at the areas an investigation reached nothing in.

    Only unknowns produce leads. A weak or unverified finding wants a second
    source, which is a verification task rather than an expansion, and an
    unresolved conflict wants a date rather than more of the same.
    """
    if not subject.strip():
        return []

    leads: list[Lead] = []

    for gap in report.gaps:
        if gap.kind is not GapKind.UNKNOWN:
            continue

        leads.append(
            Lead(
                kind=LeadKind.SEARCH,
                target=f"{subject} {gap.area.replace('_', ' ')}",
                origin=f"no {gap.area.replace('_', ' ')} evidence found",
                # Deliberately unsupported: a gap is the absence of evidence,
                # so a lead derived from one cites none. The scorer's
                # unsupported penalty applies, which is correct — this is a
                # guess about where to look.
                evidence_confidence=_confidence_of(gap.priority),
                identity_relevance=SEARCH_RELEVANCE,
                information_gain=UNKNOWN_AREA_GAIN,
                source_reliability=SourceReliability.MEDIUM,
                cost=COST_BY_KIND[LeadKind.SEARCH],
                ambiguity=SEARCH_AMBIGUITY,
                depth=depth,
            )
        )

    return leads


def _confidence_of(priority: GapPriority) -> float:
    """How much a gap's priority argues for spending a search on it.

    A high-priority gap is one whose absence undermines the rest of the
    picture, which is a reason to look — not evidence that looking will work.
    """
    return {
        GapPriority.HIGH: 0.8,
        GapPriority.MEDIUM: 0.6,
        GapPriority.LOW: 0.4,
    }[priority]


def _origin_of(node: GraphNode) -> str:
    """Say where a lead came from, in a line an operator can read."""
    if node.is_seed:
        return "supplied as a seed"
    return f"{node.node_type.value} observed in the graph"
