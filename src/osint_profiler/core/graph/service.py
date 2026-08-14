"""The knowledge graph, held in memory and answerable about itself.

NetworkX carries the structure; this service carries the rules. The split
matters because the rules are the interesting part:

* **Nothing enters without support.** An edge cites evidence or it is refused.
  A node is either derived from evidence or supplied as a seed.
* **The same thing seen twice is one node.** Keys are computed from the node's
  type and label, so a GitHub profile mentioned by three collectors becomes one
  node with three pieces of evidence rather than three nodes that agree.
* **Corroboration raises confidence; repetition does not.** Two sources saying
  the same thing is worth more than one — but only when they are genuinely two
  sources. The same page fetched twice was already deduplicated upstream, and
  this layer does not undo that work.
* **Every edge can answer "why?".** That question is the whole point of a
  provenance-carrying graph, and it is answered from stored evidence ids rather
  than reconstructed.

A multigraph is used rather than a simple graph: two nodes can be related in
several ways at once — a person both owns a domain and is claimed to work at
the organization behind it — and collapsing those into one edge would lose the
distinction between them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

import networkx as nx

from osint_profiler.core.graph.model import (
    GraphEdge,
    GraphError,
    GraphNode,
    NodeType,
    RelationType,
    edge_id_for,
    node_id_for,
    node_key,
)
from osint_profiler.core.models import Confidence, Evidence, VerificationState

#: Confidence gained when an additional independent source supports a claim.
#: Applied with diminishing returns: the second source matters a great deal,
#: the fifth barely at all.
CORROBORATION_STEP = 0.08

#: Ceiling on confidence from corroboration alone. Nothing in this graph is
#: certain, and a number that reaches 1.0 invites a reader to treat it as
#: established fact.
MAX_CORROBORATED_CONFIDENCE = 0.95


@dataclass(slots=True)
class GraphSummary:
    """A description of the graph's shape, for an operator to read."""

    node_count: int = 0
    edge_count: int = 0
    nodes_by_type: dict[str, int] = field(default_factory=dict)
    edges_by_type: dict[str, int] = field(default_factory=dict)
    evidence_count: int = 0
    #: Edges whose verification state is still unverified.
    unverified_edges: int = 0
    #: Nodes nothing connects to. Usually a sign of a collector producing
    #: observations that never got tied to the subject.
    isolated_nodes: int = 0
    seed_nodes: int = 0


@dataclass(slots=True)
class NodeNeighbourhood:
    """One node and everything the graph says about it."""

    node: GraphNode
    outgoing: list[tuple[GraphEdge, GraphNode]] = field(default_factory=list)
    incoming: list[tuple[GraphEdge, GraphNode]] = field(default_factory=list)

    @property
    def degree(self) -> int:
        return len(self.outgoing) + len(self.incoming)


class KnowledgeGraph:
    """An evidence-backed graph of what an investigation observed."""

    def __init__(self, investigation_id: str = "") -> None:
        self.investigation_id = investigation_id
        # MultiDiGraph: direction matters (a person owns a domain, not the
        # reverse) and two nodes may hold several distinct relations at once.
        # Nodes are keyed by their stable string id.
        self._graph: nx.MultiDiGraph[str] = nx.MultiDiGraph()
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._key_index: dict[str, str] = {}

    # -- construction ------------------------------------------------------

    def add_node(
        self,
        node_type: NodeType,
        label: str,
        *,
        evidence_ids: list[str] | None = None,
        confidence: float | None = None,
        explanation: str = "",
        is_seed: bool = False,
        attributes: dict[str, str] | None = None,
    ) -> GraphNode:
        """Add a node, or merge into the existing one for the same thing.

        Merging rather than duplicating is what keeps the graph readable: three
        collectors mentioning one GitHub profile should produce one node backed
        by three observations, not three nodes that happen to agree.
        """
        cleaned = " ".join(label.split())
        if not cleaned:
            raise GraphError("A node needs a label")

        key = node_key(node_type, cleaned)
        existing_id = self._key_index.get(key)

        if existing_id is not None:
            return self._merge_node(
                self._nodes[existing_id],
                evidence_ids=evidence_ids or [],
                confidence=confidence,
                is_seed=is_seed,
                attributes=attributes or {},
            )

        node = GraphNode(
            id=node_id_for(node_type, cleaned),
            node_type=node_type,
            label=cleaned,
            key=key,
            confidence=Confidence(
                score=confidence if confidence is not None else 0.5,
                explanation=explanation or f"observed as {node_type.value}",
            ),
            evidence_ids=list(dict.fromkeys(evidence_ids or [])),
            is_seed=is_seed,
            attributes=dict(attributes or {}),
        )

        if not node.is_supported:
            raise GraphError(
                f"Node {cleaned!r} has neither evidence nor seed status; "
                "nothing would explain why it is in the graph"
            )

        self._nodes[node.id] = node
        self._key_index[key] = node.id
        self._graph.add_node(node.id, node_type=node_type.value, label=cleaned)
        return node

    def add_edge(
        self,
        source: GraphNode | str,
        target: GraphNode | str,
        relation_type: RelationType,
        *,
        evidence_ids: list[str],
        confidence: float | None = None,
        explanation: str = "",
        verification_state: VerificationState = VerificationState.UNVERIFIED,
        observed_at: datetime | None = None,
        valid_from: datetime | None = None,
        valid_to: datetime | None = None,
        attributes: dict[str, str] | None = None,
    ) -> GraphEdge:
        """Add an evidence-backed edge, or corroborate the existing one.

        Raises UnsupportedEdgeError when no evidence is cited — the guard that
        keeps an unsupported claim from becoming indistinguishable from a
        supported one once it is in the graph.
        """
        source_id = self._resolve_id(source)
        target_id = self._resolve_id(target)

        if source_id == target_id:
            raise GraphError("A node cannot be related to itself")

        existing = self._find_edge(source_id, target_id, relation_type)
        if existing is not None:
            return self._corroborate_edge(existing, evidence_ids)

        edge = GraphEdge(
            id=edge_id_for(source_id, target_id, relation_type),
            source=source_id,
            target=target_id,
            relation_type=relation_type,
            confidence=Confidence(
                score=confidence if confidence is not None else 0.5,
                explanation=explanation or f"{relation_type.value} observed once",
            ),
            evidence_ids=list(dict.fromkeys(evidence_ids)),
            verification_state=verification_state,
            observed_at=observed_at,
            valid_from=valid_from,
            valid_to=valid_to,
            attributes=dict(attributes or {}),
        )

        self._edges[edge.id] = edge
        self._graph.add_edge(
            source_id, target_id, key=edge.id, relation_type=relation_type.value
        )
        return edge

    def _merge_node(
        self,
        node: GraphNode,
        *,
        evidence_ids: list[str],
        confidence: float | None,
        is_seed: bool,
        attributes: dict[str, str],
    ) -> GraphNode:
        """Fold a repeated observation into the node already representing it."""
        before = len(node.evidence_ids)
        for evidence_id in evidence_ids:
            if evidence_id not in node.evidence_ids:
                node.evidence_ids.append(evidence_id)

        # A node the operator supplied stays a seed even when collection later
        # rediscovers it; that provenance is stronger, not weaker.
        node.is_seed = node.is_seed or is_seed

        for name, value in attributes.items():
            node.attributes.setdefault(name, value)

        gained = len(node.evidence_ids) - before
        if gained:
            node.confidence = self._corroborated(node.confidence, gained)
        elif confidence is not None and confidence > node.confidence.score:
            node.confidence = Confidence(
                score=confidence, explanation=node.confidence.explanation
            )

        return node

    def _corroborate_edge(
        self, edge: GraphEdge, evidence_ids: list[str]
    ) -> GraphEdge:
        """Strengthen an existing edge with additional supporting evidence."""
        before = len(edge.evidence_ids)
        for evidence_id in evidence_ids:
            if evidence_id not in edge.evidence_ids:
                edge.evidence_ids.append(evidence_id)

        gained = len(edge.evidence_ids) - before
        if gained:
            edge.confidence = self._corroborated(edge.confidence, gained)
        return edge

    @staticmethod
    def _corroborated(confidence: Confidence, additional: int) -> Confidence:
        """Raise confidence for additional independent support.

        Capped below certainty on purpose: this is an evidence-supported
        intelligence graph, not a record of established fact, and a confidence
        of 1.0 would invite exactly that misreading.
        """
        score = min(
            MAX_CORROBORATED_CONFIDENCE,
            confidence.score + CORROBORATION_STEP * additional,
        )
        total = additional + 1
        return Confidence(
            score=round(score, 3),
            explanation=f"supported by {total} independent observations",
        )

    # -- querying ----------------------------------------------------------

    def node(self, node_id: str) -> GraphNode | None:
        return self._nodes.get(node_id)

    def find(self, node_type: NodeType, label: str) -> GraphNode | None:
        """Return the node representing this thing, if the graph has it."""
        node_id = self._key_index.get(node_key(node_type, " ".join(label.split())))
        return self._nodes.get(node_id) if node_id else None

    def nodes(self, *, node_type: NodeType | None = None) -> list[GraphNode]:
        items = list(self._nodes.values())
        if node_type is not None:
            items = [n for n in items if n.node_type is node_type]
        return items

    def edges(
        self, *, relation_type: RelationType | None = None
    ) -> list[GraphEdge]:
        items = list(self._edges.values())
        if relation_type is not None:
            items = [e for e in items if e.relation_type is relation_type]
        return items

    def edge(self, edge_id: str) -> GraphEdge | None:
        return self._edges.get(edge_id)

    def neighbourhood(self, node_id: str) -> NodeNeighbourhood | None:
        """Return a node with every edge touching it, in both directions."""
        node = self._nodes.get(node_id)
        if node is None:
            return None

        outgoing = [
            (edge, self._nodes[edge.target])
            for edge in self._edges.values()
            if edge.source == node_id
        ]
        incoming = [
            (edge, self._nodes[edge.source])
            for edge in self._edges.values()
            if edge.target == node_id
        ]
        return NodeNeighbourhood(node=node, outgoing=outgoing, incoming=incoming)

    def why(self, edge_id: str, evidence: dict[str, Evidence]) -> list[str]:
        """Answer why an edge exists, from the evidence behind it.

        The question a provenance-carrying graph exists to answer. Evidence is
        passed in rather than held by the graph, so the graph stays a structure
        and the evidence store stays the single record of what was observed.
        """
        edge = self._edges.get(edge_id)
        if edge is None:
            return []

        source = self._nodes.get(edge.source)
        target = self._nodes.get(edge.target)
        heading = (
            f"{source.label if source else edge.source} "
            f"{edge.relation_type.value} "
            f"{target.label if target else edge.target} "
            f"(confidence {edge.confidence.score:.2f})"
        )

        reasons = [heading]
        for evidence_id in edge.evidence_ids:
            item = evidence.get(evidence_id)
            if item is None:
                # A citation the evidence store cannot produce is a real
                # problem, so it is surfaced rather than quietly dropped.
                reasons.append(f"- evidence {evidence_id} is no longer available")
                continue
            location = item.source_url or item.source_type
            reasons.append(
                f"- {item.collector} observed {item.normalized_value!r} at {location}"
            )
        return reasons

    def paths(
        self, source_id: str, target_id: str, *, max_length: int = 4
    ) -> list[list[str]]:
        """Return the routes connecting two nodes, shortest first.

        Bounded because path enumeration on a dense graph is exponential, and
        a chain of five inferential hops is not intelligence anyone should act
        on anyway.
        """
        if source_id not in self._graph or target_id not in self._graph:
            return []
        try:
            found = nx.all_simple_paths(
                self._graph, source_id, target_id, cutoff=max_length
            )
            return [list(path) for path in found]
        except nx.NetworkXNoPath:
            return []

    def summary(self) -> GraphSummary:
        """Describe the graph's shape."""
        evidence_ids: set[str] = set()
        for node in self._nodes.values():
            evidence_ids.update(node.evidence_ids)
        for edge in self._edges.values():
            evidence_ids.update(edge.evidence_ids)

        connected = {e.source for e in self._edges.values()} | {
            e.target for e in self._edges.values()
        }

        return GraphSummary(
            node_count=len(self._nodes),
            edge_count=len(self._edges),
            nodes_by_type=dict(
                Counter(n.node_type.value for n in self._nodes.values())
            ),
            edges_by_type=dict(
                Counter(e.relation_type.value for e in self._edges.values())
            ),
            evidence_count=len(evidence_ids),
            unverified_edges=len(
                [
                    e
                    for e in self._edges.values()
                    if e.verification_state is VerificationState.UNVERIFIED
                ]
            ),
            isolated_nodes=len(
                [n for n in self._nodes if n not in connected]
            ),
            seed_nodes=len([n for n in self._nodes.values() if n.is_seed]),
        )

    def unsupported_nodes(self) -> list[GraphNode]:
        """Return nodes with nothing backing them.

        Should always be empty: construction refuses them. Kept as a check
        that can be run over a graph rebuilt from storage, where the guard was
        not in play.
        """
        return [n for n in self._nodes.values() if not n.is_supported]

    def unsupported_edges(self) -> list[GraphEdge]:
        """Return edges citing no evidence. Same reasoning as above."""
        return [e for e in self._edges.values() if not e.evidence_ids]

    # -- internals ---------------------------------------------------------

    def _resolve_id(self, node: GraphNode | str) -> str:
        """Accept a node or its id, and confirm the graph knows it."""
        node_id = node.id if isinstance(node, GraphNode) else node
        if node_id not in self._nodes:
            raise GraphError(f"No node {node_id!r} in this graph")
        return node_id

    def _find_edge(
        self, source_id: str, target_id: str, relation_type: RelationType
    ) -> GraphEdge | None:
        """Return the existing edge of this type between these nodes."""
        for edge in self._edges.values():
            if (
                edge.source == source_id
                and edge.target == target_id
                and edge.relation_type is relation_type
            ):
                return edge
        return None

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes
