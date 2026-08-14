"""Rebuilding the runtime graph from what was persisted.

The graph lives in memory during an investigation and in SQLite between them.
This module is the join: it takes stored seeds, entities and relations and
reconstructs a `KnowledgeGraph` from them.

Rebuilding is where the construction-time guarantees would quietly stop
applying, so it does not bypass them. Everything goes back in through
`add_node` and `add_edge`, which means a relation persisted without evidence is
refused on the way back in rather than reappearing as though it had always been
supported. Anything rejected is reported, not swallowed: a stored record the
graph will not accept is a real problem worth surfacing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.graph.ingest import IngestReport, ingest
from osint_profiler.core.graph.model import (
    GraphError,
    NodeType,
    RelationType,
)
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import (
    Entity,
    Evidence,
    Investigation,
    Relation,
    Seed,
    SeedType,
)

#: How a seed enters the graph. Seeds are the operator's own assertions, so
#: they need no evidence — they are what everything else hangs from.
SEED_NODE_TYPES: dict[SeedType, NodeType] = {
    SeedType.FULL_NAME: NodeType.PERSON,
    SeedType.USERNAME: NodeType.USERNAME,
    SeedType.KNOWN_ALIAS: NodeType.USERNAME,
    SeedType.EMAIL: NodeType.EMAIL,
    SeedType.DOMAIN: NodeType.DOMAIN,
    SeedType.WEBSITE: NodeType.WEBSITE,
    SeedType.PUBLIC_SOCIAL_PROFILE: NodeType.PROFILE,
    SeedType.PUBLIC_DOCUMENT: NodeType.DOCUMENT,
    SeedType.CITY: NodeType.LOCATION,
    SeedType.COUNTRY: NodeType.LOCATION,
    SeedType.SCHOOL: NodeType.ORGANIZATION,
    SeedType.COMPANY: NodeType.ORGANIZATION,
    SeedType.IMAGE: NodeType.IMAGE,
}

#: Entity type strings, as stored, mapped onto node types. Unrecognized types
#: fall back rather than being dropped: an entity nobody can classify is still
#: something a collector observed.
ENTITY_NODE_TYPES: dict[str, NodeType] = {
    "person": NodeType.PERSON,
    "username": NodeType.USERNAME,
    "profile": NodeType.PROFILE,
    "email": NodeType.EMAIL,
    "domain": NodeType.DOMAIN,
    "website": NodeType.WEBSITE,
    "organization": NodeType.ORGANIZATION,
    "project": NodeType.PROJECT,
    "document": NodeType.DOCUMENT,
    "image": NodeType.IMAGE,
    "location": NodeType.LOCATION,
    "technology": NodeType.TECHNOLOGY,
    "event": NodeType.EVENT,
}


@dataclass(slots=True)
class BuildReport:
    """What was rebuilt, and what could not be.

    Rejections are carried rather than raised: one unsupported relation should
    not make an investigation unreadable, but it must not vanish either.
    """

    graph: KnowledgeGraph
    rejected_entities: list[str] = field(default_factory=list)
    rejected_relations: list[str] = field(default_factory=list)
    #: What the evidence contributed. Carried so a caller can report the
    #: observations that produced no identifier, rather than leaving an
    #: operator to wonder why a full evidence list yielded a thin graph.
    ingested: IngestReport = field(default_factory=IngestReport)

    @property
    def is_clean(self) -> bool:
        return not (self.rejected_entities or self.rejected_relations)


def build_graph(
    investigation: Investigation,
    *,
    evidence: list[Evidence] | None = None,
    entities: list[Entity] | None = None,
    relations: list[Relation] | None = None,
) -> KnowledgeGraph:
    """Rebuild the graph for an investigation."""
    return build(
        investigation,
        evidence=evidence,
        entities=entities,
        relations=relations,
    ).graph


def build(
    investigation: Investigation,
    *,
    evidence: list[Evidence] | None = None,
    entities: list[Entity] | None = None,
    relations: list[Relation] | None = None,
) -> BuildReport:
    """Rebuild the graph and report anything that could not be restored."""
    graph = KnowledgeGraph(investigation.id)
    report = BuildReport(graph=graph)

    _add_seeds(graph, investigation.seeds)
    entity_nodes = _add_entities(graph, entities or investigation.entities, report)
    _add_relations(
        graph, relations or investigation.relations, entity_nodes, report
    )

    # The identifiers the collectors observed. Done here rather than left to
    # each caller because every reader of this graph must see the same one: a
    # `graph summary` that showed two seed nodes while the run that produced it
    # reported twenty was the shape of that bug, and it stayed invisible
    # because both halves were individually correct.
    report.ingested = ingest(
        graph,
        evidence if evidence is not None else investigation.evidence,
        anchor_label=_anchor_label(investigation),
    )

    return report


def _anchor_label(investigation: Investigation) -> str:
    """The seed observed identifiers hang from.

    A username: it is what the collectors worked from, so it is what the
    identifiers they found were found alongside. Absent one, nothing is
    anchored — identifiers still enter the graph rather than being tied to a
    subject nobody established.
    """
    for seed in investigation.seeds:
        if seed.seed_type is SeedType.USERNAME:
            return seed.value
    return ""


def _add_seeds(graph: KnowledgeGraph, seeds: list[Seed]) -> None:
    """Place the operator's own assertions into the graph."""
    for seed in seeds:
        node_type = SEED_NODE_TYPES.get(seed.seed_type, NodeType.PERSON)
        graph.add_node(
            node_type,
            _graph_label(seed),
            is_seed=True,
            confidence=0.9,
            explanation=f"supplied as a {seed.seed_type.value} seed",
        )


def _graph_label(seed: Seed) -> str:
    """The label a seed carries in the graph.

    URL-shaped seeds are stripped of scheme, `www.` and trailing slash so they
    match the form the claim layer produces. Without that, a profile supplied
    as `https://github.com/x` and the same profile observed as
    `github.com/x` become two nodes — the operator's own seed sitting beside
    the thing it led to, unconnected, as if they were different accounts.

    Only the URL-shaped types are touched. A name or a handle is already the
    comparable form, and normalizing one would change what the operator said.
    """
    if seed.seed_type not in (
        SeedType.PUBLIC_SOCIAL_PROFILE,
        SeedType.WEBSITE,
    ):
        return seed.value

    value = seed.value.strip()
    for scheme in ("https://", "http://"):
        if value.lower().startswith(scheme):
            value = value[len(scheme) :]
            break

    if value.lower().startswith("www."):
        value = value[4:]

    return value.rstrip("/") or seed.value


def _add_entities(
    graph: KnowledgeGraph, entities: list[Entity], report: BuildReport
) -> dict[str, str]:
    """Add stored entities, returning stored-id → graph-node-id."""
    mapping: dict[str, str] = {}

    for entity in entities:
        node_type = ENTITY_NODE_TYPES.get(
            entity.entity_type.strip().lower(), NodeType.PERSON
        )
        try:
            node = graph.add_node(
                node_type,
                entity.name,
                evidence_ids=list(entity.evidence_ids),
                confidence=entity.confidence.score,
                explanation=entity.confidence.explanation,
            )
        except GraphError as exc:
            report.rejected_entities.append(f"{entity.id}: {exc}")
            continue
        mapping[entity.id] = node.id

    return mapping


def _add_relations(
    graph: KnowledgeGraph,
    relations: list[Relation],
    entity_nodes: dict[str, str],
    report: BuildReport,
) -> None:
    """Add stored relations, refusing any that lost their support."""
    for relation in relations:
        source = entity_nodes.get(relation.source)
        target = entity_nodes.get(relation.target)

        if source is None or target is None:
            report.rejected_relations.append(
                f"{relation.id}: refers to an entity that is not in the graph"
            )
            continue

        try:
            graph.add_edge(
                source,
                target,
                _relation_type(relation.relation_type),
                evidence_ids=list(relation.evidence_ids),
                confidence=relation.confidence.score,
                explanation=relation.confidence.explanation,
                verification_state=relation.verification_state,
                observed_at=relation.observed_at,
                valid_from=relation.valid_from,
                valid_to=relation.valid_to,
            )
        except GraphError as exc:
            # Most often an edge stored without evidence. Refusing it here is
            # the point: it must not come back looking supported.
            report.rejected_relations.append(f"{relation.id}: {exc}")


def _relation_type(stored: str) -> RelationType:
    """Map a stored relation name onto a known type.

    Falls back to RELATED_TO rather than dropping the edge: an observed
    connection nobody can classify is still an observed connection.
    """
    try:
        return RelationType(stored.strip().lower())
    except ValueError:
        return RelationType.RELATED_TO
