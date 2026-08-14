"""Connecting what an image carries to what the investigation already knows.

Phase 33 turned an image into clues. This module decides which of them touch
the graph, and it is where the platform's worst failure mode lives: attaching
one person's photograph to another person's identity. §20 calls mixing up two
people a critical quality failure, and an image is the easiest way to do it —
a photograph carries no self-evident link to anybody.

So the discipline here is narrower than it looks. Three rules:

**A correlation is a match against something already in the graph, never a new
claim.** This module does not decide that a photograph is *of* the target. It
observes that the camera was near a location the graph already holds, or that
a name in `/Artist` matches an identity already resolved. The graph supplies
the anchor; the image supplies agreement or nothing.

**Nothing here creates the entity it matches against.** If a photograph names
a university the investigation has never heard of, that is a lead for the
expansion engine, not a node. Letting images mint entities would let a single
unverified file populate a graph with things nobody corroborated.

**Every correlation names its own weakest link.** A location match at
kilometre precision agrees with half a city. A device match agrees with
everyone who owns that phone. The strength of the match is bounded by how
distinguishing the matched thing is, and that reasoning is carried into the
edge rather than left in someone's head.

What this produces is edges of one kind — `RELATED_TO`, plus `CLAIMS_LOCATION`
where a coarse place genuinely matches — each citing the image evidence behind
it. Whether those edges add up to an identity is the entity resolver's
question, and it is deliberately not answered here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from osint_profiler.core.graph.model import GraphNode, NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.visual.clues import ClueKind, ImageClue, VisualFindings

#: How close two coarse coordinates must be to count as the same place.
#: Clues are published at two decimal places (~1km), so anything beyond a
#: couple of those is a different part of a city.
LOCATION_TOLERANCE_DEGREES = 0.02

#: Confidence an image correlation may reach. Deliberately below the point at
#: which anything downstream would treat a relation as established: an image
#: agreeing with the graph is corroboration, and corroboration is what the
#: graph's own edge-merging is for.
MAX_CORRELATION_CONFIDENCE = 0.55

#: Confidence for a match on something that distinguishes almost nobody.
WEAK_CORRELATION_CONFIDENCE = 0.3


class CorrelationKind(StrEnum):
    """What an image agreed with."""

    #: The camera was near a place the graph already holds.
    LOCATION = "location"
    #: A name in the file matches an identity already resolved.
    ATTRIBUTION = "attribution"
    #: Text recognized in the image matches something already known.
    TEXT = "text"
    #: The same photograph is already in the graph under another source.
    SAME_IMAGE = "same_image"


@dataclass(frozen=True, slots=True)
class Correlation:
    """One agreement between an image and the existing graph.

    `caveat` is not optional and not decoration. It names what would make this
    match meaningless — the thing a reader needs before treating agreement as
    evidence of identity.
    """

    kind: CorrelationKind
    clue: ImageClue
    node: GraphNode
    confidence: float
    relation_type: RelationType
    explanation: str
    caveat: str
    observed_at: datetime | None = None

    def describe(self) -> str:
        """One line an operator can read."""
        return (
            f"{self.kind.value} match with {self.node.label!r} "
            f"(confidence {self.confidence:.2f}): {self.explanation}"
        )


@dataclass(slots=True)
class CorrelationReport:
    """What one image agreed with, and what it merely suggested."""

    source: str
    correlations: list[Correlation] = field(default_factory=list)
    #: Clues that pointed somewhere the graph has never been. Leads for the
    #: expansion engine to weigh — not nodes, because an image must not be
    #: able to populate a graph on its own.
    unmatched: list[ImageClue] = field(default_factory=list)

    @property
    def matched(self) -> bool:
        return bool(self.correlations)

    def of_kind(self, kind: CorrelationKind) -> list[Correlation]:
        return [c for c in self.correlations if c.kind is kind]


def correlate(
    findings: VisualFindings,
    graph: KnowledgeGraph,
    *,
    evidence_by_clue: dict[str, str] | None = None,
) -> CorrelationReport:
    """Match one image's clues against what the graph already holds.

    `evidence_by_clue` maps a clue's value to the id of the evidence recorded
    for it, so correlations can cite their source. Absent, correlations are
    still computed but cannot be written to the graph — `apply` refuses an
    uncited edge, which is the same guard the graph itself enforces.
    """
    report = CorrelationReport(source=findings.source)

    for clue in findings.clues:
        correlation = _match(clue, graph)
        if correlation is not None:
            report.correlations.append(correlation)
        elif clue.is_actionable:
            # Only actionable clues are worth reporting as unmatched. A file
            # hash that matched nothing is not a lead, it is just a hash.
            report.unmatched.append(clue)

    del evidence_by_clue  # used by `apply`, not needed to compute matches
    return report


def _match(clue: ImageClue, graph: KnowledgeGraph) -> Correlation | None:
    """Find what this clue agrees with, if anything."""
    if clue.kind is ClueKind.LOCATION:
        return _match_location(clue, graph)
    if clue.kind is ClueKind.ATTRIBUTION:
        return _match_attribution(clue, graph)
    if clue.kind is ClueKind.TEXT:
        return _match_text(clue, graph)
    return None


def _match_location(clue: ImageClue, graph: KnowledgeGraph) -> Correlation | None:
    """Match a coarse coordinate against locations the graph holds.

    Matching is against location nodes that carry coordinates. A location node
    holding only a city name is not matched numerically — turning "İstanbul"
    into a coordinate would be geocoding, which is an inference this layer has
    no business making.
    """
    position = _parse_coordinates(clue.value)
    if position is None:
        return None

    for node in graph.nodes(node_type=NodeType.LOCATION):
        node_position = _node_coordinates(node)
        if node_position is None:
            continue

        if not _within_tolerance(position, node_position):
            continue

        return Correlation(
            kind=CorrelationKind.LOCATION,
            clue=clue,
            node=node,
            confidence=MAX_CORRELATION_CONFIDENCE,
            relation_type=RelationType.CLAIMS_LOCATION,
            explanation=(
                f"the camera was within roughly a kilometre of {node.label!r}, "
                "which the investigation already holds"
            ),
            caveat=(
                "coordinates are published coarsened to about a kilometre, so "
                "this agrees with a district rather than an address. It places "
                "the camera there when the photograph was taken, which is a "
                "visit and not a residence"
            ),
            observed_at=clue.observed_at,
        )

    return None


def _match_attribution(clue: ImageClue, graph: KnowledgeGraph) -> Correlation | None:
    """Match a name in the file against an identity the graph already holds.

    Compared against person and username nodes only. The comparison is exact
    on the graph's own normalized key, because fuzzy name matching is how two
    different people with similar names become one — the failure §20 names as
    critical.
    """
    for node_type in (NodeType.PERSON, NodeType.USERNAME):
        node = graph.find(node_type, clue.value)
        if node is None:
            continue

        return Correlation(
            kind=CorrelationKind.ATTRIBUTION,
            clue=clue,
            node=node,
            confidence=MAX_CORRELATION_CONFIDENCE,
            relation_type=RelationType.RELATED_TO,
            explanation=(
                f"the file's own metadata names {node.label!r}, which the "
                "investigation already holds"
            ),
            caveat=(
                "the name comes from a field naming whoever the authoring "
                "software was registered to. It ties the file to that name, "
                "not the photograph's subject to that person"
            ),
            observed_at=clue.observed_at,
        )

    return None


def _match_text(clue: ImageClue, graph: KnowledgeGraph) -> Correlation | None:
    """Match recognized text against organizations and events already known.

    Text is matched against the node types where a visible string plausibly
    names the thing itself — a university on a banner, an event on a sign.
    Exact on the normalized key, for the same reason attribution is.
    """
    for node_type in (NodeType.ORGANIZATION, NodeType.EVENT):
        node = graph.find(node_type, clue.value)
        if node is None:
            continue

        return Correlation(
            kind=CorrelationKind.TEXT,
            clue=clue,
            node=node,
            # Lower than the others: this is a machine's reading of a string
            # somebody else chose to put in front of a camera.
            confidence=WEAK_CORRELATION_CONFIDENCE,
            relation_type=RelationType.RELATED_TO,
            explanation=(
                f"text recognized in the image reads {clue.value!r}, matching "
                f"{node.label!r} in the graph"
            ),
            caveat=(
                "recognition is a claim and the text was written by whoever "
                "made the image. A visible institution name means the "
                "photograph was taken somewhere, not that the subject belongs "
                "to it"
            ),
            observed_at=clue.observed_at,
        )

    return None


# ---------------------------------------------------------------------------
# Writing correlations into the graph
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ApplyReport:
    """What was written to the graph, and what was refused."""

    edges_added: int = 0
    #: Correlations that could not be written, with the reason. Refusals are
    #: reported rather than swallowed: a correlation that silently vanished
    #: looks exactly like one that was never found.
    refused: list[str] = field(default_factory=list)


def apply(
    report: CorrelationReport,
    graph: KnowledgeGraph,
    image_node: GraphNode,
    *,
    evidence_ids: dict[str, str],
) -> ApplyReport:
    """Write an image's correlations into the graph as cited edges.

    `evidence_ids` maps a clue's value to the evidence recorded for it. A
    correlation with no evidence behind it is refused rather than written
    uncited — the graph would refuse it too, and catching it here produces a
    reason instead of an exception.
    """
    applied = ApplyReport()

    for correlation in report.correlations:
        evidence_id = evidence_ids.get(correlation.clue.value)
        if not evidence_id:
            applied.refused.append(
                f"{correlation.kind.value} match with {correlation.node.label!r}: "
                "no evidence recorded for this clue, so the edge would be uncited"
            )
            continue

        graph.add_edge(
            image_node,
            correlation.node,
            correlation.relation_type,
            evidence_ids=[evidence_id],
            confidence=correlation.confidence,
            # The caveat travels with the edge. An explanation that lived only
            # in a report would leave the graph holding a bare relation whose
            # weakness nobody downstream can see.
            explanation=f"{correlation.explanation}. {correlation.caveat}",
            observed_at=correlation.observed_at,
        )
        applied.edges_added += 1

    return applied


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------


def image_node_for(
    source: str, evidence_ids: list[str], graph: KnowledgeGraph
) -> GraphNode | None:
    """Return the graph's node for this image, adding it if it is absent.

    The one node this module creates, and only because it stands for the
    artefact the evidence came from rather than for a claim about anybody. It
    is added citing that evidence, so it is supported like everything else —
    `add_node` would refuse it otherwise, and rightly.
    """
    existing = graph.find(NodeType.IMAGE, source)
    if existing is not None:
        return existing

    if not evidence_ids:
        return None

    return graph.add_node(
        NodeType.IMAGE,
        source,
        evidence_ids=evidence_ids,
        confidence=0.5,
        explanation="image read by this investigation",
    )


def _parse_coordinates(value: str) -> tuple[float, float] | None:
    """Read a "lat, lon" clue value back into numbers."""
    parts = value.split(",")
    if len(parts) != 2:
        return None
    try:
        latitude = float(parts[0].strip())
        longitude = float(parts[1].strip())
    except ValueError:
        return None
    if not (-90.0 <= latitude <= 90.0) or not (-180.0 <= longitude <= 180.0):
        return None
    return latitude, longitude


def _node_coordinates(node: GraphNode) -> tuple[float, float] | None:
    """Read coordinates a location node carries, if it carries any.

    Only nodes with explicit coordinates participate. A node labelled with a
    place name is left alone: resolving a name to a point is geocoding, and
    guessing at it here would manufacture agreement that nobody observed.
    """
    latitude = node.attributes.get("latitude")
    longitude = node.attributes.get("longitude")
    if latitude is None or longitude is None:
        return None

    try:
        return float(latitude), float(longitude)
    except (TypeError, ValueError):
        return None


def _within_tolerance(
    left: tuple[float, float], right: tuple[float, float]
) -> bool:
    """Whether two coarse positions describe the same place.

    A box rather than a great-circle distance: both values are already
    coarsened to roughly a kilometre, so precision beyond that would be
    arithmetic dressed up as accuracy.
    """
    return (
        abs(left[0] - right[0]) <= LOCATION_TOLERANCE_DEGREES
        and abs(left[1] - right[1]) <= LOCATION_TOLERANCE_DEGREES
    )
