"""What the graph is made of, and what it is not.

The knowledge graph is this platform's centre, and the docstring for it has to
start with what it is *not*: it is not a statement of fact about a person. It
is a record of what sources said, how much each source was trusted, and which
of those statements were corroborated. Every edge carries the evidence behind
it, and an edge with no evidence cannot exist.

That constraint is enforced at construction rather than checked later. An
unsupported edge is precisely the kind of thing that looks identical to a
supported one once it is in the graph, so the moment to refuse it is before it
gets there.

Node types are deliberately few. Each one is something a collector can actually
observe and an operator can act on; a taxonomy with forty node types reads well
in a design document and produces a graph nobody can query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from hashlib import sha256

from osint_profiler.core.models import Confidence, VerificationState


class NodeType(StrEnum):
    """What a node in the graph represents."""

    #: The subject of the investigation, or a person distinct from them.
    PERSON = "person"
    #: A handle, as used on one or more platforms.
    USERNAME = "username"
    #: An account page on a named platform.
    PROFILE = "profile"
    #: An address.
    EMAIL = "email"
    #: A registrable domain.
    DOMAIN = "domain"
    #: A website or page.
    WEBSITE = "website"
    #: An employer, school or other body.
    ORGANIZATION = "organization"
    #: A repository, package or published piece of work.
    PROJECT = "project"
    #: A document.
    DOCUMENT = "document"
    #: A photograph or other image. Kept apart from DOCUMENT because the two
    #: answer different questions: a document's text is about its subject,
    #: while an image's metadata is about the file and its visible content is
    #: about wherever the camera was pointed. Collapsing them would make an
    #: EXIF field and a stated fact look alike in the graph.
    IMAGE = "image"
    #: A city or country. Coarse by design.
    LOCATION = "location"
    #: A language, framework or tool.
    TECHNOLOGY = "technology"
    #: A conference, graduation or other dated occasion.
    EVENT = "event"


class RelationType(StrEnum):
    """How two nodes are related.

    Phrased as claims rather than facts throughout — `CLAIMS_LOCATION` rather
    than `LIVES_IN` — because that is what the evidence supports. The naming is
    a guard: an edge called `WORKS_AT` invites a reader to treat it as
    established, and nothing in this graph is established.
    """

    USES_ALIAS = "uses_alias"
    OWNS_PROFILE = "owns_profile"
    OWNS_DOMAIN = "owns_domain"
    OWNS_WEBSITE = "owns_website"
    HAS_EMAIL = "has_email"
    CLAIMS_EMPLOYER = "claims_employer"
    CLAIMS_EDUCATION = "claims_education"
    CLAIMS_LOCATION = "claims_location"
    CREATED = "created"
    AUTHORED = "authored"
    USES_TECHNOLOGY = "uses_technology"
    ATTENDED = "attended"
    MEMBER_OF = "member_of"
    #: One node resolves to another: an alias for the same thing.
    SAME_AS = "same_as"
    #: Infrastructure linkage — a nameserver, a mail host.
    RESOLVES_TO = "resolves_to"
    #: A link one page declares to another.
    LINKS_TO = "links_to"
    #: Anything observed but not fitting a named relation.
    RELATED_TO = "related_to"


class GraphError(ValueError):
    """Raised when an operation would put the graph in an invalid state."""


class UnsupportedEdgeError(GraphError):
    """Raised when an edge is added without evidence behind it.

    The single most important guard in this module. An edge with no evidence
    is indistinguishable from a well-supported one once it is in the graph, so
    it is refused at the point of insertion.
    """


@dataclass(slots=True)
class GraphNode:
    """One thing the investigation observed.

    `evidence_ids` may be empty for a node the operator supplied as a seed:
    the seed is the operator's own assertion, and it is what everything else
    hangs from. Every node the platform *derives* carries its evidence.
    """

    id: str
    node_type: NodeType
    label: str
    #: Comparable form, used to recognize the same thing seen twice.
    key: str = ""
    confidence: Confidence = field(default_factory=Confidence)
    evidence_ids: list[str] = field(default_factory=list)
    #: True when this node came from a seed rather than from collection.
    is_seed: bool = False
    attributes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.key:
            self.key = node_key(self.node_type, self.label)

    @property
    def is_supported(self) -> bool:
        """Whether something backs this node's existence."""
        return bool(self.evidence_ids) or self.is_seed


@dataclass(slots=True)
class GraphEdge:
    """One evidence-backed statement connecting two nodes.

    Carries temporal bounds so that a past employer or a previous city is not
    later read as contradicting the current one. `valid_from` and `valid_to`
    stay empty until something actually establishes them — an unknown validity
    window is not the same as an open-ended one.
    """

    id: str
    source: str
    target: str
    relation_type: RelationType
    confidence: Confidence
    evidence_ids: list[str]
    verification_state: VerificationState = VerificationState.UNVERIFIED
    observed_at: datetime | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    attributes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.evidence_ids:
            raise UnsupportedEdgeError(
                f"Relation {self.relation_type.value!r} from {self.source!r} to "
                f"{self.target!r} cites no evidence; every edge must be able to "
                "answer why it exists"
            )
        if self.valid_from and self.valid_to and self.valid_to < self.valid_from:
            raise GraphError("valid_to must not precede valid_from")

    @property
    def is_temporal(self) -> bool:
        """Whether this edge carries any temporal context at all."""
        return any((self.observed_at, self.valid_from, self.valid_to))


def node_key(node_type: NodeType, label: str) -> str:
    """Return the comparable identity of a node.

    Two observations of the same thing must produce the same key or the graph
    grows a duplicate node for every source that mentions it. Casing is folded
    for identifiers; Turkish casing is applied where the label is a name or a
    place, since dotted and dotless i are the same letter there.
    """
    cleaned = " ".join(label.split())
    if node_type in (NodeType.PERSON, NodeType.ORGANIZATION, NodeType.LOCATION):
        folded = cleaned.translate(_TR_LOWER).lower()
    else:
        folded = cleaned.lower()
    return f"{node_type.value}:{folded}"


def node_id_for(node_type: NodeType, label: str) -> str:
    """Return a stable id for a node.

    Derived from the node's identity rather than randomly generated, because
    the graph is rebuilt from storage on every command. A random id would mean
    the node an operator saw in `graph summary` no longer exists by the time
    they run `graph entity` on it — the commands would not compose.
    """
    digest = sha256(node_key(node_type, label).encode("utf-8")).hexdigest()
    return f"n-{digest[:16]}"


def edge_id_for(source_id: str, target_id: str, relation_type: RelationType) -> str:
    """Return a stable id for an edge, for the same reason as `node_id_for`."""
    payload = f"{source_id}\x00{target_id}\x00{relation_type.value}"
    return f"e-{sha256(payload.encode('utf-8')).hexdigest()[:16]}"


_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
