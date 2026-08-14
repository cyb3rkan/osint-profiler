"""Putting what the collectors observed into the graph.

The join that was missing. Collectors produced evidence, `claims_from_evidence`
turned evidence into identity claims, and the graph knew how to hold nodes and
edges — but nothing connected the three, so a run could gather twenty-eight
observations and end with a graph holding only its seeds.

That failure is quiet in the worst way: every layer works in isolation, every
test passes, and the operator sees a populated evidence list beside an empty
graph without being told the two never met.

Three rules shape what goes in.

**Only claims that identify something become nodes.** `claims_from_evidence`
also emits `other` claims — page titles, meta descriptions, language names.
Those are worth keeping as evidence and worthless as graph nodes: a node
labelled "og:site_name: GitHub" is noise that makes the real structure harder
to read. They are counted and reported rather than silently dropped.

**Every node cites the evidence that produced it.** `add_node` refuses an
unsupported node, so this is enforced rather than intended — the same guard
that keeps the graph honest everywhere else.

**Edges say what a source claimed, not what is true.** A GitHub page linking
to a LinkedIn profile is evidence that the page links there. Whether both
belong to one person is the entity resolver's question, and the relation types
used here are deliberately the `claims_*` and `links_to` family rather than
`same_as`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.entities.claims import ClaimType, IdentityClaim, claims_from_evidence
from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import Evidence

#: Which claim types become graph nodes, and as what.
#:
#: `other` is deliberately absent. It carries page titles, meta tags and
#: language names — real evidence, but not identifiers, and turning them into
#: nodes buries the structure that matters under strings nobody can act on.
NODE_TYPE_BY_CLAIM: dict[ClaimType, NodeType] = {
    ClaimType.USERNAME: NodeType.USERNAME,
    ClaimType.EMAIL: NodeType.EMAIL,
    ClaimType.DOMAIN: NodeType.DOMAIN,
    ClaimType.PROFILE_URL: NodeType.PROFILE,
    ClaimType.DISPLAY_NAME: NodeType.PERSON,
    ClaimType.AFFILIATION: NodeType.ORGANIZATION,
    ClaimType.LOCATION: NodeType.LOCATION,
    ClaimType.TECHNOLOGY: NodeType.TECHNOLOGY,
}

#: How a node reached from a seed is related to it. Every one of these is a
#: claim by a source rather than a verified fact, which is what the naming
#: says out loud.
RELATION_BY_NODE_TYPE: dict[NodeType, RelationType] = {
    NodeType.USERNAME: RelationType.USES_ALIAS,
    NodeType.EMAIL: RelationType.HAS_EMAIL,
    NodeType.DOMAIN: RelationType.OWNS_DOMAIN,
    NodeType.PROFILE: RelationType.OWNS_PROFILE,
    #: A repository under someone's account is something they made, which is a
    #: different claim from a place they have an account.
    NodeType.PROJECT: RelationType.CREATED,
    NodeType.PERSON: RelationType.RELATED_TO,
    NodeType.ORGANIZATION: RelationType.CLAIMS_EMPLOYER,
    NodeType.LOCATION: RelationType.CLAIMS_LOCATION,
    NodeType.TECHNOLOGY: RelationType.USES_TECHNOLOGY,
}

#: Nodes one run may add. A ceiling rather than a target: a graph with several
#: hundred nodes is unreadable, and the cap makes a runaway collector visible
#: as a truncation rather than as an unusable result.
MAX_NODES = 200


@dataclass(slots=True)
class IngestReport:
    """What entered the graph, and what did not."""

    nodes_added: int = 0
    edges_added: int = 0
    #: Claims that carried no identifier — titles, meta tags, language names.
    #: Kept as evidence, not turned into nodes.
    non_identifying: int = 0
    #: Claims refused by the graph, with the reason.
    refused: list[str] = field(default_factory=list)
    truncated: bool = False

    def describe(self) -> str:
        """One line an operator can read."""
        line = f"{self.nodes_added} node(s) and {self.edges_added} edge(s) from evidence"
        if self.non_identifying:
            line += f", {self.non_identifying} observation(s) carried no identifier"
        if self.truncated:
            line += f"; stopped at the {MAX_NODES}-node ceiling"
        return line


def ingest(
    graph: KnowledgeGraph, evidence: list[Evidence], *, anchor_label: str = ""
) -> IngestReport:
    """Add the identifiers in `evidence` to `graph`, citing their source.

    `anchor_label` names the node everything hangs from — normally the
    investigation's strongest seed. Without one, nodes are added unconnected:
    an identifier nobody can tie to the subject is still worth recording, and
    inventing an edge to make the graph look connected would be worse.
    """
    report = IngestReport()
    anchor = graph.find(NodeType.USERNAME, anchor_label) if anchor_label else None

    for item in evidence:
        for claim in _identifying(claims_from_evidence(item), report):
            node_type = _node_type_for(claim)
            if node_type is None:  # pragma: no cover - filtered above
                continue

            if graph.summary().node_count >= MAX_NODES:
                report.truncated = True
                return report

            _add(graph, claim, node_type, anchor, report)

    return report


#: Path prefixes that introduce an account rather than name one. LinkedIn puts
#: profiles at `/in/<handle>`, so counting path segments alone would read one
#: as a repository. Listed rather than inferred: the set is small, and guessing
#: wrong turns a person's profile into a project they supposedly created.
_ACCOUNT_PREFIXES: dict[str, frozenset[str]] = {
    "linkedin.com": frozenset({"in", "company", "school"}),
    "www.linkedin.com": frozenset({"in", "company", "school"}),
    "medium.com": frozenset({"@"}),
    "t.me": frozenset(),
}


def _node_type_for(claim: IdentityClaim) -> NodeType | None:
    """The node type a claim becomes, refining what its type alone says.

    `claims_from_evidence` labels every account-shaped URL a `profile_url`,
    which is right for `github.com/cyb3rkan` and wrong for
    `github.com/cyb3rkan/osint-profiler`. The second is a repository — a thing
    the person made, not a place they are. Collapsing the two would put ten
    "profiles" in a graph where one exists, and an entity resolver counting
    profile matches would read a prolific developer as ten identities.

    The discriminator is how deep the account sits in the path. On most
    platforms an account is the first segment and anything below it is content;
    on a few the account lives under a fixed prefix, which `_ACCOUNT_PREFIXES`
    records so a LinkedIn profile is not filed as a repository.
    """
    if claim.claim_type is not ClaimType.PROFILE_URL:
        return NODE_TYPE_BY_CLAIM.get(claim.claim_type)

    host, _, path = claim.value.partition("/")
    segments = [part for part in path.split("/") if part]

    if not segments:
        return NodeType.PROFILE

    # One extra segment is allowed where the platform's account path needs it.
    account_depth = 2 if segments[0] in _ACCOUNT_PREFIXES.get(host, frozenset()) else 1

    return NodeType.PROFILE if len(segments) <= account_depth else NodeType.PROJECT


def _identifying(
    claims: list[IdentityClaim], report: IngestReport
) -> list[IdentityClaim]:
    """Keep the claims worth a node, and drop the ones a node would duplicate.

    One piece of evidence yields several claims from the same string. A profile
    URL produces both a `profile_url` and the `username` embedded in it — and
    adding both puts the same account in the graph twice, once as a profile and
    once as a handle nothing else will ever match.

    So when an evidence item yields a profile URL, the usernames it also
    produced are dropped: the profile is the more specific fact, and it already
    names the handle. A username claim from evidence with no profile URL is
    kept, because there it is the only identifier on offer.
    """
    keep: list[IdentityClaim] = []
    has_profile = any(c.claim_type is ClaimType.PROFILE_URL for c in claims)

    for claim in claims:
        if claim.claim_type not in NODE_TYPE_BY_CLAIM:
            report.non_identifying += 1
            continue
        if has_profile and claim.claim_type is ClaimType.USERNAME:
            continue
        keep.append(claim)

    return keep


def _add(
    graph: KnowledgeGraph,
    claim: IdentityClaim,
    node_type: NodeType,
    anchor: object | None,
    report: IngestReport,
) -> None:
    """Add one claim as a node, and tie it to the anchor when there is one.

    The label is the claim's comparable `value`, not its `raw_value`. One
    piece of evidence yields several claims from the same text — a profile URL
    produces both a `profile_url` and the `username` inside it — and all of
    them carry the original string as `raw_value`. Labelling by that would put
    `https://github.com/cyb3rkan` on the username node, which is neither a
    username nor comparable to one seen elsewhere.
    """
    label = claim.value.strip() or claim.raw_value

    try:
        node = graph.add_node(
            node_type,
            label,
            evidence_ids=[claim.evidence_id],
            confidence=claim.source_confidence,
            explanation=(
                f"{claim.claim_type.value} observed in evidence "
                f"{claim.evidence_id[:8]}"
            ),
        )
    except Exception as exc:
        # The graph refuses what it cannot support. Recorded rather than
        # raised: one bad claim must not end a correlation pass.
        report.refused.append(f"{label[:60]!r}: {exc}")
        return

    report.nodes_added += 1

    if anchor is None or node.id == getattr(anchor, "id", None):
        return

    relation = RELATION_BY_NODE_TYPE.get(node_type, RelationType.RELATED_TO)

    try:
        graph.add_edge(
            anchor,  # type: ignore[arg-type]
            node,
            relation,
            evidence_ids=[claim.evidence_id],
            confidence=claim.source_confidence,
            explanation=(
                f"{claim.claim_type.value} appeared in evidence collected for "
                "this investigation; what a source claimed, not a verified fact"
            ),
        )
    except Exception as exc:
        report.refused.append(f"edge to {label[:40]!r}: {exc}")
        return

    report.edges_added += 1
