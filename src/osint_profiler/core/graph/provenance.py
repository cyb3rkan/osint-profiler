"""Answering "why is this in the graph?" as data rather than as prose.

Phase 21 gave every edge a `why()` that prints readable lines. That is enough
for a person reading a terminal and not enough for anything else: a report
generator needs the source list, an export needs structured citations, and a
verification pass needs to know which claims rest on a single source and which
are genuinely corroborated.

So provenance is modelled here rather than formatted. Four things follow from
that, and they are the reasons this module exists separately from the graph:

**A citation names a source, not a collector.** Two GitHub API calls are one
source. A GitHub page and a personal site are two. Confidence built on
"corroboration" that is really one source repeating itself is the quiet way an
intelligence product becomes overconfident, so independence is computed from
where evidence came from, not from how many records there are.

**Provenance has depth.** A node exists because of edges, which exist because
of evidence, which came from sources. Following that chain is how an operator
audits a finding they doubt — and how a critic later detects one that rests on
nothing.

**Broken provenance is a finding.** Evidence a graph cites but the store cannot
produce is not a formatting problem to skip over; it means the graph is making
a claim it can no longer support. It is reported as a defect.

**Nothing here re-derives support.** Provenance reads what the graph and the
evidence store already recorded. A module that could compute new support would
be a module that could invent it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlsplit

from osint_profiler.core.graph.model import GraphEdge, GraphNode
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import Evidence, SourceReliability

#: How many independent sources a claim needs before it counts as corroborated.
#: Two, because one source repeating itself is the failure this guards against.
CORROBORATION_MINIMUM = 2

#: Reliability levels that count toward a claim being well-supported.
STRONG_RELIABILITY = frozenset({SourceReliability.HIGH})


@dataclass(frozen=True, slots=True)
class Citation:
    """One piece of evidence, as it supports something in the graph."""

    evidence_id: str
    collector: str
    source_type: str
    source_url: str | None
    #: The origin this citation counts as, for independence purposes.
    source_key: str
    value: str
    reliability: SourceReliability
    collected_at: datetime | None = None
    observed_at: datetime | None = None

    @classmethod
    def from_evidence(cls, evidence: Evidence) -> Citation:
        return cls(
            evidence_id=evidence.id,
            collector=evidence.collector,
            source_type=evidence.source_type,
            source_url=evidence.source_url,
            source_key=source_key(evidence),
            value=evidence.normalized_value,
            reliability=evidence.source_reliability,
            collected_at=evidence.collected_at,
            observed_at=evidence.observed_at,
        )

    def describe(self) -> str:
        """One line an operator can read."""
        location = self.source_url or self.source_type
        return f"{self.collector} observed {self.value!r} at {location}"


@dataclass(frozen=True, slots=True)
class MissingCitation:
    """Evidence the graph cites but the store cannot produce.

    Carried as its own type rather than folded into a message, because this is
    a defect in the record and callers need to be able to act on it.
    """

    evidence_id: str
    cited_by: str

    def describe(self) -> str:
        return (
            f"evidence {self.evidence_id} is cited by {self.cited_by} "
            "but is no longer in the store"
        )


@dataclass(slots=True)
class Provenance:
    """Everything backing one claim in the graph."""

    #: The edge or node id this describes.
    subject_id: str
    subject: str
    citations: list[Citation] = field(default_factory=list)
    missing: list[MissingCitation] = field(default_factory=list)
    #: True when the operator supplied this rather than collection finding it.
    #: A seed with no citations is not an unsupported claim; it is the
    #: assertion the whole investigation hangs from.
    is_seed: bool = False

    @property
    def independent_sources(self) -> list[str]:
        """The distinct origins behind this claim.

        Distinct *sources*, not distinct records: three observations pulled
        from one page are one source, and counting them as three is how a
        single unverified page comes to look like a consensus.
        """
        return sorted({c.source_key for c in self.citations})

    @property
    def source_count(self) -> int:
        return len(self.independent_sources)

    @property
    def is_corroborated(self) -> bool:
        """Whether more than one independent source supports this."""
        return self.source_count >= CORROBORATION_MINIMUM

    @property
    def is_single_sourced(self) -> bool:
        """Whether everything here rests on one origin.

        Not a defect in itself — plenty of true things are published once —
        but it is the property a verification pass most needs to see.
        """
        return self.source_count == 1

    @property
    def is_supported(self) -> bool:
        """Whether anything backs this: collected evidence, or being a seed."""
        return bool(self.citations) or self.is_seed

    @property
    def has_strong_source(self) -> bool:
        return any(c.reliability in STRONG_RELIABILITY for c in self.citations)

    @property
    def is_broken(self) -> bool:
        """Whether the graph is citing evidence it can no longer produce."""
        return bool(self.missing)

    def explain(self) -> list[str]:
        """The full reasoning, one line per citation."""
        lines = [self.subject]
        lines.extend(f"- {c.describe()}" for c in self.citations)
        lines.extend(f"- {m.describe()}" for m in self.missing)

        if self.is_seed and not self.citations:
            lines.append("- supplied by the operator; no collection was involved")
        elif not self.citations and not self.missing:
            lines.append("- nothing in the store supports this")
        elif self.is_single_sourced:
            lines.append(
                f"- rests on a single source ({self.independent_sources[0]}); "
                "not independently corroborated"
            )
        else:
            lines.append(
                f"- corroborated by {self.source_count} independent sources"
            )
        return lines


@dataclass(slots=True)
class ProvenanceAudit:
    """The state of provenance across a whole graph."""

    total_edges: int = 0
    corroborated: int = 0
    single_sourced: int = 0
    unsupported: list[str] = field(default_factory=list)
    broken: list[MissingCitation] = field(default_factory=list)
    sources_by_reliability: dict[str, int] = field(default_factory=dict)

    @property
    def is_sound(self) -> bool:
        """Whether every claim in the graph can still be traced to a source."""
        return not self.unsupported and not self.broken

    @property
    def corroboration_rate(self) -> float:
        """The share of claims backed by more than one independent source."""
        if not self.total_edges:
            return 0.0
        return round(self.corroborated / self.total_edges, 3)


def source_key(evidence: Evidence) -> str:
    """Return the origin an evidence record counts as.

    Two records from the same page are one source. Two records from different
    pages on the same host are also one source: a site agreeing with itself is
    not corroboration, and treating it as such is precisely how a single
    unverified claim acquires the weight of a consensus.

    Falls back to collector and source type when there is no URL, which keeps
    records from one API distinct from records from another.
    """
    if evidence.source_url:
        host = urlsplit(evidence.source_url).hostname
        if host:
            return host.lower().removeprefix("www.")
    return f"{evidence.collector}:{evidence.source_type}".lower()


class ProvenanceTracker:
    """Reads provenance out of a graph and its evidence store.

    Holds no state of its own beyond the two it was given. Everything it
    returns was already recorded — this layer reads and structures, it never
    establishes support that was not already there.
    """

    def __init__(
        self, graph: KnowledgeGraph, evidence: dict[str, Evidence] | None = None
    ) -> None:
        self.graph = graph
        self.evidence = evidence or {}

    @classmethod
    def from_evidence(
        cls, graph: KnowledgeGraph, evidence: list[Evidence]
    ) -> ProvenanceTracker:
        return cls(graph, {item.id: item for item in evidence})

    def for_edge(self, edge_id: str) -> Provenance | None:
        """Return everything backing one relation."""
        edge = self.graph.edge(edge_id)
        if edge is None:
            return None
        return self._collect(
            subject_id=edge_id,
            subject=self._describe_edge(edge),
            evidence_ids=edge.evidence_ids,
        )

    def for_node(self, node_id: str) -> Provenance | None:
        """Return everything backing one node's existence."""
        node = self.graph.node(node_id)
        if node is None:
            return None

        subject = f"{node.label} ({node.node_type.value})"
        if node.is_seed:
            # A seed is the operator's own assertion, so it is marked as such
            # rather than reported unsupported when collection never found it.
            # Calling that a defect would flag every investigation's premise.
            subject += " — supplied as a seed"

        provenance = self._collect(
            subject_id=node_id, subject=subject, evidence_ids=node.evidence_ids
        )
        provenance.is_seed = node.is_seed
        return provenance

    def chain(self, node_id: str, *, max_depth: int = 2) -> list[Provenance]:
        """Trace how a node came to be in the graph.

        Returns the node's own provenance followed by that of the relations
        touching it, outward to `max_depth`. Bounded because a chain long
        enough to need scrolling is not an audit anyone completes — and because
        an unbounded walk on a dense graph does not terminate usefully.
        """
        start = self.for_node(node_id)
        if start is None:
            return []

        chain = [start]
        seen_edges: set[str] = set()
        frontier = [node_id]

        for _ in range(max_depth):
            next_frontier: list[str] = []
            for current in frontier:
                neighbourhood = self.graph.neighbourhood(current)
                if neighbourhood is None:
                    continue
                for edge, other in [
                    *neighbourhood.outgoing,
                    *neighbourhood.incoming,
                ]:
                    if edge.id in seen_edges:
                        continue
                    seen_edges.add(edge.id)
                    provenance = self.for_edge(edge.id)
                    if provenance is not None:
                        chain.append(provenance)
                    next_frontier.append(other.id)
            frontier = next_frontier

        return chain

    def audit(self) -> ProvenanceAudit:
        """Check that every claim in the graph can still be traced.

        The check that matters before a report is produced: a graph citing
        evidence it cannot produce is making claims it cannot support, and
        that must be visible before anyone acts on it.
        """
        report = ProvenanceAudit(total_edges=len(self.graph.edges()))
        reliability: Counter[str] = Counter()

        for edge in self.graph.edges():
            provenance = self._collect(
                subject_id=edge.id,
                subject=self._describe_edge(edge),
                evidence_ids=edge.evidence_ids,
            )

            if not provenance.is_supported:
                report.unsupported.append(edge.id)
            elif provenance.is_corroborated:
                report.corroborated += 1
            else:
                report.single_sourced += 1

            report.broken.extend(provenance.missing)
            for citation in provenance.citations:
                reliability[citation.reliability.value] += 1

        report.sources_by_reliability = dict(reliability)
        return report

    def sources(self) -> dict[str, int]:
        """Return how many claims each distinct source supports.

        Useful for spotting a graph that looks broad and rests on one site.
        """
        counts: Counter[str] = Counter()
        for edge in self.graph.edges():
            keys = {
                source_key(self.evidence[evidence_id])
                for evidence_id in edge.evidence_ids
                if evidence_id in self.evidence
            }
            for key in keys:
                counts[key] += 1
        return dict(counts)

    def _collect(
        self, *, subject_id: str, subject: str, evidence_ids: list[str]
    ) -> Provenance:
        """Turn a list of evidence ids into structured provenance."""
        provenance = Provenance(subject_id=subject_id, subject=subject)

        for evidence_id in evidence_ids:
            item = self.evidence.get(evidence_id)
            if item is None:
                provenance.missing.append(
                    MissingCitation(evidence_id=evidence_id, cited_by=subject_id)
                )
                continue
            provenance.citations.append(Citation.from_evidence(item))

        return provenance

    def _describe_edge(self, edge: GraphEdge) -> str:
        """Render an edge as the claim it represents."""
        source = self.graph.node(edge.source)
        target = self.graph.node(edge.target)
        return (
            f"{_label(source, edge.source)} "
            f"{edge.relation_type.value} "
            f"{_label(target, edge.target)} "
            f"(confidence {edge.confidence.score:.2f})"
        )


def _label(node: GraphNode | None, fallback: str) -> str:
    return node.label if node is not None else fallback
