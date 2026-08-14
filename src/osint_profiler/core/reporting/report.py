"""The full intelligence report (§50).

§47 gave the operator one screen to judge a run by. This is the other document:
the one that gets read by someone who was not there when it ran, and that has
to stand on its own without the person who commissioned it sitting beside it.

That reader is the whole design constraint. Everything the CLI could explain
in passing has to be in the report itself, and three failure modes follow from
it directly:

**A report reads as a verdict.** The dashboard's numbers at least sit next to
the command that produced them. A report is prose, and prose about a person
reads as established fact — so every section carries how firmly it is held,
and the sections that say what is *not* known (§25's gaps, §24's conflicts) are
part of the body rather than an appendix nobody reaches.

**Categories manufacture confidence.** §14's taxonomy — education, employment,
technical footprint — is a set of headings, and a heading with one weak
observation under it looks exactly like a heading with six corroborated ones.
So a section states what it rests on, and an empty section says whether it is
empty because nothing was found or because nothing looked.

**Recommendations are the most dangerous part.** They are the section a reader
acts on, and they are pure inference. §46 already draws them from scored
exposure rather than from raw findings; this module carries that provenance
through rather than restating them as advice from nowhere.

The report is assembled here and rendered in `cli/`, for §3's reason: the web
surface §63 asks for must show the same sections with the same caveats, and a
report composed in the CLI would either be reimplemented there or contradicted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.graph.model import (
    GraphEdge,
    GraphNode,
    NodeType,
    RelationType,
)
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import Evidence, Investigation, SourceReliability
from osint_profiler.core.reporting.dashboard import Dashboard


@dataclass(frozen=True, slots=True)
class ReportItem:
    """One finding, with what holds it up.

    `evidence_ids` travels with every item rather than being collected at the
    end of the report. §22 makes provenance a property of the individual claim,
    and a bibliography at the back cannot say which of its entries supports
    which line.
    """

    label: str
    #: 0.0–1.0, from the graph node or edge this came from.
    confidence: float
    evidence_ids: tuple[str, ...] = ()
    #: Free-form qualifier — the platform a username was seen on, the role at
    #: an employer. Kept as text because it varies by section and none of it is
    #: reasoned over.
    detail: str = ""

    @property
    def is_supported(self) -> bool:
        """Whether an observation backs this, as opposed to a seed or a guess."""
        return bool(self.evidence_ids)


@dataclass(slots=True)
class ReportSection:
    """One category from §14's taxonomy, with the honesty to read it by.

    The distinction this class exists for is between *empty* and *unexamined*.
    A section with no findings is the same shape either way, and an operator
    reading "Education: nothing found" will conclude the subject has no public
    education history — when the truth may be that no collector in this run
    could have seen one.
    """

    title: str
    items: list[ReportItem] = field(default_factory=list)
    #: True when no source in this run could speak to this category at all.
    #: Distinct from an empty `items`, which means sources looked and found
    #: nothing.
    unexamined: bool = False

    def __len__(self) -> int:
        return len(self.items)

    @property
    def is_empty(self) -> bool:
        return not self.items

    @property
    def supported_count(self) -> int:
        """Items an observation backs, as opposed to seeds the operator gave."""
        return sum(1 for item in self.items if item.is_supported)

    @property
    def strongest(self) -> float:
        """The best-held item in the section, 0.0 when empty.

        Reported instead of an average. Averaging lets one firmly established
        finding be dragged down by incidental weak ones, and an operator
        scanning for what this section actually established would lose it.
        """
        if not self.items:
            return 0.0
        return round(max(item.confidence for item in self.items), 3)

    def caveat(self) -> str:
        """Why this section looks the way it does."""
        if self.unexamined:
            return "No source in this run could speak to this."
        if self.is_empty:
            return "Sources were consulted; nothing was found."
        if not self.supported_count:
            return "Supplied as a seed, not independently observed."
        return ""


@dataclass(slots=True)
class SourceRecord:
    """One source that contributed, and how far it is trusted.

    §19's reliability travels into the report because a reader weighing a
    finding needs to know whether it came from an institution's own page or
    from a search snippet, and the finding itself does not say.
    """

    collector: str
    reliability: SourceReliability
    observations: int
    #: Distinct hosts this collector drew from. A collector that produced
    #: twenty observations from one page is a different kind of support from
    #: one that drew from twenty.
    hosts: tuple[str, ...] = ()


@dataclass(slots=True)
class IntelligenceReport:
    """Everything the investigation established, for a reader who was not here.

    Composed from the same `Dashboard` every other surface reads, so a number
    in the report and the same number on screen cannot diverge.
    """

    dashboard: Dashboard
    sections: list[ReportSection] = field(default_factory=list)
    sources: list[SourceRecord] = field(default_factory=list)
    #: The subject this report is about, as the graph resolved them. Carried
    #: explicitly because every section below is built from *edges*, and the
    #: subject is the node those edges leave from rather than one they point
    #: at — so without this the report would describe a person it never names.
    subject: ReportItem | None = None

    @property
    def investigation(self) -> Investigation:
        return self.dashboard.investigation

    @property
    def populated_sections(self) -> list[ReportSection]:
        return [section for section in self.sections if not section.is_empty]

    @property
    def unexamined_sections(self) -> list[ReportSection]:
        """Categories nothing in this run could have spoken to.

        The report's own coverage statement. A report with four populated
        sections out of eleven describes a narrow run, and that fact belongs
        beside the findings rather than being left for the reader to count.
        """
        return [section for section in self.sections if section.unexamined]

    def summary(self) -> str:
        """The paragraph a reader who reads nothing else will read.

        Deliberately leads with what limits the report rather than with what it
        found. An executive summary that opens with findings and qualifies them
        afterwards gets quoted without the qualification.
        """
        dashboard = self.dashboard

        if dashboard.evidence.total == 0:
            return (
                "This investigation collected nothing. It establishes no "
                "findings about the subject, and the empty sections below "
                "describe the run rather than the person."
            )

        if not dashboard.identity.is_resolved:
            return (
                "This investigation did not resolve a subject. The "
                f"{dashboard.evidence.total} observation(s) below are not "
                "attributed to a person, and must not be read as describing "
                "one."
            )

        if dashboard.identity.is_ambiguous:
            return (
                f"This investigation found {dashboard.identity.candidates} "
                "candidate people and did not separate them. Findings below "
                "may belong to more than one of them, and reading them as one "
                "person's profile would be wrong."
            )

        return (
            f"From {dashboard.evidence.total} observation(s) across "
            f"{len(self.sources)} source(s), this investigation established "
            f"{sum(len(s) for s in self.sections)} finding(s) about its "
            f"subject, with {dashboard.evidence.verified_fraction:.0%} of its "
            "evidence corroborated by something independent. "
            + self._coverage_sentence()
        )

    def _coverage_sentence(self) -> str:
        """What the run did not reach.

        Appended to the summary rather than left to a section, because the
        summary is what gets quoted and a coverage caveat that lives elsewhere
        does not travel with the quote.
        """
        unexamined = len(self.unexamined_sections)
        if not unexamined:
            return "Every category below was reachable by at least one source."
        return (
            f"{unexamined} of {len(self.sections)} categories below were "
            "unreachable by any source in this run, and are unknown rather "
            "than empty."
        )

    def caveat(self) -> str:
        """The sentence that governs the whole document."""
        return self.dashboard.caveat()


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

#: §14's taxonomy, mapped onto what the graph actually stores.
#:
#: Each category names the node types that belong under it and the edges that
#: attach them to the subject. Driving the report from this table rather than
#: from bespoke code per section means a new node type appears in the report by
#: being listed here, instead of by being silently absent.
_TAXONOMY: tuple[tuple[str, tuple[NodeType, ...], tuple[RelationType, ...]], ...] = (
    (
        "Identity",
        (NodeType.USERNAME,),
        (RelationType.USES_ALIAS,),
    ),
    (
        "Digital presence",
        (NodeType.PROFILE, NodeType.WEBSITE),
        (RelationType.OWNS_PROFILE, RelationType.OWNS_WEBSITE),
    ),
    (
        "Education",
        (NodeType.ORGANIZATION,),
        (RelationType.CLAIMS_EDUCATION,),
    ),
    (
        "Employment",
        (NodeType.ORGANIZATION,),
        (RelationType.CLAIMS_EMPLOYER,),
    ),
    (
        "Technical footprint",
        (NodeType.PROJECT, NodeType.TECHNOLOGY),
        (RelationType.CREATED, RelationType.USES_TECHNOLOGY),
    ),
    (
        "Domains",
        (NodeType.DOMAIN,),
        (RelationType.OWNS_DOMAIN,),
    ),
    (
        "Public documents",
        (NodeType.DOCUMENT,),
        (RelationType.AUTHORED,),
    ),
    (
        "Visual intelligence",
        (NodeType.IMAGE,),
        (RelationType.RELATED_TO,),
    ),
    (
        "Affiliations",
        (NodeType.ORGANIZATION, NodeType.EVENT),
        (RelationType.MEMBER_OF, RelationType.ATTENDED),
    ),
    (
        "Location",
        (NodeType.LOCATION,),
        (RelationType.CLAIMS_LOCATION,),
    ),
    (
        "Public contact",
        (NodeType.EMAIL,),
        (RelationType.HAS_EMAIL,),
    ),
)


def build_report(
    dashboard: Dashboard,
    *,
    graph: KnowledgeGraph,
    evidence: list[Evidence],
) -> IntelligenceReport:
    """Compose the full report from what the investigation established.

    Takes the assembled dashboard rather than recomputing findings, for the
    reason §47 settled: two surfaces reporting different numbers for the same
    run leave a reader with no way to choose between them.
    """
    # Which collectors actually spoke. This is what decides whether an empty
    # section means "nothing found" or "nothing looked" — see `_is_unexamined`.
    heard_from = {item.collector for item in evidence}

    sections = [
        _section(title, graph, node_types, edge_types, heard_from)
        for title, node_types, edge_types in _TAXONOMY
    ]

    return IntelligenceReport(
        dashboard=dashboard,
        sections=sections,
        sources=_sources(evidence),
        subject=_subject(graph),
    )


def _subject(graph: KnowledgeGraph) -> ReportItem | None:
    """The person this report is about, if the run resolved one.

    Carried separately because every section is built from *edges*, and the
    subject is the node those edges leave from rather than one they point at.
    Without this the report would describe someone it never names.

    Takes the best-supported person node rather than averaging, matching how
    §47 reports identity confidence. When several people are in play the
    dashboard already reports the ambiguity, and naming the strongest candidate
    without that warning beside it would be the §20 failure — which is why the
    renderer prints the two together.
    """
    people = graph.nodes(node_type=NodeType.PERSON)
    if not people:
        return None

    best = max(people, key=lambda node: node.confidence.score)
    return ReportItem(
        label=best.label,
        confidence=round(best.confidence.score, 3),
        evidence_ids=tuple(best.evidence_ids),
    )


def _section(
    title: str,
    graph: KnowledgeGraph,
    node_types: tuple[NodeType, ...],
    edge_types: tuple[RelationType, ...],
    heard_from: set[str],
) -> ReportSection:
    """Gather one category's findings from the graph.

    Findings come from edges rather than from nodes: a node says something
    exists, an edge says it is attached to the subject. An organization node
    with no edge to anyone is an entity the run saw in passing, and listing it
    under Employment would assert a relationship nothing observed.
    """
    items = [
        _item(edge, graph)
        for edge in graph.edges()
        if edge.relation_type in edge_types
    ]

    return ReportSection(
        title=title,
        items=[item for item in items if item is not None],
        unexamined=_is_unexamined(node_types, heard_from),
    )


def _is_unexamined(node_types: tuple[NodeType, ...], heard_from: set[str]) -> bool:
    """Whether any source that could have filled this category actually spoke.

    Decided from which collectors produced evidence, not from which node types
    the graph happens to hold. The node-type test looks equivalent and is not:
    Education and Employment both attach to ORGANIZATION nodes, so a run that
    found an employer would mark Education "examined and empty" — telling a
    reader the subject has no public education history when nothing looked for
    one.

    A category with no collectors mapped to it is never called unexamined. That
    is a gap in this table rather than a fact about the run, and asserting
    coverage the platform cannot support is the failure this whole property
    exists to prevent.
    """
    capable = {
        collector
        for node_type in node_types
        for collector in _COLLECTORS_BY_NODE.get(node_type, ())
    }
    if not capable:
        return False
    return not (capable & heard_from)


#: Which collectors can produce which kinds of node.
#:
#: Approximate by nature — a web page can mention anything. What it is for is
#: narrower and safe: deciding whether *any* source capable of filling a
#: category was heard from. Over-listing a collector here makes a section read
#: "examined and empty" when it was not, so entries are limited to what a
#: collector reliably produces rather than what it might stumble on.
_COLLECTORS_BY_NODE: dict[NodeType, tuple[str, ...]] = {
    NodeType.USERNAME: ("username", "github", "website"),
    NodeType.PROFILE: ("username", "github", "website"),
    NodeType.WEBSITE: ("website", "github", "domain"),
    NodeType.ORGANIZATION: ("github", "website", "document"),
    NodeType.PROJECT: ("github",),
    NodeType.TECHNOLOGY: ("github",),
    NodeType.DOMAIN: ("domain", "website"),
    NodeType.DOCUMENT: ("document",),
    NodeType.IMAGE: ("visual",),
    NodeType.EVENT: ("website", "document", "visual"),
    NodeType.LOCATION: ("github", "website", "visual"),
    NodeType.EMAIL: ("github", "website", "domain", "document"),
}


def _item(edge: GraphEdge, graph: KnowledgeGraph) -> ReportItem | None:
    """Render one edge as a finding, naming what it points at.

    Returns None for an edge whose target is missing. That should not happen in
    a graph the builder produced, and inventing a placeholder label for one
    would put a finding in the report that names nothing.
    """
    target = graph.node(edge.target)
    if target is None:
        return None

    return ReportItem(
        label=target.label,
        confidence=round(edge.confidence.score, 3),
        evidence_ids=tuple(edge.evidence_ids),
        detail=_detail(target),
    )


def _detail(node: GraphNode) -> str:
    """A short qualifier for a finding, where the node carries one."""
    for key in ("platform", "role", "language", "kind"):
        if value := node.attributes.get(key):
            return value
    return ""


def _sources(evidence: list[Evidence]) -> list[SourceRecord]:
    """What contributed, and how far each is trusted.

    Grouped by collector rather than by URL. A reader weighing the report needs
    to know that GitHub supported eleven findings and a search snippet
    supported one — a flat list of twelve URLs does not carry that.

    Reliability is taken as the *lowest* any observation from that collector
    was assigned, not the highest or an average. A collector whose output is
    usually firm but was once a low-confidence guess should not present as
    uniformly firm, and the pessimistic reading is the one that fails safe.
    """
    grouped: dict[str, list[Evidence]] = {}
    for item in evidence:
        grouped.setdefault(item.collector, []).append(item)

    records = [
        SourceRecord(
            collector=collector,
            reliability=min(
                (item.source_reliability for item in items),
                key=_RELIABILITY_ORDER.index,
            ),
            observations=len(items),
            hosts=tuple(sorted({_host(item.source_url) for item in items} - {""})),
        )
        for collector, items in grouped.items()
    ]

    # Most-supporting first: a reader scanning the source list wants to know
    # what the report mostly rests on.
    return sorted(records, key=lambda record: (-record.observations, record.collector))


#: Weakest first, so `min` by index picks the least trustworthy observation a
#: collector produced. NOT_A_SOURCE sorts below everything because §16 forbids
#: AI output from ever being promoted to evidence — if one reaches this list it
#: must drag the collector down, not be averaged away.
_RELIABILITY_ORDER = (
    SourceReliability.NOT_A_SOURCE,
    SourceReliability.LOW,
    SourceReliability.MEDIUM,
    SourceReliability.HIGH,
)


def _host(url: str | None) -> str:
    """The host a URL points at, or empty when there is none."""
    if not url:
        return ""
    remainder = url.split("://", 1)[-1]
    return remainder.split("/", 1)[0]
