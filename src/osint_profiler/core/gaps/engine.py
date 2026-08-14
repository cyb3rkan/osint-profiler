"""Deriving what an investigation cannot support from what it holds.

The engine reads three things — the graph, the evidence behind it, and the
contradiction engine's verdicts — and produces the four kinds of gap. It
computes nothing that those inputs do not already establish, and that
restriction is what keeps a gaps section honest: a module that could decide for
itself that two sources disagree would be second-guessing the engine built to
make exactly that call, and the two would eventually disagree with each other.

So the division of labour is strict:

* **Conflicts** come from the contradiction engine's report, read as-is.
* **Weak and unverified** come from evidence count and reliability, both stored.
* **Unknowns** come from the area catalogue, which declares what was expected.

The distinction between *weak* and *unverified* is the one worth stating
plainly, because collapsing it is the easy mistake. A claim from one
low-reliability source is weak — it may well be wrong. A claim from one
high-reliability source is unverified — it is probably right, but nothing
independent has confirmed it. Reporting both as "needs work" tells an operator
to spend equal effort on them, which is the wrong instruction in both cases.

Everything here is phrased as a statement about the investigation, never about
the subject. "No employer found" is a fact about our collection; "has no
employer" would be a claim about a person that no absence could support.
"""

from __future__ import annotations

from collections import defaultdict

from osint_profiler.core.contradiction.model import (
    Conflict,
    ConflictKind,
    ContradictionReport,
)
from osint_profiler.core.gaps.areas import DEFAULT_AREAS, area_for_relation
from osint_profiler.core.gaps.model import (
    SOLID_CONFIDENCE,
    WEAK_CONFIDENCE,
    WEAK_RELIABILITY,
    Gap,
    GapKind,
    GapPriority,
    GapReport,
    IntelligenceArea,
)
from osint_profiler.core.graph.model import GraphEdge
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import Evidence, SourceReliability, VerificationState

#: Number of independent observations at which a claim stops being a single
#: source's word. Two is the threshold because corroboration is the whole
#: point: one source repeated is still one source.
CORROBORATION_MINIMUM = 2


class GapEngine:
    """Reports what an investigation cannot currently support."""

    def __init__(
        self,
        *,
        areas: tuple[IntelligenceArea, ...] = DEFAULT_AREAS,
        weak_confidence: float = WEAK_CONFIDENCE,
        solid_confidence: float = SOLID_CONFIDENCE,
    ) -> None:
        self.areas = areas
        self.weak_confidence = weak_confidence
        self.solid_confidence = solid_confidence

    def analyse(
        self,
        graph: KnowledgeGraph,
        *,
        evidence: list[Evidence] | None = None,
        contradictions: ContradictionReport | None = None,
    ) -> GapReport:
        """Derive every kind of gap from what the investigation holds.

        Evidence and contradictions are optional so the engine can run on a
        graph alone. Passing neither does not produce a cleaner report — it
        produces one that cannot distinguish weak support from strong, which
        is stated in the gaps themselves rather than silently assumed away.
        """
        by_id = {item.id: item for item in (evidence or [])}
        report = GapReport()

        edges_by_area = self._group_edges_by_area(graph)

        self._add_unknowns(report, edges_by_area)
        self._add_support_gaps(
            report,
            edges_by_area,
            by_id,
            graph,
            disputed=_disputed_evidence(contradictions),
        )
        self._add_conflicts(report, contradictions)

        report.gaps.sort(key=_worst_first)
        return report

    # -- unknowns ----------------------------------------------------------

    def _group_edges_by_area(
        self, graph: KnowledgeGraph
    ) -> dict[str, list[GraphEdge]]:
        """Bucket the graph's edges by the intelligence area they populate.

        Edges outside the catalogue are dropped: structural links say nothing
        about the subject, so their presence or absence is not a gap.
        """
        grouped: dict[str, list[GraphEdge]] = defaultdict(list)
        for edge in graph.edges():
            area = area_for_relation(edge.relation_type.value, self.areas)
            if area is not None:
                grouped[area.name].append(edge)
        return grouped

    def _add_unknowns(
        self, report: GapReport, edges_by_area: dict[str, list[GraphEdge]]
    ) -> None:
        """Report every declared area the investigation reached nothing in."""
        for area in self.areas:
            if edges_by_area.get(area.name):
                continue
            report.gaps.append(
                Gap(
                    area=area.name,
                    kind=GapKind.UNKNOWN,
                    priority=area.priority,
                    # Phrased about the collection, not the person: nothing
                    # about an empty result supports a claim of absence.
                    detail="nothing found",
                    suggestion=area.suggestion,
                )
            )

    # -- weak and unverified -----------------------------------------------

    def _add_support_gaps(
        self,
        report: GapReport,
        edges_by_area: dict[str, list[GraphEdge]],
        evidence: dict[str, Evidence],
        graph: KnowledgeGraph,
        *,
        disputed: frozenset[str],
    ) -> None:
        """Classify how well each found claim is actually supported."""
        for area in self.areas:
            edges = edges_by_area.get(area.name, [])
            if not edges:
                continue

            solid = 0
            for edge in edges:
                gap = self._assess_edge(edge, area, evidence, graph)
                if gap is None:
                    solid += 1
                elif _is_already_disputed(gap, edge, disputed):
                    # Telling an operator that a claim already flagged as
                    # conflicting also wants a second source is the same
                    # instruction twice. The conflict is the larger finding
                    # and it subsumes this one.
                    continue
                else:
                    report.gaps.append(gap)

            # An area counts as covered when something in it stands on its own.
            # A section made entirely of weak claims is not coverage, and
            # counting it as such would let a thin investigation score well.
            if solid:
                report.covered_areas.append(area.name)

    def _assess_edge(
        self,
        edge: GraphEdge,
        area: IntelligenceArea,
        evidence: dict[str, Evidence],
        graph: KnowledgeGraph,
    ) -> Gap | None:
        """Return the gap this claim represents, or None if it stands up."""
        label = self._label_for(edge, graph)
        sources = [evidence[eid] for eid in edge.evidence_ids if eid in evidence]

        # Cited evidence the store cannot produce is worse than thin support:
        # the claim asserts a basis that is not there to inspect.
        missing = len(edge.evidence_ids) - len(sources)
        if sources and missing:
            return Gap(
                area=area.name,
                kind=GapKind.WEAK,
                priority=area.priority,
                detail=(
                    f"{missing} of {len(edge.evidence_ids)} cited observations "
                    "are no longer in the evidence store"
                ),
                suggestion="Re-run the collector that produced this claim.",
                value=label,
                evidence_ids=list(edge.evidence_ids),
                confidence=edge.confidence.score,
            )

        if self._is_weak(edge, sources):
            return Gap(
                area=area.name,
                kind=GapKind.WEAK,
                priority=area.priority,
                detail=self._weakness_reason(edge, sources),
                suggestion=area.suggestion,
                value=label,
                evidence_ids=list(edge.evidence_ids),
                confidence=edge.confidence.score,
            )

        if self._is_unverified(edge):
            return Gap(
                area=area.name,
                kind=GapKind.UNVERIFIED,
                priority=_lowered(area.priority),
                detail=(
                    f"supported by {len(edge.evidence_ids)} observation(s) from "
                    "a single source; nothing independent confirms it"
                ),
                suggestion="Look for a second, independent source.",
                value=label,
                evidence_ids=list(edge.evidence_ids),
                confidence=edge.confidence.score,
            )

        return None

    def _is_weak(self, edge: GraphEdge, sources: list[Evidence]) -> bool:
        """Whether this claim is too thinly supported to rely on."""
        if edge.confidence.score < self.weak_confidence:
            return True
        if edge.verification_state is VerificationState.WEAK:
            return True
        # Every source being low-reliability makes the claim weak however many
        # of them there are: five reposts of one rumour is still one rumour.
        return bool(sources) and all(
            item.source_reliability in WEAK_RELIABILITY for item in sources
        )

    def _is_unverified(self, edge: GraphEdge) -> bool:
        """Whether this claim is sound but uncorroborated."""
        if edge.verification_state is VerificationState.VERIFIED:
            return False
        if len(edge.evidence_ids) >= CORROBORATION_MINIMUM:
            return False
        return edge.confidence.score < self.solid_confidence or (
            edge.verification_state is VerificationState.UNVERIFIED
        )

    def _weakness_reason(self, edge: GraphEdge, sources: list[Evidence]) -> str:
        """Say specifically why this claim is thin, not merely that it is."""
        if edge.verification_state is VerificationState.WEAK:
            return "marked weak when it was collected"
        if sources and all(
            item.source_reliability in WEAK_RELIABILITY for item in sources
        ):
            count = len(sources)
            return (
                f"rests on {count} low-reliability source(s); "
                "a search snippet is a lead, not support"
            )
        if not sources and edge.evidence_ids:
            return "the evidence behind it is not available to inspect"
        return f"confidence {edge.confidence.score:.2f} is below the usable threshold"

    @staticmethod
    def _label_for(edge: GraphEdge, graph: KnowledgeGraph) -> str:
        """Name the claim as an operator would read it."""
        target = graph.node(edge.target)
        return target.label if target is not None else edge.target

    # -- conflicts ---------------------------------------------------------

    def _add_conflicts(
        self, report: GapReport, contradictions: ContradictionReport | None
    ) -> None:
        """Read the contradiction engine's verdicts; do not re-derive them.

        Only what that engine flagged as needing attention becomes a gap. A
        succession is a resolved question, and repeating it here would tell an
        operator to go and settle something already settled.
        """
        if contradictions is None:
            return

        for conflict in contradictions.needs_attention:
            report.gaps.append(
                Gap(
                    area=_area_name_for(conflict),
                    kind=GapKind.CONFLICTING,
                    priority=_priority_for(conflict),
                    detail=(
                        f"{conflict.left.value} vs {conflict.right.value} — "
                        f"{conflict.explanation}"
                    ),
                    suggestion=_conflict_suggestion(conflict),
                    value=conflict.display_attribute,
                    evidence_ids=list(conflict.evidence_ids)
                    or list(conflict.left.evidence_ids)
                    + list(conflict.right.evidence_ids),
                    confidence=min(
                        conflict.left.confidence, conflict.right.confidence
                    ),
                )
            )


#: Contradiction attributes mapped onto the areas they belong to, so a location
#: conflict lands in the same section as a location unknown. Without this a
#: reader would have to correlate two differently-named lists by hand.
_ATTRIBUTE_AREAS: dict[str, str] = {
    "location": "location",
    "employer": "employment",
    "education": "education",
    "email": "contact",
    "username": "identity",
    "domain": "domains",
    "technology": "technical_footprint",
    "membership": "affiliations",
    "full_name": "identity",
    "birth_year": "identity",
    "graduation_year": "education",
    "job_title": "employment",
    "profile": "digital_presence",
}


def _disputed_evidence(contradictions: ContradictionReport | None) -> frozenset[str]:
    """Evidence ids already named in a conflict needing attention.

    Used to keep one shaky claim from being reported twice. A claim that
    conflicts with another is by definition uncorroborated, so it would
    otherwise appear once as the conflict and again as an unverified single
    source — the same problem, described twice, in two different rows.
    """
    if contradictions is None:
        return frozenset()

    ids: set[str] = set()
    for conflict in contradictions.needs_attention:
        ids.update(conflict.left.evidence_ids)
        ids.update(conflict.right.evidence_ids)
    return frozenset(ids)


def _is_already_disputed(
    gap: Gap, edge: GraphEdge, disputed: frozenset[str]
) -> bool:
    """Whether a conflict already covers what this gap would say.

    Only unverified gaps are absorbed. A *weak* claim carries information the
    conflict does not — that one of the competing sides barely stands up at all
    — and dropping it would hide the very thing that might settle the dispute.
    """
    if gap.kind is not GapKind.UNVERIFIED:
        return False
    return any(evidence_id in disputed for evidence_id in edge.evidence_ids)


def _area_name_for(conflict: Conflict) -> str:
    """Place a conflict in the area a reader would look for it in."""
    return _ATTRIBUTE_AREAS.get(conflict.display_attribute, conflict.display_attribute)


def _priority_for(conflict: Conflict) -> GapPriority:
    """Rank a conflict by how much it undermines the rest of the picture.

    A true contradiction outranks an unresolved one: the first says two
    supported sources cannot both be right, which raises the possibility that
    the evidence describes two different people — this platform's worst failure.
    """
    if conflict.kind is ConflictKind.CONTRADICTION:
        return GapPriority.HIGH
    return GapPriority.MEDIUM


def _conflict_suggestion(conflict: Conflict) -> str:
    """What would settle this particular disagreement."""
    if not (conflict.left.is_dated or conflict.right.is_dated):
        # By far the most common case: two claims that would sit happily in
        # sequence if anything placed them in time.
        return "Find a date for either claim; they may simply be sequential."
    return "Find a third source to settle which claim holds."


def _lowered(priority: GapPriority) -> GapPriority:
    """Drop a priority one level.

    Used for unverified claims: something found and probably right is a
    smaller problem than something not found at all, and ranking them equally
    would push genuine blind spots below claims that merely want a second
    source.
    """
    return {
        GapPriority.HIGH: GapPriority.MEDIUM,
        GapPriority.MEDIUM: GapPriority.LOW,
        GapPriority.LOW: GapPriority.LOW,
    }[priority]


def _worst_first(gap: Gap) -> tuple[int, int, str]:
    """Order gaps by what an operator should deal with first."""
    priority_rank = {
        GapPriority.HIGH: 0,
        GapPriority.MEDIUM: 1,
        GapPriority.LOW: 2,
    }
    kind_rank = {
        GapKind.CONFLICTING: 0,
        GapKind.UNKNOWN: 1,
        GapKind.WEAK: 2,
        GapKind.UNVERIFIED: 3,
    }
    return (priority_rank[gap.priority], kind_rank[gap.kind], gap.area)


#: Re-exported so callers can reason about reliability without reaching past
#: this module into the evidence layer.
__all__ = [
    "CORROBORATION_MINIMUM",
    "GapEngine",
    "SourceReliability",
]
