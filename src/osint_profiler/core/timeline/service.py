"""Building a timeline from what was collected.

The work here is mostly refusal. Evidence arrives carrying a `collected_at`
that is always present and almost never meaningful, and an `observed_at` that
is frequently absent. Building a timeline out of the first would produce a
chart showing when the investigation ran, dressed up as a chart of someone's
life.

So the service reads dates in order of what they actually establish — an
explicit validity window, then an observed date, and only then, clearly
labelled, the collection time — and it never promotes one to another.

Three things follow:

**Unplottable findings stay visible.** Every evidence record carries a
collection time, so nothing is literally undated — but a record whose only date
is unusable still cannot be placed, and it is listed rather than dropped. A
timeline that quietly omits evidence looks more complete than it is, which is
worse than looking incomplete.

**Precision is inferred, not assumed.** A date at midnight on the first of
January is a year, not an instant. Recording it as an instant would let two
findings from the same year be ordered against each other on the strength of a
formatting artefact.

**Nothing is placed in the future.** A date after collection time cannot
describe something already observed, so it is refused rather than plotted.
"""

from __future__ import annotations

from datetime import UTC, datetime

from osint_profiler.core.graph.model import GraphEdge, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import Evidence, EvidenceType
from osint_profiler.core.timeline.model import (
    TimeBasis,
    Timeline,
    TimelineEntry,
    TimePoint,
    TimePrecision,
    utc,
)

#: Evidence types mapped to the timeline category they belong under. Keeps a
#: document's publication apart from an account's creation when both are read.
CATEGORY_BY_EVIDENCE: dict[EvidenceType, str] = {
    EvidenceType.PROFILE: "accounts",
    EvidenceType.WEBSITE: "web presence",
    EvidenceType.DOCUMENT: "documents",
    EvidenceType.IMAGE: "images",
    EvidenceType.RELATION: "connections",
    EvidenceType.OBSERVATION: "observations",
}

#: Relation types whose validity windows are worth plotting as spans. These
#: are the ones where "when" is the interesting part.
SPAN_RELATIONS: frozenset[RelationType] = frozenset(
    {
        RelationType.CLAIMS_EMPLOYER,
        RelationType.CLAIMS_EDUCATION,
        RelationType.CLAIMS_LOCATION,
        RelationType.MEMBER_OF,
    }
)


class TimelineBuilder:
    """Assembles a timeline from evidence and graph relations."""

    def __init__(self, *, now: datetime | None = None) -> None:
        # Injectable so tests do not depend on the wall clock.
        self._now = now or datetime.now(UTC)

    def from_evidence(self, evidence: list[Evidence]) -> Timeline:
        """Build a timeline from evidence alone."""
        timeline = Timeline()

        for item in evidence:
            entry = self._entry_for(item)
            if entry is None:
                timeline.undated.append(item.normalized_value)
                continue
            timeline.add(entry)

        return timeline

    def from_graph(
        self, graph: KnowledgeGraph, evidence: list[Evidence] | None = None
    ) -> Timeline:
        """Build a timeline from graph relations, plus any evidence supplied.

        Relations contribute spans — an employment or a stay in a city — which
        is what makes a timeline readable as a sequence rather than a scatter
        of points.
        """
        timeline = self.from_evidence(evidence or [])

        for edge in graph.edges():
            entry = self._entry_for_edge(graph, edge.id)
            if entry is not None:
                timeline.add(entry)

        return timeline

    # -- evidence ----------------------------------------------------------

    def _entry_for(self, item: Evidence) -> TimelineEntry | None:
        """Turn one evidence record into a dated entry, if it has a date."""
        point = self._point_for(item)
        if point is None:
            return None

        return TimelineEntry(
            id=item.id,
            label=item.normalized_value,
            point=point,
            category=CATEGORY_BY_EVIDENCE.get(item.data_type, "observations"),
            evidence_ids=[item.id],
            source_url=item.source_url,
        )

    def _point_for(self, item: Evidence) -> TimePoint | None:
        """Read the best date an evidence record carries.

        Preference order is what each date establishes, not which is present:
        an observed date says when something was true, collection time only
        says when we looked.
        """
        if item.observed_at is not None:
            observed = utc(item.observed_at)
            if not self._is_plottable(observed):
                return None
            return TimePoint(
                when=observed,
                basis=TimeBasis.OBSERVED,
                precision=infer_precision(observed),
            )

        # Every evidence record carries a collection time, so this is always
        # available — and almost never what anyone wants. Kept, but labelled
        # for what it is: an operator has to see which entries are only
        # "when we looked".
        collected = utc(item.collected_at)
        if not self._is_plottable(collected):
            return None
        return TimePoint(
            when=collected,
            basis=TimeBasis.COLLECTED,
            precision=TimePrecision.EXACT,
        )

    # -- graph -------------------------------------------------------------

    def _entry_for_edge(
        self, graph: KnowledgeGraph, edge_id: str
    ) -> TimelineEntry | None:
        """Turn one relation into a dated entry or span."""
        edge = graph.edge(edge_id)
        if edge is None:
            return None

        source = graph.node(edge.source)
        target = graph.node(edge.target)
        if source is None or target is None:
            return None

        label = f"{source.label} {edge.relation_type.value} {target.label}"

        start = self._edge_start(edge)
        if start is None:
            return None

        until = None
        if edge.valid_to is not None and edge.relation_type in SPAN_RELATIONS:
            ended = utc(edge.valid_to)
            # An end date in the future is a claim about the future, not an
            # observation. It is dropped and the entry stays open-ended.
            if self._is_plottable(ended):
                until = TimePoint(
                    when=ended,
                    basis=TimeBasis.VALID_TO,
                    precision=infer_precision(ended),
                )

        return TimelineEntry(
            id=edge.id,
            label=label,
            point=start,
            category=_category_for(edge.relation_type),
            evidence_ids=list(edge.evidence_ids),
            until=until,
        )

    def _edge_start(self, edge: GraphEdge) -> TimePoint | None:
        """Read the date a relation began, in order of what it establishes."""
        for value, basis in (
            (edge.valid_from, TimeBasis.VALID_FROM),
            (edge.observed_at, TimeBasis.OBSERVED),
        ):
            if value is None:
                continue
            moment = utc(value)
            if self._is_plottable(moment):
                return TimePoint(
                    when=moment, basis=basis, precision=infer_precision(moment)
                )

        return None

    def _is_plottable(self, moment: datetime) -> bool:
        """Whether a date can describe something already observed.

        A future date cannot. Plotting one would put a claim about tomorrow on
        a timeline of what happened.
        """
        return moment <= self._now


def infer_precision(moment: datetime) -> TimePrecision:
    """Work out how precisely a date is actually known.

    Formats collapse: a year-only date becomes midnight on 1 January once it
    is a datetime, and an exact timestamp looks the same in the type system.
    Reading the precision back from the value is imperfect — a real event at
    midnight on New Year's Day exists — but treating every such date as an
    instant would let two findings from the same year be ordered against each
    other on a formatting artefact, which is the worse error.
    """
    if (moment.hour, moment.minute, moment.second) != (0, 0, 0):
        return TimePrecision.EXACT
    if (moment.month, moment.day) == (1, 1):
        return TimePrecision.YEAR
    if moment.day == 1:
        return TimePrecision.MONTH
    return TimePrecision.DAY


def _category_for(relation_type: RelationType) -> str:
    """Group a relation under a readable timeline heading."""
    if relation_type is RelationType.CLAIMS_EMPLOYER:
        return "employment"
    if relation_type is RelationType.CLAIMS_EDUCATION:
        return "education"
    if relation_type is RelationType.CLAIMS_LOCATION:
        return "location"
    if relation_type in (RelationType.CREATED, RelationType.AUTHORED):
        return "work"
    if relation_type is RelationType.ATTENDED:
        return "events"
    return "connections"
