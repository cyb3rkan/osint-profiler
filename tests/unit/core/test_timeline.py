"""Temporal intelligence tests.

The errors this layer exists to prevent are all about pretending to know when
something happened: treating collection time as observation time, ordering two
year-precision dates against each other, or quietly dropping undated evidence
so the timeline looks complete.
"""

from __future__ import annotations

from datetime import UTC, datetime

from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
)
from osint_profiler.core.timeline.model import (
    TimeBasis,
    Timeline,
    TimelineEntry,
    TimePoint,
    TimePrecision,
    utc,
)
from osint_profiler.core.timeline.service import TimelineBuilder, infer_precision

NOW = datetime(2026, 6, 1, tzinfo=UTC)


def evidence(
    evidence_id: str,
    value: str = "something",
    *,
    observed_at: datetime | None = None,
    collected_at: datetime | None = None,
    data_type: EvidenceType = EvidenceType.OBSERVATION,
    source_url: str | None = "https://github.com/erkan",
) -> Evidence:
    item = Evidence(
        id=evidence_id,
        source_type="github",
        source_url=source_url,
        collector="github",
        data_type=data_type,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.8),
        source_reliability=SourceReliability.MEDIUM,
        observed_at=observed_at,
    )
    if collected_at is not None:
        item.collected_at = collected_at
    return item


def builder() -> TimelineBuilder:
    return TimelineBuilder(now=NOW)


class TestCollectionTimeIsNotObservationTime:
    """The central confusion this module exists to prevent."""

    def test_an_observed_date_is_preferred_over_collection_time(self) -> None:
        item = evidence(
            "ev-1",
            observed_at=datetime(2019, 4, 1, tzinfo=UTC),
            collected_at=datetime(2026, 5, 1, tzinfo=UTC),
        )

        timeline = builder().from_evidence([item])

        assert timeline.entries[0].when.year == 2019
        assert timeline.entries[0].point.basis is TimeBasis.OBSERVED

    def test_collection_time_is_kept_but_labelled(self) -> None:
        """Not dropped — but an operator must see it is 'when we looked'."""
        item = evidence("ev-1", collected_at=datetime(2026, 5, 1, tzinfo=UTC))

        timeline = builder().from_evidence([item])

        assert timeline.entries[0].point.basis is TimeBasis.COLLECTED
        assert timeline.entries[0].is_reliable is False

    def test_collection_time_carries_far_less_confidence(self) -> None:
        observed = TimePoint(NOW, TimeBasis.OBSERVED)
        collected = TimePoint(NOW, TimeBasis.COLLECTED)

        assert collected.confidence < observed.confidence / 2

    def test_reliable_entries_exclude_collection_only_ones(self) -> None:
        timeline = builder().from_evidence(
            [
                evidence("ev-1", observed_at=datetime(2020, 3, 5, tzinfo=UTC)),
                evidence("ev-2", collected_at=datetime(2026, 5, 1, tzinfo=UTC)),
            ]
        )

        assert len(timeline.entries) == 2
        assert len(timeline.reliable) == 1

    def test_the_span_is_measured_from_reliable_entries_only(self) -> None:
        """Otherwise every timeline stretches to the day the tool was run."""
        timeline = builder().from_evidence(
            [
                evidence("ev-1", observed_at=datetime(2020, 3, 5, tzinfo=UTC)),
                evidence("ev-2", observed_at=datetime(2020, 6, 5, tzinfo=UTC)),
                evidence("ev-3", collected_at=datetime(2026, 5, 1, tzinfo=UTC)),
            ]
        )

        assert timeline.span_days == 92


class TestPrecisionIsNotInvented:
    """A year is a year, however it is stored."""

    def test_a_year_only_date_is_recognized(self) -> None:
        assert infer_precision(datetime(2019, 1, 1, tzinfo=UTC)) is TimePrecision.YEAR

    def test_a_month_only_date_is_recognized(self) -> None:
        assert infer_precision(datetime(2019, 4, 1, tzinfo=UTC)) is TimePrecision.MONTH

    def test_a_day_date_is_recognized(self) -> None:
        assert infer_precision(datetime(2019, 4, 15, tzinfo=UTC)) is TimePrecision.DAY

    def test_a_timestamp_is_exact(self) -> None:
        assert (
            infer_precision(datetime(2019, 4, 15, 10, 30, tzinfo=UTC))
            is TimePrecision.EXACT
        )

    def test_a_year_precision_date_prints_as_a_year(self) -> None:
        """Printing a full timestamp would show precision nobody established."""
        point = TimePoint(
            datetime(2019, 1, 1, tzinfo=UTC), TimeBasis.OBSERVED, TimePrecision.YEAR
        )

        assert point.describe() == "2019"

    def test_a_month_precision_date_prints_as_a_month(self) -> None:
        point = TimePoint(
            datetime(2019, 4, 1, tzinfo=UTC), TimeBasis.OBSERVED, TimePrecision.MONTH
        )

        assert point.describe() == "2019-04"

    def test_precision_discounts_confidence(self) -> None:
        exact = TimePoint(NOW, TimeBasis.OBSERVED, TimePrecision.EXACT)
        yearly = TimePoint(NOW, TimeBasis.OBSERVED, TimePrecision.YEAR)

        assert yearly.confidence < exact.confidence

    def test_two_year_precision_dates_in_one_year_are_not_ordered(self) -> None:
        """Ordering them would invent a sequence the evidence does not carry."""
        march = TimePoint(
            datetime(2019, 3, 1, tzinfo=UTC), TimeBasis.OBSERVED, TimePrecision.YEAR
        )
        october = TimePoint(
            datetime(2019, 10, 1, tzinfo=UTC), TimeBasis.OBSERVED, TimePrecision.YEAR
        )

        assert march.overlaps(october) is True

    def test_two_exact_dates_a_week_apart_are_ordered(self) -> None:
        first = TimePoint(datetime(2019, 3, 1, 9, tzinfo=UTC), TimeBasis.OBSERVED)
        second = TimePoint(datetime(2019, 3, 8, 9, tzinfo=UTC), TimeBasis.OBSERVED)

        assert first.overlaps(second) is False

    def test_years_apart_never_overlap_even_at_year_precision(self) -> None:
        first = TimePoint(
            datetime(2019, 1, 1, tzinfo=UTC), TimeBasis.OBSERVED, TimePrecision.YEAR
        )
        second = TimePoint(
            datetime(2024, 1, 1, tzinfo=UTC), TimeBasis.OBSERVED, TimePrecision.YEAR
        )

        assert first.overlaps(second) is False


class TestUnplottableFindingsStayVisible:
    """A timeline that omits evidence looks more complete than it is.

    Every evidence record carries a collection time, so nothing is literally
    undated — but a record whose only date is unusable still cannot be plotted,
    and it must not disappear because of that.
    """

    def test_a_finding_with_no_usable_date_is_listed_rather_than_dropped(
        self,
    ) -> None:
        item = evidence(
            "ev-1", "a finding", collected_at=datetime(2030, 1, 1, tzinfo=UTC)
        )

        timeline = builder().from_evidence([item])

        assert timeline.entries == []
        assert timeline.undated == ["a finding"]

    def test_unplottable_findings_do_not_hide_the_plottable_ones(self) -> None:
        first = evidence("ev-1", "dated", observed_at=datetime(2020, 1, 5, tzinfo=UTC))
        second = evidence(
            "ev-2", "unplottable", collected_at=datetime(2030, 1, 1, tzinfo=UTC)
        )

        timeline = builder().from_evidence([first, second])

        assert len(timeline.entries) == 1
        assert len(timeline.undated) == 1

    def test_every_evidence_record_carries_at_least_a_collection_time(self) -> None:
        """Which is why the fallback basis exists at all."""
        item = evidence("ev-1", "a finding")

        assert item.collected_at is not None


class TestNothingIsPlacedInTheFuture:
    """A future date cannot describe something already observed."""

    def test_a_future_observed_date_is_refused(self) -> None:
        item = evidence("ev-1", observed_at=datetime(2030, 1, 1, tzinfo=UTC))

        timeline = builder().from_evidence([item])

        assert timeline.entries == []
        assert timeline.undated == ["something"]

    def test_a_future_collection_date_is_refused(self) -> None:
        item = evidence("ev-1", collected_at=datetime(2030, 1, 1, tzinfo=UTC))

        timeline = builder().from_evidence([item])

        assert timeline.entries == []


class TestOrdering:
    def test_entries_come_back_in_order(self) -> None:
        timeline = builder().from_evidence(
            [
                evidence("ev-1", "later", observed_at=datetime(2024, 1, 5, tzinfo=UTC)),
                evidence("ev-2", "earlier", observed_at=datetime(2019, 1, 5, tzinfo=UTC)),
            ]
        )

        assert [e.label for e in timeline.entries] == ["earlier", "later"]

    def test_a_better_dated_entry_sorts_first_on_a_tie(self) -> None:
        """Same day: the real observation outranks 'when we looked'."""
        same_day = datetime(2020, 5, 5, tzinfo=UTC)
        timeline = builder().from_evidence(
            [
                evidence("ev-1", "collected", collected_at=same_day),
                evidence("ev-2", "observed", observed_at=same_day),
            ]
        )

        assert timeline.entries[0].label == "observed"

    def test_earliest_and_latest_are_exposed(self) -> None:
        timeline = builder().from_evidence(
            [
                evidence("ev-1", "a", observed_at=datetime(2019, 1, 5, tzinfo=UTC)),
                evidence("ev-2", "b", observed_at=datetime(2024, 1, 5, tzinfo=UTC)),
            ]
        )

        assert timeline.earliest is not None
        assert timeline.latest is not None
        assert timeline.earliest.label == "a"
        assert timeline.latest.label == "b"

    def test_an_empty_timeline_has_no_bounds(self) -> None:
        timeline = Timeline()

        assert timeline.earliest is None
        assert timeline.span_days is None


class TestGraphRelations:
    """Relations contribute spans, which is what makes a timeline a sequence."""

    def _graph_with_employment(
        self, *, valid_to: datetime | None = None
    ) -> KnowledgeGraph:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"]
        )
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1"],
            valid_from=datetime(2019, 1, 1, tzinfo=UTC),
            valid_to=valid_to,
        )
        return graph

    def test_a_relation_with_a_validity_window_becomes_a_span(self) -> None:
        graph = self._graph_with_employment(valid_to=datetime(2022, 6, 1, tzinfo=UTC))

        timeline = builder().from_graph(graph)

        assert timeline.entries[0].is_span is True

    def test_a_span_prints_both_ends(self) -> None:
        graph = self._graph_with_employment(valid_to=datetime(2022, 6, 1, tzinfo=UTC))

        described = builder().from_graph(graph).entries[0].describe()

        assert "2019" in described
        assert "2022-06" in described

    def test_an_open_ended_relation_is_not_a_span(self) -> None:
        graph = self._graph_with_employment()

        assert builder().from_graph(graph).entries[0].is_span is False

    def test_a_future_end_date_leaves_the_span_open(self) -> None:
        """A claim about the future is not an observation."""
        graph = self._graph_with_employment(valid_to=datetime(2030, 1, 1, tzinfo=UTC))

        assert builder().from_graph(graph).entries[0].is_span is False

    def test_a_relation_without_dates_is_not_plotted(self) -> None:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"])

        assert builder().from_graph(graph).entries == []

    def test_a_relation_entry_names_both_nodes(self) -> None:
        graph = self._graph_with_employment()

        label = builder().from_graph(graph).entries[0].label

        assert "Erkan Şahin" in label
        assert "Example Corp" in label

    def test_a_relation_carries_its_evidence(self) -> None:
        graph = self._graph_with_employment()

        assert builder().from_graph(graph).entries[0].evidence_ids == ["ev-1"]

    def test_relations_and_evidence_combine_into_one_timeline(self) -> None:
        graph = self._graph_with_employment()
        item = evidence("ev-2", "a document", observed_at=datetime(2021, 3, 5, tzinfo=UTC))

        timeline = builder().from_graph(graph, [item])

        assert len(timeline) == 2


class TestCategories:
    def test_employment_relations_are_categorized(self) -> None:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])
        graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1"],
            valid_from=datetime(2019, 1, 1, tzinfo=UTC),
        )

        assert "employment" in builder().from_graph(graph).by_category()

    def test_documents_are_categorized(self) -> None:
        item = evidence(
            "ev-1",
            "thesis.pdf",
            observed_at=datetime(2024, 6, 1, tzinfo=UTC),
            data_type=EvidenceType.DOCUMENT,
        )

        assert "documents" in builder().from_evidence([item]).by_category()

    def test_entries_can_be_filtered_by_year(self) -> None:
        timeline = builder().from_evidence(
            [
                evidence("ev-1", "a", observed_at=datetime(2019, 5, 5, tzinfo=UTC)),
                evidence("ev-2", "b", observed_at=datetime(2024, 5, 5, tzinfo=UTC)),
            ]
        )

        assert [e.label for e in timeline.in_year(2019)] == ["a"]

    def test_entries_can_be_filtered_by_range(self) -> None:
        timeline = builder().from_evidence(
            [
                evidence("ev-1", "a", observed_at=datetime(2019, 5, 5, tzinfo=UTC)),
                evidence("ev-2", "b", observed_at=datetime(2024, 5, 5, tzinfo=UTC)),
            ]
        )

        found = timeline.between(
            datetime(2020, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC)
        )

        assert [e.label for e in found] == ["b"]


class TestNaiveDatetimes:
    """Parsed documents and APIs deliver naive datetimes; comparing them raises."""

    def test_a_naive_datetime_is_treated_as_utc(self) -> None:
        assert utc(datetime(2020, 1, 1)).tzinfo is UTC

    def test_an_aware_datetime_is_left_alone(self) -> None:
        moment = datetime(2020, 1, 1, tzinfo=UTC)

        assert utc(moment) is moment

    def test_naive_evidence_dates_do_not_raise(self) -> None:
        item = evidence("ev-1", observed_at=datetime(2020, 3, 5))

        timeline = builder().from_evidence([item])

        assert len(timeline) == 1


class TestRealisticTimeline:
    """The shape the platform's own example produces: Elazığ, then Istanbul."""

    def test_a_move_reads_as_a_sequence_not_a_contradiction(self) -> None:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        elazig = graph.add_node(NodeType.LOCATION, "Elazığ", evidence_ids=["ev-1"])
        istanbul = graph.add_node(NodeType.LOCATION, "İstanbul", evidence_ids=["ev-2"])

        graph.add_edge(
            person,
            elazig,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-1"],
            valid_from=datetime(2022, 1, 1, tzinfo=UTC),
            valid_to=datetime(2023, 6, 1, tzinfo=UTC),
        )
        graph.add_edge(
            person,
            istanbul,
            RelationType.CLAIMS_LOCATION,
            evidence_ids=["ev-2"],
            valid_from=datetime(2023, 7, 1, tzinfo=UTC),
        )

        timeline = builder().from_graph(graph)

        assert len(timeline) == 2
        assert "Elazığ" in timeline.entries[0].label
        assert "İstanbul" in timeline.entries[1].label
        # The two do not overlap, so this is a move rather than a conflict.
        assert timeline.entries[0].until is not None
        assert timeline.entries[0].until.when < timeline.entries[1].when

    def test_every_entry_can_name_the_evidence_behind_it(self) -> None:
        timeline = builder().from_evidence(
            [evidence("ev-1", "a", observed_at=datetime(2020, 3, 5, tzinfo=UTC))]
        )

        assert timeline.entries[0].evidence_ids == ["ev-1"]


class TestTimelineEntryRendering:
    def test_an_entry_describes_itself_readably(self) -> None:
        entry = TimelineEntry(
            id="e1",
            label="graduated",
            point=TimePoint(
                datetime(2024, 1, 1, tzinfo=UTC), TimeBasis.OBSERVED, TimePrecision.YEAR
            ),
        )

        assert entry.describe() == "2024  graduated"

    def test_adding_an_entry_keeps_the_timeline_sorted(self) -> None:
        timeline = Timeline()
        timeline.add(
            TimelineEntry(
                id="e2",
                label="later",
                point=TimePoint(datetime(2024, 1, 5, tzinfo=UTC), TimeBasis.OBSERVED),
            )
        )
        timeline.add(
            TimelineEntry(
                id="e1",
                label="earlier",
                point=TimePoint(datetime(2019, 1, 5, tzinfo=UTC), TimeBasis.OBSERVED),
            )
        )

        assert [e.label for e in timeline.entries] == ["earlier", "later"]
