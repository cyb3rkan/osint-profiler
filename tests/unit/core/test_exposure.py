"""Tests for exposure scoring (§45).

Most of these are about what the score must refuse to say. The arithmetic is
simple enough to read; the risk is a number that gets interpreted as a verdict
about a person, and the properties below are what keep it from becoming one.
"""

from __future__ import annotations

from osint_profiler.core.exposure import (
    Dimension,
    DimensionScore,
    ExposureReport,
    Level,
    level_for,
    score_exposure,
)
from osint_profiler.core.exposure.engine import (
    BINARY_CORROBORATED_SCORE,
    BINARY_SCORE,
    FULL_AT,
    MINIMUM_TO_REPORT,
    NODES_FOR,
)
from osint_profiler.core.graph.model import NodeType
from osint_profiler.core.graph.service import KnowledgeGraph


def graph_with(*nodes: tuple[NodeType, str]) -> KnowledgeGraph:
    """A graph of collected (non-seed) nodes, each citing its own evidence."""
    graph = KnowledgeGraph()
    for index, (node_type, label) in enumerate(nodes):
        graph.add_node(
            node_type, label, evidence_ids=[f"ev-{index}"], confidence=0.5
        )
    return graph


class TestWhatTheScoreRefusesToSay:
    """§45 is a self-assessment instrument, not a target assessment."""

    def test_no_sensitive_dimension_exists(self) -> None:
        """§15: not weighted low — absent, so nothing can populate it later."""
        forbidden = {
            "religion",
            "health",
            "sexuality",
            "politics",
            "political",
            "ethnicity",
            "family",
            "relationship",
        }
        names = {dimension.value for dimension in Dimension}

        assert not (names & forbidden)

    def test_no_dimension_names_a_technique(self) -> None:
        """A dimension called `phishable` would be the first half of a plan."""
        techniques = {
            "phish",
            "password",
            "credential",
            "brute",
            "attack",
            "exploit",
            "bypass",
            "target",
            "vulnerab",
        }
        for dimension in Dimension:
            assert not any(word in dimension.value for word in techniques)

    def test_findings_describe_what_is_findable_not_what_it_enables(self) -> None:
        graph = graph_with(
            (NodeType.PERSON, "Someone"),
            (NodeType.LOCATION, "Somewhere"),
        )

        report = score_exposure(graph, evidence_count=2)

        for item in report.dimensions:
            lowered = item.finding.lower()
            assert "attack" not in lowered
            assert "vulnerab" not in lowered
            assert "risk" not in lowered

    def test_the_caveat_says_a_low_score_is_not_safety(self) -> None:
        caveat = ExposureReport().caveat().lower()

        assert "not how vulnerable" in caveat
        assert "found little" in caveat


class TestNothingIsScoredThatWasNotObserved:
    def test_an_empty_graph_scores_nothing(self) -> None:
        report = score_exposure(KnowledgeGraph())

        assert report.dimensions == []
        assert report.score == 0.0
        assert len(report.unexamined) == len(Dimension)

    def test_a_dimension_with_no_nodes_is_unexamined_not_zero(self) -> None:
        """The distinction the whole report turns on."""
        report = score_exposure(graph_with((NodeType.PERSON, "Someone")))

        assert Dimension.AFFILIATION in report.unexamined
        scored = {item.dimension for item in report.dimensions}
        assert Dimension.AFFILIATION not in scored

    def test_a_seed_node_is_not_counted_as_an_exposure(self) -> None:
        """Reporting the operator's own input back as a discovery is circular."""
        graph = KnowledgeGraph()
        graph.add_node(NodeType.PERSON, "Erkan", is_seed=True, confidence=0.9)

        report = score_exposure(graph)

        assert Dimension.IDENTITY in report.unexamined

    def test_the_graph_refuses_a_node_with_neither_evidence_nor_seed_status(
        self,
    ) -> None:
        """The guard is upstream, which is where it belongs.

        The scorer also checks — an unevidenced node reaching it would go to
        `unexamined` — but a node that cannot explain why it is in the graph
        never gets that far, so exposure inherits the property rather than
        re-deciding it.
        """
        import pytest

        from osint_profiler.core.graph.model import GraphError

        graph = KnowledgeGraph()
        with pytest.raises(GraphError):
            graph.add_node(NodeType.PERSON, "Someone", confidence=0.5)

    def test_every_scored_dimension_cites_evidence(self) -> None:
        graph = graph_with(
            (NodeType.PERSON, "Someone"),
            (NodeType.PROJECT, "a/b"),
        )

        report = score_exposure(graph, evidence_count=2)

        assert report.dimensions
        for item in report.dimensions:
            assert item.evidence_ids


class TestMinimumToReport:
    """Below its own floor, a dimension has not happened yet."""

    def test_one_profile_is_not_handle_reuse(self) -> None:
        report = score_exposure(graph_with((NodeType.PROFILE, "x.test/a")))

        assert Dimension.HANDLE_REUSE in report.unexamined

    def test_two_profiles_are_handle_reuse(self) -> None:
        report = score_exposure(
            graph_with(
                (NodeType.PROFILE, "x.test/a"),
                (NodeType.PROFILE, "y.test/a"),
            )
        )

        scored = {item.dimension for item in report.dimensions}
        assert Dimension.HANDLE_REUSE in scored

    def test_one_website_is_not_a_presence_spread(self) -> None:
        report = score_exposure(graph_with((NodeType.WEBSITE, "https://a.test")))

        assert Dimension.PRESENCE in report.unexamined

    def test_every_floor_is_below_its_ceiling(self) -> None:
        """A floor above the ceiling would make a dimension unreachable."""
        for dimension, floor in MINIMUM_TO_REPORT.items():
            assert floor <= FULL_AT[dimension]


class TestBinaryDimensions:
    """A name is readable or it is not; writing it twice changes nothing."""

    def test_one_source_naming_someone_is_not_broad(self) -> None:
        report = score_exposure(graph_with((NodeType.PERSON, "Someone")))

        identity = next(
            item for item in report.dimensions if item.dimension is Dimension.IDENTITY
        )
        assert identity.score == BINARY_SCORE
        assert identity.level is not Level.BROAD

    def test_two_sources_naming_someone_is_broad(self) -> None:
        graph = KnowledgeGraph()
        graph.add_node(
            NodeType.PERSON, "Someone", evidence_ids=["ev-1", "ev-2"], confidence=0.5
        )

        report = score_exposure(graph)

        identity = next(
            item for item in report.dimensions if item.dimension is Dimension.IDENTITY
        )
        assert identity.score == BINARY_CORROBORATED_SCORE
        assert identity.level is Level.BROAD

    def test_corroboration_raises_the_score(self) -> None:
        assert BINARY_SCORE < BINARY_CORROBORATED_SCORE


class TestConclusiveness:
    """A partial score read as a whole one is this report's worst failure."""

    def test_one_dimension_is_not_a_picture(self) -> None:
        report = score_exposure(graph_with((NodeType.PERSON, "Someone")))

        assert not report.is_conclusive
        assert "full picture" in report.describe()

    def test_half_the_dimensions_is_enough_to_read(self) -> None:
        report = score_exposure(
            graph_with(
                (NodeType.PERSON, "Someone"),
                (NodeType.LOCATION, "Somewhere"),
                (NodeType.PROJECT, "a/b"),
            )
        )

        assert report.is_conclusive

    def test_an_empty_report_says_so_rather_than_scoring_zero(self) -> None:
        assert "collected too little" in ExposureReport().describe()

    def test_the_overall_score_ignores_unexamined_dimensions(self) -> None:
        """Averaging in what nothing looked at makes a thin run look safe."""
        report = score_exposure(graph_with((NodeType.PERSON, "Someone")))

        # One dimension, scored 0.6. Averaging that over all six would report
        # 0.10 and read as reassuring when the person's real name is public.
        assert report.score == BINARY_SCORE
        assert len(report.unexamined) == len(Dimension) - 1


class TestLevels:
    def test_zero_is_none(self) -> None:
        assert level_for(0.0) is Level.NONE

    def test_bands_are_ordered(self) -> None:
        assert level_for(0.1) is Level.LIMITED
        assert level_for(0.5) is Level.MODERATE
        assert level_for(0.9) is Level.BROAD

    def test_an_unsupported_dimension_score_reports_itself_as_such(self) -> None:
        item = DimensionScore(
            dimension=Dimension.IDENTITY, score=0.6, finding="x", evidence_ids=()
        )

        assert not item.is_supported


class TestCoverageOfTheTables:
    """A dimension missing from a table would silently never score."""

    def test_every_dimension_has_a_node_mapping(self) -> None:
        assert set(NODES_FOR) == set(Dimension)

    def test_every_dimension_has_a_ceiling(self) -> None:
        assert set(FULL_AT) == set(Dimension)
