"""Visual → graph correlation tests.

The failure this layer exists to avoid is attaching one person's photograph to
another person's identity. §20 calls mixing up two people a critical quality
failure, and an image is the easiest way to do it, because a photograph
carries no self-evident link to anybody.

So the tests below are mostly about restraint: what the correlator refuses to
match, what it refuses to create, and what it refuses to claim about a match it
did make.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.visual.clues import ClueKind, ClueStrength, ImageClue, VisualFindings
from osint_profiler.core.visual.correlate import (
    LOCATION_TOLERANCE_DEGREES,
    MAX_CORRELATION_CONFIDENCE,
    WEAK_CORRELATION_CONFIDENCE,
    CorrelationKind,
    CorrelationReport,
    apply,
    correlate,
)

pytestmark = pytest.mark.unit


def make_graph() -> KnowledgeGraph:
    return KnowledgeGraph("inv-1")


def location_clue(value: str = "41.01, 28.98") -> ImageClue:
    return ImageClue(
        kind=ClueKind.LOCATION,
        value=value,
        strength=ClueStrength.MEDIUM,
        reason="coordinates recorded by the camera",
        suggests=("check this area against locations already in the graph",),
    )


def attribution_clue(value: str = "Erkan Şahin") -> ImageClue:
    return ImageClue(
        kind=ClueKind.ATTRIBUTION,
        value=value,
        strength=ClueStrength.MEDIUM,
        reason="artist recorded in the image's own metadata",
        suggests=("check this name against identities already resolved",),
    )


def text_clue(value: str = "Fırat Üniversitesi") -> ImageClue:
    return ImageClue(
        kind=ClueKind.TEXT,
        value=value,
        strength=ClueStrength.WEAK,
        reason="text recognized in the image",
        suggests=("search for this text alongside the known identity",),
    )


def findings_with(*clues: ImageClue, source: str = "photo.jpg") -> VisualFindings:
    return VisualFindings(
        source=source, content_hash="a" * 64, clues=list(clues)
    )


def add_location(graph: KnowledgeGraph, label: str, lat: float, lon: float):
    return graph.add_node(
        NodeType.LOCATION,
        label,
        is_seed=True,
        attributes={"latitude": str(lat), "longitude": str(lon)},
    )


# ---------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------


class TestLocationCorrelation:
    def test_a_nearby_location_matches(self):
        graph = make_graph()
        node = add_location(graph, "Beyoğlu", 41.01, 28.98)

        report = correlate(findings_with(location_clue("41.01, 28.98")), graph)

        assert report.matched
        assert report.correlations[0].node.id == node.id

    def test_a_position_just_inside_the_tolerance_matches(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.00, 28.98)
        offset = LOCATION_TOLERANCE_DEGREES / 2

        report = correlate(
            findings_with(location_clue(f"{41.00 + offset}, 28.98")), graph
        )

        assert report.matched

    def test_a_distant_location_does_not_match(self):
        """Ankara is not İstanbul, and a box check must say so."""
        graph = make_graph()
        add_location(graph, "Ankara", 39.93, 32.86)

        report = correlate(findings_with(location_clue("41.01, 28.98")), graph)

        assert not report.matched

    def test_a_location_without_coordinates_is_not_matched(self):
        """Turning a place name into a point would be geocoding, not matching."""
        graph = make_graph()
        graph.add_node(NodeType.LOCATION, "İstanbul", is_seed=True)

        report = correlate(findings_with(location_clue("41.01, 28.98")), graph)

        assert not report.matched

    def test_a_location_with_unreadable_coordinates_is_skipped(self):
        graph = make_graph()
        graph.add_node(
            NodeType.LOCATION,
            "Broken",
            is_seed=True,
            attributes={"latitude": "north", "longitude": "east"},
        )

        report = correlate(findings_with(location_clue()), graph)

        assert not report.matched

    def test_a_malformed_coordinate_clue_is_ignored(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)

        report = correlate(findings_with(location_clue("somewhere nice")), graph)

        assert not report.matched

    def test_an_out_of_range_coordinate_is_ignored(self):
        graph = make_graph()
        add_location(graph, "Nowhere", 200.0, 300.0)

        report = correlate(findings_with(location_clue("200.0, 300.0")), graph)

        assert not report.matched

    def test_a_location_match_uses_the_claims_location_relation(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)

        report = correlate(findings_with(location_clue()), graph)

        assert report.correlations[0].relation_type is RelationType.CLAIMS_LOCATION

    def test_the_caveat_refuses_the_residence_inference(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)

        report = correlate(findings_with(location_clue()), graph)

        caveat = report.correlations[0].caveat
        assert "visit and not a residence" in caveat

    def test_the_caveat_states_the_precision_limit(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)

        report = correlate(findings_with(location_clue()), graph)

        assert "district rather than an address" in report.correlations[0].caveat


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------


class TestAttributionCorrelation:
    def test_a_known_name_matches(self):
        graph = make_graph()
        node = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        report = correlate(findings_with(attribution_clue("Erkan Şahin")), graph)

        assert report.correlations[0].node.id == node.id

    def test_a_known_username_matches(self):
        graph = make_graph()
        graph.add_node(NodeType.USERNAME, "erkanx99", is_seed=True)

        report = correlate(findings_with(attribution_clue("erkanx99")), graph)

        assert report.matched

    def test_an_unknown_name_matches_nothing(self):
        graph = make_graph()
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        report = correlate(findings_with(attribution_clue("Someone Else")), graph)

        assert not report.matched

    def test_a_similar_name_is_not_matched(self):
        """Fuzzy matching is how two different people become one."""
        graph = make_graph()
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        report = correlate(findings_with(attribution_clue("Erkan Şahan")), graph)

        assert not report.matched

    def test_turkish_casing_does_not_create_a_false_match(self):
        """ı/İ make naive case folding wrong in exactly this language."""
        graph = make_graph()
        graph.add_node(NodeType.PERSON, "Işık Demir", is_seed=True)

        report = correlate(findings_with(attribution_clue("Isik Demir")), graph)

        assert not report.matched

    def test_the_caveat_separates_the_file_from_the_subject(self):
        graph = make_graph()
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        report = correlate(findings_with(attribution_clue()), graph)

        caveat = report.correlations[0].caveat
        assert "not the photograph's subject" in caveat

    def test_an_attribution_match_is_only_related_to(self):
        """Not `same_as`: a name in a file does not resolve an identity."""
        graph = make_graph()
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        report = correlate(findings_with(attribution_clue()), graph)

        assert report.correlations[0].relation_type is RelationType.RELATED_TO


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------


class TestTextCorrelation:
    def test_recognized_text_matches_a_known_organization(self):
        graph = make_graph()
        graph.add_node(NodeType.ORGANIZATION, "Fırat Üniversitesi", is_seed=True)

        report = correlate(findings_with(text_clue("Fırat Üniversitesi")), graph)

        assert report.of_kind(CorrelationKind.TEXT)

    def test_recognized_text_matches_a_known_event(self):
        graph = make_graph()
        graph.add_node(NodeType.EVENT, "DEFCON 32", is_seed=True)

        report = correlate(findings_with(text_clue("DEFCON 32")), graph)

        assert report.matched

    def test_text_correlation_is_weaker_than_the_others(self):
        """A machine's reading of a string somebody put in front of a camera."""
        graph = make_graph()
        graph.add_node(NodeType.ORGANIZATION, "Fırat Üniversitesi", is_seed=True)

        report = correlate(findings_with(text_clue()), graph)

        assert report.correlations[0].confidence == WEAK_CORRELATION_CONFIDENCE
        assert WEAK_CORRELATION_CONFIDENCE < MAX_CORRELATION_CONFIDENCE

    def test_the_caveat_refuses_the_membership_inference(self):
        graph = make_graph()
        graph.add_node(NodeType.ORGANIZATION, "Fırat Üniversitesi", is_seed=True)

        report = correlate(findings_with(text_clue()), graph)

        assert "not that the subject belongs to it" in report.correlations[0].caveat


# ---------------------------------------------------------------------------
# Restraint
# ---------------------------------------------------------------------------


class TestTheCorrelatorCreatesNothing:
    """An image must not be able to populate a graph on its own."""

    def test_an_unmatched_location_creates_no_node(self):
        graph = make_graph()
        before = len(graph.nodes())

        correlate(findings_with(location_clue("41.01, 28.98")), graph)

        assert len(graph.nodes()) == before

    def test_an_unmatched_organization_creates_no_node(self):
        graph = make_graph()

        correlate(findings_with(text_clue("Never Heard Of University")), graph)

        assert graph.nodes() == []

    def test_unmatched_actionable_clues_are_reported_as_leads(self):
        """A lead for the expansion engine, not a node."""
        graph = make_graph()

        report = correlate(findings_with(text_clue("Unknown Place")), graph)

        assert report.unmatched
        assert report.unmatched[0].value == "Unknown Place"

    def test_a_non_actionable_clue_is_not_reported_as_a_lead(self):
        """A file hash that matched nothing is not a lead, it is a hash."""
        graph = make_graph()
        hash_clue = ImageClue(
            kind=ClueKind.FILE_IDENTITY,
            value="a" * 64,
            strength=ClueStrength.MEDIUM,
            reason="SHA-256 of the file",
        )

        report = correlate(findings_with(hash_clue), graph)

        assert report.unmatched == []

    def test_device_and_software_clues_never_correlate(self):
        """Owning an iPhone agrees with millions of people."""
        graph = make_graph()
        graph.add_node(NodeType.PERSON, "iPhone 15 Pro", is_seed=True)

        device = ImageClue(
            kind=ClueKind.DEVICE,
            value="iPhone 15 Pro",
            strength=ClueStrength.WEAK,
            reason="device recorded in metadata",
            suggests=("look for the same device across other images",),
        )

        report = correlate(findings_with(device), graph)

        assert not report.matched


class TestConfidenceCeiling:
    def test_no_correlation_exceeds_the_ceiling(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        graph.add_node(NodeType.ORGANIZATION, "Fırat Üniversitesi", is_seed=True)

        report = correlate(
            findings_with(location_clue(), attribution_clue(), text_clue()), graph
        )

        assert len(report.correlations) == 3
        for correlation in report.correlations:
            assert correlation.confidence <= MAX_CORRELATION_CONFIDENCE

    def test_every_correlation_carries_a_caveat(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        report = correlate(findings_with(location_clue(), attribution_clue()), graph)

        for correlation in report.correlations:
            assert correlation.caveat.strip()


# ---------------------------------------------------------------------------
# Writing to the graph
# ---------------------------------------------------------------------------


class TestApply:
    def test_a_cited_correlation_becomes_an_edge(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)
        image = graph.add_node(NodeType.IMAGE, "photo.jpg", is_seed=True)

        report = correlate(findings_with(location_clue()), graph)
        applied = apply(report, graph, image, evidence_ids={"41.01, 28.98": "ev-1"})

        assert applied.edges_added == 1
        assert applied.refused == []

    def test_an_uncited_correlation_is_refused_with_a_reason(self):
        """The graph would refuse it too; catching it here explains why."""
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)
        image = graph.add_node(NodeType.IMAGE, "photo.jpg", is_seed=True)

        report = correlate(findings_with(location_clue()), graph)
        applied = apply(report, graph, image, evidence_ids={})

        assert applied.edges_added == 0
        assert "uncited" in applied.refused[0]

    def test_the_edge_carries_the_caveat_into_the_graph(self):
        """An explanation living only in a report leaves the graph bare."""
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)
        image = graph.add_node(NodeType.IMAGE, "photo.jpg", is_seed=True)

        report = correlate(findings_with(location_clue()), graph)
        apply(report, graph, image, evidence_ids={"41.01, 28.98": "ev-1"})

        edge = graph.edges()[0]
        assert "visit and not a residence" in edge.confidence.explanation

    def test_the_edge_cites_its_evidence(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)
        image = graph.add_node(NodeType.IMAGE, "photo.jpg", is_seed=True)

        report = correlate(findings_with(location_clue()), graph)
        apply(report, graph, image, evidence_ids={"41.01, 28.98": "ev-1"})

        assert graph.edges()[0].evidence_ids == ["ev-1"]

    def test_the_capture_time_reaches_the_edge(self):
        graph = make_graph()
        add_location(graph, "Beyoğlu", 41.01, 28.98)
        image = graph.add_node(NodeType.IMAGE, "photo.jpg", is_seed=True)
        taken = datetime(2024, 6, 21, tzinfo=UTC)

        clue = ImageClue(
            kind=ClueKind.LOCATION,
            value="41.01, 28.98",
            strength=ClueStrength.MEDIUM,
            reason="coordinates",
            observed_at=taken,
        )
        report = correlate(findings_with(clue), graph)
        apply(report, graph, image, evidence_ids={"41.01, 28.98": "ev-1"})

        assert graph.edges()[0].observed_at == taken

    def test_applying_nothing_writes_nothing(self):
        graph = make_graph()
        image = graph.add_node(NodeType.IMAGE, "photo.jpg", is_seed=True)

        applied = apply(
            CorrelationReport(source="photo.jpg"), graph, image, evidence_ids={}
        )

        assert applied.edges_added == 0
        assert graph.edges() == []


class TestImageNodeType:
    """An image is not a document, and the graph should not say it is."""

    def test_images_have_their_own_node_type(self):
        graph = make_graph()
        node = graph.add_node(NodeType.IMAGE, "photo.jpg", is_seed=True)

        assert node.node_type is NodeType.IMAGE

    def test_an_image_and_a_document_with_one_name_stay_apart(self):
        graph = make_graph()
        graph.add_node(NodeType.IMAGE, "report", is_seed=True)
        graph.add_node(NodeType.DOCUMENT, "report", is_seed=True)

        assert len(graph.nodes()) == 2
