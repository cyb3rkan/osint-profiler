"""Graph rebuilding tests.

Rebuilding from storage is where the construction-time guarantees would
quietly stop applying. These tests hold the line: a relation stored without
evidence must not come back looking supported, and anything refused must be
reported rather than silently dropped.
"""

from __future__ import annotations

from datetime import UTC, datetime

from osint_profiler.core.graph.builder import build, build_graph
from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.models import (
    Confidence,
    Entity,
    Investigation,
    Relation,
    Seed,
    SeedType,
    VerificationState,
)


def investigation(*, seeds: list[Seed] | None = None) -> Investigation:
    return Investigation(
        id="inv-1",
        engagement_id="eng-1",
        title="Case",
        seeds=seeds or [],
    )


def entity(
    entity_id: str,
    name: str,
    entity_type: str = "person",
    *,
    evidence_ids: list[str] | None = None,
) -> Entity:
    return Entity(
        id=entity_id,
        entity_type=entity_type,
        name=name,
        confidence=Confidence(score=0.7),
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
    )


def relation(
    relation_id: str,
    source: str,
    target: str,
    relation_type: str = "owns_domain",
    *,
    evidence_ids: list[str] | None = None,
) -> Relation:
    return Relation(
        id=relation_id,
        source=source,
        target=target,
        relation_type=relation_type,
        confidence=Confidence(score=0.7),
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
    )


class TestSeedsEnterAsSeeds:
    def test_a_name_seed_becomes_a_person_node(self) -> None:
        graph = build_graph(
            investigation(
                seeds=[Seed(id="s1", seed_type=SeedType.FULL_NAME, value="Erkan Şahin")]
            )
        )

        node = graph.find(NodeType.PERSON, "Erkan Şahin")
        assert node is not None
        assert node.is_seed is True

    def test_a_seed_needs_no_evidence(self) -> None:
        """The seed is the operator's assertion; it is what everything hangs from."""
        graph = build_graph(
            investigation(
                seeds=[Seed(id="s1", seed_type=SeedType.DOMAIN, value="erkan.example")]
            )
        )

        assert graph.unsupported_nodes() == []

    def test_every_seed_type_maps_to_a_node_type(self) -> None:
        seeds = [
            Seed(id=f"s{index}", seed_type=seed_type, value=f"value{index}.example")
            for index, seed_type in enumerate(SeedType)
            if seed_type is not SeedType.EMAIL
        ]

        graph = build_graph(investigation(seeds=seeds))

        assert len(graph.nodes()) == len(seeds)

    def test_the_seed_explains_where_it_came_from(self) -> None:
        graph = build_graph(
            investigation(
                seeds=[Seed(id="s1", seed_type=SeedType.CITY, value="Elazığ")]
            )
        )

        node = graph.find(NodeType.LOCATION, "Elazığ")
        assert node is not None
        assert "city seed" in node.confidence.explanation


class TestStoredRecordsAreRestored:
    def test_entities_become_nodes(self) -> None:
        graph = build_graph(
            investigation(),
            entities=[entity("e1", "erkan.example", "domain")],
        )

        assert graph.find(NodeType.DOMAIN, "erkan.example") is not None

    def test_relations_become_edges(self) -> None:
        graph = build_graph(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "erkan.example", "domain"),
            ],
            relations=[relation("r1", "e1", "e2")],
        )

        assert len(graph.edges(relation_type=RelationType.OWNS_DOMAIN)) == 1

    def test_temporal_bounds_survive_the_round_trip(self) -> None:
        stored = relation("r1", "e1", "e2", "claims_employer")
        stored.valid_from = datetime(2019, 1, 1, tzinfo=UTC)
        stored.valid_to = datetime(2022, 6, 1, tzinfo=UTC)

        graph = build_graph(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "Example Corp", "organization"),
            ],
            relations=[stored],
        )

        edge = graph.edges()[0]
        assert edge.valid_from is not None
        assert edge.is_temporal is True

    def test_verification_state_survives(self) -> None:
        stored = relation("r1", "e1", "e2")
        stored.verification_state = VerificationState.VERIFIED

        graph = build_graph(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "erkan.example", "domain"),
            ],
            relations=[stored],
        )

        assert graph.summary().unverified_edges == 0

    def test_an_unknown_entity_type_is_kept_not_dropped(self) -> None:
        """Something a collector observed stays in the graph even unclassified."""
        graph = build_graph(
            investigation(), entities=[entity("e1", "Something", "unrecognized")]
        )

        assert len(graph.nodes()) == 1

    def test_an_unknown_relation_type_falls_back_to_related_to(self) -> None:
        graph = build_graph(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "Thing", "project"),
            ],
            relations=[relation("r1", "e1", "e2", "some_unknown_verb")],
        )

        assert graph.edges()[0].relation_type is RelationType.RELATED_TO


class TestGuaranteesStillApplyOnRebuild:
    """The guard must not be bypassed by going through storage."""

    def test_a_relation_stored_without_evidence_is_refused(self) -> None:
        graph = build_graph(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "erkan.example", "domain"),
            ],
            relations=[relation("r1", "e1", "e2", evidence_ids=[])],
        )

        assert graph.edges() == []
        assert graph.unsupported_edges() == []

    def test_that_refusal_is_reported_not_swallowed(self) -> None:
        report = build(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "erkan.example", "domain"),
            ],
            relations=[relation("r1", "e1", "e2", evidence_ids=[])],
        )

        assert report.is_clean is False
        assert "r1" in report.rejected_relations[0]

    def test_an_entity_stored_without_evidence_is_refused(self) -> None:
        report = build(investigation(), entities=[entity("e1", "Ghost", evidence_ids=[])])

        assert report.graph.nodes() == []
        assert "e1" in report.rejected_entities[0]

    def test_a_relation_to_a_missing_entity_is_refused(self) -> None:
        report = build(
            investigation(),
            entities=[entity("e1", "Erkan Şahin", "person")],
            relations=[relation("r1", "e1", "e-missing")],
        )

        assert report.graph.edges() == []
        assert "not in the graph" in report.rejected_relations[0]

    def test_one_bad_record_does_not_lose_the_good_ones(self) -> None:
        report = build(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "erkan.example", "domain"),
                entity("e3", "Ghost", evidence_ids=[]),
            ],
            relations=[
                relation("r1", "e1", "e2"),
                relation("r2", "e1", "e-missing"),
            ],
        )

        assert len(report.graph.nodes()) == 2
        assert len(report.graph.edges()) == 1
        assert report.is_clean is False

    def test_a_clean_rebuild_reports_clean(self) -> None:
        report = build(
            investigation(),
            entities=[
                entity("e1", "Erkan Şahin", "person"),
                entity("e2", "erkan.example", "domain"),
            ],
            relations=[relation("r1", "e1", "e2")],
        )

        assert report.is_clean is True


class TestSeedsAndEntitiesConverge:
    def test_an_entity_matching_a_seed_merges_with_it(self) -> None:
        """Collection rediscovering a seed should not produce a second node."""
        graph = build_graph(
            investigation(
                seeds=[Seed(id="s1", seed_type=SeedType.DOMAIN, value="erkan.example")]
            ),
            entities=[entity("e1", "erkan.example", "domain")],
        )

        assert len(graph.nodes()) == 1
        node = graph.find(NodeType.DOMAIN, "erkan.example")
        assert node is not None
        assert node.is_seed is True
        assert node.evidence_ids == ["ev-1"]

    def test_an_empty_investigation_builds_an_empty_graph(self) -> None:
        graph = build_graph(investigation())

        assert len(graph) == 0
        assert graph.summary().node_count == 0
