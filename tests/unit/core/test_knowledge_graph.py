"""Knowledge graph tests.

The graph is where every earlier phase's output lands, so its invariants are
what stop a careful pipeline from producing a careless result: nothing enters
without support, the same thing seen twice is one node, and every edge can say
why it exists.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from osint_profiler.core.graph.model import (
    GraphEdge,
    GraphError,
    NodeType,
    RelationType,
    UnsupportedEdgeError,
    node_key,
)
from osint_profiler.core.graph.service import (
    MAX_CORROBORATED_CONFIDENCE,
    KnowledgeGraph,
)
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
    VerificationState,
)


def evidence(
    evidence_id: str,
    value: str = "observed",
    *,
    collector: str = "github",
    source_url: str | None = "https://github.com/erkan",
) -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="github",
        source_url=source_url,
        collector=collector,
        data_type=EvidenceType.PROFILE,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.8),
        source_reliability=SourceReliability.MEDIUM,
    )


def graph_with_person() -> tuple[KnowledgeGraph, object]:
    graph = KnowledgeGraph("inv-1")
    person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
    return graph, person


class TestNothingEntersWithoutSupport:
    """An unsupported claim must never become indistinguishable from a real one."""

    def test_an_edge_without_evidence_is_refused(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])

        with pytest.raises(UnsupportedEdgeError):
            graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=[])

    def test_the_refusal_explains_itself(self) -> None:
        with pytest.raises(UnsupportedEdgeError, match="why it exists"):
            GraphEdge(
                id="e1",
                source="a",
                target="b",
                relation_type=RelationType.OWNS_DOMAIN,
                confidence=Confidence(score=0.5),
                evidence_ids=[],
            )

    def test_a_node_with_neither_evidence_nor_seed_status_is_refused(self) -> None:
        graph = KnowledgeGraph()

        with pytest.raises(GraphError, match="nothing would explain"):
            graph.add_node(NodeType.DOMAIN, "unsupported.example")

    def test_a_seed_node_needs_no_evidence(self) -> None:
        """The seed is the operator's own assertion; it is what everything hangs from."""
        graph = KnowledgeGraph()

        node = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        assert node.is_supported is True

    def test_a_derived_node_needs_evidence(self) -> None:
        graph = KnowledgeGraph()

        node = graph.add_node(
            NodeType.PROFILE, "https://github.com/erkan", evidence_ids=["ev-1"]
        )

        assert node.evidence_ids == ["ev-1"]

    def test_a_healthy_graph_reports_nothing_unsupported(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"])

        assert graph.unsupported_nodes() == []
        assert graph.unsupported_edges() == []


class TestSameThingIsOneNode:
    """Three collectors mentioning one profile must not make three nodes."""

    def test_the_same_label_merges(self) -> None:
        graph = KnowledgeGraph()
        first = graph.add_node(
            NodeType.PROFILE, "https://github.com/erkan", evidence_ids=["ev-1"]
        )
        second = graph.add_node(
            NodeType.PROFILE, "https://github.com/erkan", evidence_ids=["ev-2"]
        )

        assert first.id == second.id
        assert len(graph) == 1

    def test_merging_accumulates_the_evidence(self) -> None:
        graph = KnowledgeGraph()
        graph.add_node(NodeType.PROFILE, "https://github.com/erkan", evidence_ids=["ev-1"])
        node = graph.add_node(
            NodeType.PROFILE, "https://github.com/erkan", evidence_ids=["ev-2"]
        )

        assert node.evidence_ids == ["ev-1", "ev-2"]

    def test_the_same_evidence_twice_does_not_inflate_support(self) -> None:
        """One source repeated is not two sources agreeing."""
        graph = KnowledgeGraph()
        graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        node = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])

        assert node.evidence_ids == ["ev-1"]

    def test_casing_does_not_create_a_duplicate(self) -> None:
        graph = KnowledgeGraph()
        first = graph.add_node(NodeType.DOMAIN, "Erkan.Example", evidence_ids=["ev-1"])
        second = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-2"])

        assert first.id == second.id

    def test_turkish_casing_folds_names(self) -> None:
        """Dotted and dotless i are the same letter in a name."""
        assert node_key(NodeType.PERSON, "IŞIK Demir") == node_key(
            NodeType.PERSON, "ışık demir"
        )

    def test_different_node_types_with_one_label_stay_separate(self) -> None:
        """A username and an organization may share a string and be unrelated."""
        graph = KnowledgeGraph()
        first = graph.add_node(NodeType.USERNAME, "example", evidence_ids=["ev-1"])
        second = graph.add_node(NodeType.ORGANIZATION, "example", evidence_ids=["ev-2"])

        assert first.id != second.id

    def test_a_rediscovered_seed_stays_a_seed(self) -> None:
        """Collection confirming a seed strengthens its provenance, not weakens it."""
        graph = KnowledgeGraph()
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        node = graph.add_node(
            NodeType.PERSON, "Erkan Şahin", evidence_ids=["ev-1"]
        )

        assert node.is_seed is True


class TestStableIdentifiers:
    """The graph is rebuilt on every command, so ids must not be random.

    A node id an operator saw in one command has to still exist in the next,
    or the commands do not compose.
    """

    def test_the_same_node_gets_the_same_id_in_a_new_graph(self) -> None:
        first = KnowledgeGraph()
        second = KnowledgeGraph()

        a = first.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        b = second.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-9"])

        assert a.id == b.id

    def test_the_same_edge_gets_the_same_id_in_a_new_graph(self) -> None:
        def build() -> str:
            graph, person = graph_with_person()
            domain = graph.add_node(
                NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"]
            )
            edge = graph.add_edge(
                person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"]
            )
            return edge.id

        assert build() == build()

    def test_different_nodes_get_different_ids(self) -> None:
        graph = KnowledgeGraph()
        a = graph.add_node(NodeType.DOMAIN, "a.example", evidence_ids=["ev-1"])
        b = graph.add_node(NodeType.DOMAIN, "b.example", evidence_ids=["ev-2"])

        assert a.id != b.id

    def test_two_relations_between_one_pair_get_different_ids(self) -> None:
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])

        first = graph.add_edge(
            person, org, RelationType.CLAIMS_EMPLOYER, evidence_ids=["ev-1"]
        )
        second = graph.add_edge(
            person, org, RelationType.MEMBER_OF, evidence_ids=["ev-2"]
        )

        assert first.id != second.id


class TestCorroboration:
    """Independent support raises confidence; certainty is never reached."""

    def test_a_second_source_raises_node_confidence(self) -> None:
        graph = KnowledgeGraph()
        first = graph.add_node(
            NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"], confidence=0.5
        )
        before = first.confidence.score
        after = graph.add_node(
            NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-2"]
        )

        assert after.confidence.score > before

    def test_a_second_source_raises_edge_confidence(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        first = graph.add_edge(
            person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"], confidence=0.5
        )
        before = first.confidence.score

        after = graph.add_edge(
            person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-2"]
        )

        assert after.confidence.score > before
        assert after.id == first.id

    def test_confidence_never_reaches_certainty(self) -> None:
        """This is an evidence-supported graph, not a record of established fact."""
        graph = KnowledgeGraph()
        graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-0"])
        node = None
        for index in range(1, 40):
            node = graph.add_node(
                NodeType.DOMAIN, "erkan.example", evidence_ids=[f"ev-{index}"]
            )

        assert node is not None
        assert node.confidence.score <= MAX_CORROBORATED_CONFIDENCE
        assert node.confidence.score < 1.0

    def test_corroboration_says_how_many_sources(self) -> None:
        graph = KnowledgeGraph()
        graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        node = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-2"])

        assert "2 independent observations" in node.confidence.explanation


class TestProvenance:
    """Every edge must answer why it exists."""

    def test_why_names_the_collector_and_the_source(self) -> None:
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])
        edge = graph.add_edge(
            person, org, RelationType.CLAIMS_EMPLOYER, evidence_ids=["ev-1"]
        )

        reasons = graph.why(edge.id, {"ev-1": evidence("ev-1", "Example Corp")})

        assert "claims_employer" in reasons[0]
        assert "github observed" in reasons[1]
        assert "https://github.com/erkan" in reasons[1]

    def test_why_reports_evidence_that_has_gone_missing(self) -> None:
        """A citation the store cannot produce is a real problem, not a silent gap."""
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])
        edge = graph.add_edge(
            person, org, RelationType.CLAIMS_EMPLOYER, evidence_ids=["ev-missing"]
        )

        reasons = graph.why(edge.id, {})

        assert any("no longer available" in line for line in reasons)

    def test_why_lists_every_supporting_observation(self) -> None:
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])
        graph.add_edge(person, org, RelationType.CLAIMS_EMPLOYER, evidence_ids=["ev-1"])
        edge = graph.add_edge(
            person, org, RelationType.CLAIMS_EMPLOYER, evidence_ids=["ev-2"]
        )

        reasons = graph.why(
            edge.id, {"ev-1": evidence("ev-1"), "ev-2": evidence("ev-2")}
        )

        assert len(reasons) == 3

    def test_why_on_an_unknown_edge_is_empty(self) -> None:
        assert KnowledgeGraph().why("nope", {}) == []

    def test_the_confidence_is_shown_in_the_explanation(self) -> None:
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])
        edge = graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1"],
            confidence=0.72,
        )

        assert "0.72" in graph.why(edge.id, {})[0]


class TestRelationNaming:
    """Edges are phrased as claims, because that is what evidence supports."""

    def test_employment_is_a_claim_not_a_fact(self) -> None:
        assert RelationType.CLAIMS_EMPLOYER.value == "claims_employer"

    def test_location_is_a_claim_not_a_fact(self) -> None:
        assert RelationType.CLAIMS_LOCATION.value == "claims_location"

    def test_ownership_relations_exist_for_things_that_are_owned(self) -> None:
        """A domain in a registration record is owned; an employer is claimed."""
        assert RelationType.OWNS_DOMAIN.value == "owns_domain"


class TestTemporalContext:
    """A past employer must not read as contradicting the current one."""

    def test_an_edge_can_carry_validity_bounds(self) -> None:
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Old Corp", evidence_ids=["ev-1"])

        edge = graph.add_edge(
            person,
            org,
            RelationType.CLAIMS_EMPLOYER,
            evidence_ids=["ev-1"],
            valid_from=datetime(2019, 1, 1, tzinfo=UTC),
            valid_to=datetime(2022, 6, 1, tzinfo=UTC),
        )

        assert edge.is_temporal is True

    def test_an_inverted_validity_window_is_refused(self) -> None:
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Corp", evidence_ids=["ev-1"])

        with pytest.raises(GraphError):
            graph.add_edge(
                person,
                org,
                RelationType.CLAIMS_EMPLOYER,
                evidence_ids=["ev-1"],
                valid_from=datetime(2024, 1, 1, tzinfo=UTC),
                valid_to=datetime(2020, 1, 1, tzinfo=UTC),
            )

    def test_an_edge_without_dates_is_not_temporal(self) -> None:
        """Unknown validity is not the same as open-ended validity."""
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Corp", evidence_ids=["ev-1"])

        edge = graph.add_edge(
            person, org, RelationType.CLAIMS_EMPLOYER, evidence_ids=["ev-1"]
        )

        assert edge.is_temporal is False


class TestStructure:
    def test_several_relations_between_two_nodes_are_kept_apart(self) -> None:
        """A multigraph, because two nodes relate in more than one way."""
        graph, person = graph_with_person()
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-1"])

        graph.add_edge(person, org, RelationType.CLAIMS_EMPLOYER, evidence_ids=["ev-1"])
        graph.add_edge(person, org, RelationType.MEMBER_OF, evidence_ids=["ev-2"])

        assert len(graph.edges()) == 2

    def test_a_node_cannot_relate_to_itself(self) -> None:
        graph, person = graph_with_person()

        with pytest.raises(GraphError):
            graph.add_edge(person, person, RelationType.SAME_AS, evidence_ids=["ev-1"])

    def test_an_edge_to_an_unknown_node_is_refused(self) -> None:
        graph, person = graph_with_person()

        with pytest.raises(GraphError, match="No node"):
            graph.add_edge(
                person, "not-a-node", RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"]
            )

    def test_a_blank_label_is_refused(self) -> None:
        with pytest.raises(GraphError, match="needs a label"):
            KnowledgeGraph().add_node(NodeType.PERSON, "   ", is_seed=True)

    def test_neighbourhood_returns_both_directions(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        website = graph.add_node(NodeType.WEBSITE, "https://blog.example", evidence_ids=["ev-2"])

        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"])
        graph.add_edge(website, person, RelationType.AUTHORED, evidence_ids=["ev-2"])

        neighbourhood = graph.neighbourhood(person.id)

        assert neighbourhood is not None
        assert len(neighbourhood.outgoing) == 1
        assert len(neighbourhood.incoming) == 1
        assert neighbourhood.degree == 2

    def test_neighbourhood_of_an_unknown_node_is_none(self) -> None:
        assert KnowledgeGraph().neighbourhood("nope") is None

    def test_paths_between_two_nodes_are_found(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        org = graph.add_node(NodeType.ORGANIZATION, "Example Corp", evidence_ids=["ev-2"])

        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"])
        graph.add_edge(domain, org, RelationType.RESOLVES_TO, evidence_ids=["ev-2"])

        paths = graph.paths(person.id, org.id)

        assert paths == [[person.id, domain.id, org.id]]

    def test_path_length_is_bounded(self) -> None:
        """Five inferential hops is not intelligence anyone should act on."""
        graph, person = graph_with_person()
        previous = person
        for index in range(6):
            node = graph.add_node(
                NodeType.WEBSITE, f"https://step{index}.example", evidence_ids=[f"ev-{index}"]
            )
            graph.add_edge(previous, node, RelationType.LINKS_TO, evidence_ids=[f"ev-{index}"])
            previous = node

        assert graph.paths(person.id, previous.id, max_length=3) == []

    def test_paths_between_unknown_nodes_are_empty(self) -> None:
        graph, person = graph_with_person()

        assert graph.paths(person.id, "nope") == []


class TestQuerying:
    def test_find_locates_a_node_by_label(self) -> None:
        graph = KnowledgeGraph()
        graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])

        assert graph.find(NodeType.DOMAIN, "ERKAN.EXAMPLE") is not None

    def test_find_returns_none_for_something_absent(self) -> None:
        assert KnowledgeGraph().find(NodeType.DOMAIN, "nope.example") is None

    def test_nodes_can_be_filtered_by_type(self) -> None:
        graph, _ = graph_with_person()
        graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])

        assert len(graph.nodes(node_type=NodeType.DOMAIN)) == 1
        assert len(graph.nodes()) == 2

    def test_edges_can_be_filtered_by_type(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"])

        assert len(graph.edges(relation_type=RelationType.OWNS_DOMAIN)) == 1
        assert graph.edges(relation_type=RelationType.SAME_AS) == []

    def test_membership_is_checkable(self) -> None:
        graph, person = graph_with_person()

        assert person.id in graph
        assert "nope" not in graph


class TestSummary:
    def test_counts_nodes_and_edges_by_type(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"])

        summary = graph.summary()

        assert summary.node_count == 2
        assert summary.edge_count == 1
        assert summary.nodes_by_type["domain"] == 1
        assert summary.edges_by_type["owns_domain"] == 1

    def test_counts_distinct_evidence(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1", "ev-2"])

        assert graph.summary().evidence_count == 2

    def test_reports_isolated_nodes(self) -> None:
        """A node nothing connects to usually means a collector produced an
        observation that never got tied to the subject."""
        graph, _ = graph_with_person()
        graph.add_node(NodeType.TECHNOLOGY, "Python", evidence_ids=["ev-1"])

        assert graph.summary().isolated_nodes == 2

    def test_reports_unverified_edges(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1"])

        assert graph.summary().unverified_edges == 1

    def test_verified_edges_are_not_counted_as_unverified(self) -> None:
        graph, person = graph_with_person()
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        graph.add_edge(
            person,
            domain,
            RelationType.OWNS_DOMAIN,
            evidence_ids=["ev-1"],
            verification_state=VerificationState.VERIFIED,
        )

        assert graph.summary().unverified_edges == 0

    def test_reports_seed_nodes(self) -> None:
        graph, _ = graph_with_person()

        assert graph.summary().seed_nodes == 1

    def test_an_empty_graph_summarizes_cleanly(self) -> None:
        summary = KnowledgeGraph().summary()

        assert summary.node_count == 0
        assert summary.nodes_by_type == {}


class TestRealisticGraph:
    """The shape an investigation actually produces."""

    def test_a_person_graph_holds_together(self) -> None:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        handle = graph.add_node(NodeType.USERNAME, "erkan-sahin", evidence_ids=["ev-1"])
        profile = graph.add_node(
            NodeType.PROFILE, "https://github.com/erkan-sahin", evidence_ids=["ev-1"]
        )
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-2"])
        org = graph.add_node(NodeType.ORGANIZATION, "Example University", evidence_ids=["ev-3"])
        project = graph.add_node(NodeType.PROJECT, "osint-tool", evidence_ids=["ev-4"])

        graph.add_edge(person, handle, RelationType.USES_ALIAS, evidence_ids=["ev-1"])
        graph.add_edge(person, profile, RelationType.OWNS_PROFILE, evidence_ids=["ev-1"])
        graph.add_edge(person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-2"])
        graph.add_edge(person, org, RelationType.CLAIMS_EDUCATION, evidence_ids=["ev-3"])
        graph.add_edge(person, project, RelationType.CREATED, evidence_ids=["ev-4"])

        summary = graph.summary()

        assert summary.node_count == 6
        assert summary.edge_count == 5
        assert summary.isolated_nodes == 0
        assert graph.unsupported_edges() == []

    def test_every_edge_in_a_built_graph_can_explain_itself(self) -> None:
        graph = KnowledgeGraph("inv-1")
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        org = graph.add_node(NodeType.ORGANIZATION, "Example University", evidence_ids=["ev-1"])
        graph.add_edge(person, org, RelationType.CLAIMS_EDUCATION, evidence_ids=["ev-1"])

        store = {"ev-1": evidence("ev-1", "Example University")}

        assert all(len(graph.why(edge.id, store)) >= 2 for edge in graph.edges())
