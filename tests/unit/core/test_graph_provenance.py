"""Graph provenance tests.

The question this layer exists to answer is "why is this in the graph?", and
the answers that matter are the uncomfortable ones: this rests on one source,
this cites evidence that is gone, this whole graph leans on a single site.
"""

from __future__ import annotations

from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.provenance import (
    CORROBORATION_MINIMUM,
    ProvenanceTracker,
    source_key,
)
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
)


def evidence(
    evidence_id: str,
    value: str = "erkan.example",
    *,
    collector: str = "github",
    source_type: str = "github",
    source_url: str | None = "https://github.com/erkan",
    reliability: SourceReliability = SourceReliability.MEDIUM,
) -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type=source_type,
        source_url=source_url,
        collector=collector,
        data_type=EvidenceType.PROFILE,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.8),
        source_reliability=reliability,
    )


def graph_with_edge(
    *evidence_ids: str,
) -> tuple[KnowledgeGraph, str]:
    """A person who owns a domain, backed by the given evidence."""
    graph = KnowledgeGraph("inv-1")
    person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
    domain = graph.add_node(
        NodeType.DOMAIN, "erkan.example", evidence_ids=list(evidence_ids)
    )
    edge = graph.add_edge(
        person, domain, RelationType.OWNS_DOMAIN, evidence_ids=list(evidence_ids)
    )
    return graph, edge.id


class TestIndependenceIsAboutSources:
    """One source repeating itself is not corroboration."""

    def test_two_records_from_one_page_count_as_one_source(self) -> None:
        graph, edge_id = graph_with_edge("ev-1", "ev-2")
        tracker = ProvenanceTracker.from_evidence(
            graph,
            [
                evidence("ev-1", source_url="https://github.com/erkan"),
                evidence("ev-2", source_url="https://github.com/erkan"),
            ],
        )

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.source_count == 1
        assert provenance.is_corroborated is False

    def test_two_pages_on_one_host_still_count_as_one_source(self) -> None:
        """A site agreeing with itself is not a consensus."""
        graph, edge_id = graph_with_edge("ev-1", "ev-2")
        tracker = ProvenanceTracker.from_evidence(
            graph,
            [
                evidence("ev-1", source_url="https://github.com/erkan"),
                evidence("ev-2", source_url="https://github.com/erkan/repo"),
            ],
        )

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.source_count == 1

    def test_two_different_hosts_are_two_sources(self) -> None:
        graph, edge_id = graph_with_edge("ev-1", "ev-2")
        tracker = ProvenanceTracker.from_evidence(
            graph,
            [
                evidence("ev-1", source_url="https://github.com/erkan"),
                evidence("ev-2", source_url="https://erkan.example/about"),
            ],
        )

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.source_count == CORROBORATION_MINIMUM
        assert provenance.is_corroborated is True

    def test_www_does_not_make_a_second_source(self) -> None:
        graph, edge_id = graph_with_edge("ev-1", "ev-2")
        tracker = ProvenanceTracker.from_evidence(
            graph,
            [
                evidence("ev-1", source_url="https://erkan.example/a"),
                evidence("ev-2", source_url="https://www.erkan.example/b"),
            ],
        )

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.source_count == 1

    def test_evidence_without_a_url_falls_back_to_collector_and_type(self) -> None:
        first = evidence("ev-1", collector="github", source_type="github", source_url=None)
        second = evidence("ev-2", collector="domain", source_type="domain", source_url=None)

        assert source_key(first) != source_key(second)

    def test_single_sourced_is_reported_as_such(self) -> None:
        """Not a defect — but the property a verification pass most needs."""
        graph, edge_id = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.is_single_sourced is True
        assert any("single source" in line for line in provenance.explain())


class TestBrokenProvenanceIsAFinding:
    """A graph citing evidence it cannot produce is claiming what it cannot support."""

    def test_missing_evidence_is_recorded_not_skipped(self) -> None:
        graph, edge_id = graph_with_edge("ev-gone")
        tracker = ProvenanceTracker(graph, {})

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.is_broken is True
        assert provenance.missing[0].evidence_id == "ev-gone"

    def test_a_missing_citation_names_what_cited_it(self) -> None:
        graph, edge_id = graph_with_edge("ev-gone")
        tracker = ProvenanceTracker(graph, {})

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.missing[0].cited_by == edge_id

    def test_partial_loss_keeps_the_surviving_citations(self) -> None:
        graph, edge_id = graph_with_edge("ev-1", "ev-gone")
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert len(provenance.citations) == 1
        assert len(provenance.missing) == 1

    def test_an_audit_reports_broken_provenance(self) -> None:
        graph, _ = graph_with_edge("ev-gone")
        tracker = ProvenanceTracker(graph, {})

        report = tracker.audit()

        assert report.is_sound is False
        assert len(report.broken) == 1

    def test_a_healthy_graph_audits_as_sound(self) -> None:
        graph, _ = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        assert tracker.audit().is_sound is True


class TestSeedsAreNotUnsupported:
    """The operator's own assertion is not a defect in the record."""

    def test_a_seed_node_is_marked_as_seeded(self) -> None:
        graph = KnowledgeGraph()
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        tracker = ProvenanceTracker(graph, {})

        provenance = tracker.for_node(person.id)

        assert provenance is not None
        assert provenance.is_seed is True
        assert provenance.is_supported is True

    def test_a_seed_says_so_in_its_explanation(self) -> None:
        graph = KnowledgeGraph()
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        tracker = ProvenanceTracker(graph, {})

        provenance = tracker.for_node(person.id)

        assert provenance is not None
        assert any("supplied by the operator" in line for line in provenance.explain())

    def test_a_seed_later_corroborated_keeps_its_citations(self) -> None:
        graph = KnowledgeGraph()
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        person = graph.add_node(
            NodeType.PERSON, "Erkan Şahin", evidence_ids=["ev-1"]
        )
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        provenance = tracker.for_node(person.id)

        assert provenance is not None
        assert provenance.is_seed is True
        assert len(provenance.citations) == 1


class TestProvenanceChain:
    """Following how a node came to be in the graph."""

    def test_the_chain_starts_with_the_node_itself(self) -> None:
        graph, _ = graph_with_edge("ev-1")
        person = graph.find(NodeType.PERSON, "Erkan Şahin")
        assert person is not None
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        chain = tracker.chain(person.id)

        assert chain[0].subject_id == person.id

    def test_the_chain_includes_the_relations_around_it(self) -> None:
        graph, edge_id = graph_with_edge("ev-1")
        person = graph.find(NodeType.PERSON, "Erkan Şahin")
        assert person is not None
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        chain = tracker.chain(person.id)

        assert any(p.subject_id == edge_id for p in chain)

    def test_the_chain_is_depth_bounded(self) -> None:
        """An audit long enough to need scrolling is one nobody completes."""
        graph = KnowledgeGraph()
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        previous = person
        for index in range(6):
            node = graph.add_node(
                NodeType.WEBSITE,
                f"https://step{index}.example",
                evidence_ids=[f"ev-{index}"],
            )
            graph.add_edge(
                previous, node, RelationType.LINKS_TO, evidence_ids=[f"ev-{index}"]
            )
            previous = node

        shallow = ProvenanceTracker(graph, {}).chain(person.id, max_depth=1)
        deeper = ProvenanceTracker(graph, {}).chain(person.id, max_depth=3)

        assert len(shallow) < len(deeper)

    def test_each_edge_appears_once_in_a_chain(self) -> None:
        graph, _ = graph_with_edge("ev-1")
        person = graph.find(NodeType.PERSON, "Erkan Şahin")
        assert person is not None
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        chain = tracker.chain(person.id, max_depth=3)
        subject_ids = [p.subject_id for p in chain]

        assert len(subject_ids) == len(set(subject_ids))

    def test_the_chain_of_an_unknown_node_is_empty(self) -> None:
        graph, _ = graph_with_edge("ev-1")

        assert ProvenanceTracker(graph, {}).chain("nope") == []


class TestAuditAcrossAGraph:
    def test_counts_corroborated_and_single_sourced_claims(self) -> None:
        graph = KnowledgeGraph()
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        domain = graph.add_node(NodeType.DOMAIN, "erkan.example", evidence_ids=["ev-1"])
        org = graph.add_node(
            NodeType.ORGANIZATION, "Example University", evidence_ids=["ev-2"]
        )

        graph.add_edge(
            person, domain, RelationType.OWNS_DOMAIN, evidence_ids=["ev-1", "ev-2"]
        )
        graph.add_edge(
            person, org, RelationType.CLAIMS_EDUCATION, evidence_ids=["ev-1"]
        )

        tracker = ProvenanceTracker.from_evidence(
            graph,
            [
                evidence("ev-1", source_url="https://github.com/erkan"),
                evidence("ev-2", source_url="https://erkan.example/about"),
            ],
        )
        report = tracker.audit()

        assert report.total_edges == 2
        assert report.corroborated == 1
        assert report.single_sourced == 1

    def test_reports_the_corroboration_rate(self) -> None:
        graph, _ = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        assert tracker.audit().corroboration_rate == 0.0

    def test_an_empty_graph_rates_zero_without_dividing_by_zero(self) -> None:
        tracker = ProvenanceTracker(KnowledgeGraph(), {})

        assert tracker.audit().corroboration_rate == 0.0

    def test_breaks_sources_down_by_reliability(self) -> None:
        graph, _ = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(
            graph, [evidence("ev-1", reliability=SourceReliability.HIGH)]
        )

        assert tracker.audit().sources_by_reliability == {"high": 1}

    def test_source_counts_reveal_a_graph_leaning_on_one_site(self) -> None:
        """A graph that looks broad and rests on one host is worth seeing."""
        graph = KnowledgeGraph()
        person = graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)
        for index in range(3):
            node = graph.add_node(
                NodeType.PROJECT, f"project-{index}", evidence_ids=[f"ev-{index}"]
            )
            graph.add_edge(
                person, node, RelationType.CREATED, evidence_ids=[f"ev-{index}"]
            )

        tracker = ProvenanceTracker.from_evidence(
            graph,
            [
                evidence(f"ev-{index}", source_url="https://github.com/erkan")
                for index in range(3)
            ],
        )

        assert tracker.sources() == {"github.com": 3}

    def test_an_edge_whose_only_evidence_is_gone_is_both_broken_and_unsupported(
        self,
    ) -> None:
        """Two distinct facts, both worth reporting.

        Broken says the record has a dangling citation. Unsupported says the
        claim currently rests on nothing. An edge that lost its only evidence
        is both, and collapsing them would hide one of them.
        """
        graph, edge_id = graph_with_edge("ev-gone")
        report = ProvenanceTracker(graph, {}).audit()

        assert report.unsupported == [edge_id]
        assert len(report.broken) == 1
        assert report.is_sound is False

    def test_an_edge_that_kept_one_source_is_broken_but_still_supported(self) -> None:
        graph, _ = graph_with_edge("ev-1", "ev-gone")
        report = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")]).audit()

        assert report.unsupported == []
        assert len(report.broken) == 1


class TestCitationDetail:
    def test_a_citation_carries_its_source_and_collector(self) -> None:
        graph, edge_id = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        citation = provenance.citations[0]
        assert citation.collector == "github"
        assert citation.source_url == "https://github.com/erkan"

    def test_a_citation_describes_itself_readably(self) -> None:
        graph, edge_id = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert "github observed" in provenance.citations[0].describe()

    def test_strong_sources_are_identifiable(self) -> None:
        graph, edge_id = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(
            graph, [evidence("ev-1", reliability=SourceReliability.HIGH)]
        )

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert provenance.has_strong_source is True

    def test_the_subject_states_the_claim_and_its_confidence(self) -> None:
        graph, edge_id = graph_with_edge("ev-1")
        tracker = ProvenanceTracker.from_evidence(graph, [evidence("ev-1")])

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert "owns_domain" in provenance.subject
        assert "confidence" in provenance.subject

    def test_an_unknown_edge_has_no_provenance(self) -> None:
        graph, _ = graph_with_edge("ev-1")

        assert ProvenanceTracker(graph, {}).for_edge("nope") is None

    def test_an_unknown_node_has_no_provenance(self) -> None:
        graph, _ = graph_with_edge("ev-1")

        assert ProvenanceTracker(graph, {}).for_node("nope") is None


class TestNothingIsReDerived:
    """This layer reads support; it never establishes it."""

    def test_provenance_reflects_only_what_the_graph_recorded(self) -> None:
        graph, edge_id = graph_with_edge("ev-1")
        # An evidence record the edge does not cite must not appear.
        tracker = ProvenanceTracker.from_evidence(
            graph, [evidence("ev-1"), evidence("ev-unrelated")]
        )

        provenance = tracker.for_edge(edge_id)

        assert provenance is not None
        assert [c.evidence_id for c in provenance.citations] == ["ev-1"]
