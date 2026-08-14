"""Evidence-into-graph tests.

This is the join that was missing: collectors produced evidence, the claim
layer turned it into identifiers, the graph knew how to hold them, and nothing
connected the three. A real run gathered twenty-eight observations and ended
with a graph holding two seeds and no edges — every layer working, every test
passing, and no note saying the two had never met.

So these tests are mostly about the seams rather than the pieces:

* **Something arrives.** Evidence with identifiers in it must produce nodes.
* **The right kind of something.** A repository under an account is a project,
  not a tenth profile — an entity resolver counting profile matches would read
  a prolific developer as ten identities.
* **Once.** A profile supplied as a seed and the same profile observed by a
  collector are one node, not two.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.graph.ingest import (
    MAX_NODES,
    ingest,
)
from osint_profiler.core.graph.model import NodeType, RelationType
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
)

pytestmark = pytest.mark.unit


def make_evidence(
    value: str,
    *,
    evidence_id: str = "",
    data_type: EvidenceType = EvidenceType.OBSERVATION,
    reliability: SourceReliability = SourceReliability.HIGH,
) -> Evidence:
    return Evidence(
        id=evidence_id or f"ev-{abs(hash(value)) % 10_000}",
        source_type="web",
        source_url="https://example.test/page",
        collector="website",
        content_hash="a" * 64,
        data_type=data_type,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.7, explanation="observed"),
        source_reliability=reliability,
    )


def graph_with_anchor(handle: str = "cyb3rkan") -> KnowledgeGraph:
    graph = KnowledgeGraph("inv-1")
    graph.add_node(NodeType.USERNAME, handle, is_seed=True)
    return graph


class TestEvidenceReachesTheGraph:
    """The regression: a run that collected everything and connected nothing."""

    def test_a_profile_url_becomes_a_node(self):
        graph = graph_with_anchor()

        report = ingest(
            graph, [make_evidence("https://github.com/cyb3rkan")], anchor_label="cyb3rkan"
        )

        assert report.nodes_added >= 1
        assert graph.find(NodeType.PROFILE, "github.com/cyb3rkan") is not None

    def test_the_node_is_tied_to_the_anchor(self):
        """An identifier nobody can connect is worth less than one that is."""
        graph = graph_with_anchor()

        ingest(
            graph, [make_evidence("https://github.com/cyb3rkan")], anchor_label="cyb3rkan"
        )

        assert graph.summary().edge_count == 1

    def test_every_node_cites_the_evidence_behind_it(self):
        """§18: a reviewer asking why must get an answer."""
        graph = graph_with_anchor()

        ingest(
            graph,
            [make_evidence("https://github.com/cyb3rkan", evidence_id="ev-42")],
            anchor_label="cyb3rkan",
        )

        node = graph.find(NodeType.PROFILE, "github.com/cyb3rkan")
        assert node is not None
        assert node.evidence_ids == ["ev-42"]

    def test_evidence_with_no_identifier_adds_no_node(self):
        """Page titles and meta tags are evidence, not graph structure."""
        graph = graph_with_anchor()

        report = ingest(
            graph,
            [make_evidence("og:site_name: GitHub"), make_evidence("Python")],
            anchor_label="cyb3rkan",
        )

        assert report.nodes_added == 0
        assert report.non_identifying > 0

    def test_what_was_dropped_is_counted(self):
        """Silence about a discarded observation reads as nothing to discard."""
        graph = graph_with_anchor()

        report = ingest(
            graph, [make_evidence("og:title: Overview")], anchor_label="cyb3rkan"
        )

        assert "carried no identifier" in report.describe()

    def test_ingesting_nothing_is_not_a_failure(self):
        graph = graph_with_anchor()

        report = ingest(graph, [], anchor_label="cyb3rkan")

        assert report.nodes_added == 0
        assert report.refused == []


class TestAccountsAndContentStayApart:
    """A repository is something a person made, not a place they are."""

    def test_a_repository_becomes_a_project(self):
        graph = graph_with_anchor()

        ingest(
            graph,
            [make_evidence("https://github.com/cyb3rkan/osint-profiler")],
            anchor_label="cyb3rkan",
        )

        assert graph.find(NodeType.PROJECT, "github.com/cyb3rkan/osint-profiler")
        assert graph.find(NodeType.PROFILE, "github.com/cyb3rkan/osint-profiler") is None

    def test_an_account_becomes_a_profile(self):
        graph = graph_with_anchor()

        ingest(
            graph, [make_evidence("https://github.com/cyb3rkan")], anchor_label="cyb3rkan"
        )

        assert graph.find(NodeType.PROFILE, "github.com/cyb3rkan")

    def test_a_repository_is_related_as_created(self):
        graph = graph_with_anchor()

        ingest(
            graph,
            [make_evidence("https://github.com/cyb3rkan/log-analyzer-ai")],
            anchor_label="cyb3rkan",
        )

        assert graph.edges()[0].relation_type is RelationType.CREATED

    def test_a_profile_is_related_as_owned(self):
        graph = graph_with_anchor()

        ingest(
            graph, [make_evidence("https://github.com/cyb3rkan")], anchor_label="cyb3rkan"
        )

        assert graph.edges()[0].relation_type is RelationType.OWNS_PROFILE

    def test_a_linkedin_profile_is_not_filed_as_a_project(self):
        """LinkedIn puts accounts at /in/<handle>, so depth alone misreads it.

        Regression: counting path segments filed a person's LinkedIn profile
        as something they created.
        """
        graph = graph_with_anchor()

        ingest(
            graph,
            [make_evidence("https://www.linkedin.com/in/erkansahin23/")],
            anchor_label="cyb3rkan",
        )

        assert graph.find(NodeType.PROFILE, "linkedin.com/in/erkansahin23")
        assert graph.edges()[0].relation_type is RelationType.OWNS_PROFILE

    def test_many_repositories_do_not_become_many_profiles(self):
        """The failure this split exists to prevent."""
        graph = graph_with_anchor()
        repos = [
            make_evidence(f"https://github.com/cyb3rkan/repo-{index}")
            for index in range(7)
        ]

        ingest(graph, repos, anchor_label="cyb3rkan")

        assert len(graph.nodes(node_type=NodeType.PROFILE)) == 0
        assert len(graph.nodes(node_type=NodeType.PROJECT)) == 7


class TestNoDuplication:
    def test_a_profile_url_does_not_also_become_a_username(self):
        """Both claims come from the same string; two nodes for one account."""
        graph = graph_with_anchor()

        ingest(
            graph, [make_evidence("https://github.com/cyb3rkan")], anchor_label="cyb3rkan"
        )

        usernames = graph.nodes(node_type=NodeType.USERNAME)
        assert [n.label for n in usernames] == ["cyb3rkan"]  # the anchor only

    def test_the_same_profile_seen_twice_is_one_node(self):
        graph = graph_with_anchor()

        ingest(
            graph,
            [
                make_evidence("https://github.com/cyb3rkan", evidence_id="ev-1"),
                make_evidence("https://github.com/cyb3rkan", evidence_id="ev-2"),
            ],
            anchor_label="cyb3rkan",
        )

        assert len(graph.nodes(node_type=NodeType.PROFILE)) == 1

    def test_a_node_is_labelled_by_its_comparable_value(self):
        """raw_value carries the whole original string for every claim it made."""
        graph = graph_with_anchor()

        ingest(
            graph, [make_evidence("https://github.com/cyb3rkan")], anchor_label="cyb3rkan"
        )

        node = graph.nodes(node_type=NodeType.PROFILE)[0]
        assert node.label == "github.com/cyb3rkan"


class TestAnchoring:
    def test_without_an_anchor_nodes_are_still_recorded(self):
        """An identifier nobody can tie to the subject is still worth having."""
        graph = KnowledgeGraph("inv-1")

        report = ingest(graph, [make_evidence("https://github.com/cyb3rkan")])

        assert report.nodes_added == 1
        assert report.edges_added == 0

    def test_no_edge_is_invented_to_look_connected(self):
        graph = KnowledgeGraph("inv-1")

        ingest(graph, [make_evidence("https://github.com/cyb3rkan")])

        assert graph.edges() == []

    def test_an_anchor_that_is_not_in_the_graph_anchors_nothing(self):
        graph = KnowledgeGraph("inv-1")

        report = ingest(
            graph, [make_evidence("https://github.com/cyb3rkan")], anchor_label="absent"
        )

        assert report.nodes_added == 1
        assert report.edges_added == 0


class TestBounds:
    def test_a_runaway_collector_truncates_rather_than_floods(self):
        graph = graph_with_anchor()
        many = [
            make_evidence(f"https://example{index}.test/user{index}")
            for index in range(MAX_NODES + 50)
        ]

        report = ingest(graph, many, anchor_label="cyb3rkan")

        assert report.truncated
        assert graph.summary().node_count <= MAX_NODES + 1

    def test_truncation_is_stated(self):
        """A partial graph must not read as a complete one."""
        graph = graph_with_anchor()
        many = [
            make_evidence(f"https://example{index}.test/user{index}")
            for index in range(MAX_NODES + 50)
        ]

        report = ingest(graph, many, anchor_label="cyb3rkan")

        assert "ceiling" in report.describe()
