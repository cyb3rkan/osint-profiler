"""One investigation, one graph — whoever asks.

Two defects met here, and both had the same shape: a layer that worked
correctly on its own while disagreeing with its neighbour, with nothing in the
output saying so.

**The run's graph and every later command's graph differed.** `investigate`
ingested evidence into the graph it built in memory; `graph summary` rebuilt
from disk without ingesting. The run reported twenty nodes, the next command
reported two, and both were internally consistent.

**The investigation object and the store differed.** A finished run held
twenty-eight observations on the investigation while the evidence table stayed
empty, because `save_investigation` wrote only the investigation row. Reload
and the evidence was gone — except from the investigation's own payload, which
is why nothing looked broken until two readers were compared.

These tests pin the invariant rather than either implementation: any two ways
of asking for an investigation's graph must agree.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from osint_profiler.core.graph.builder import build, build_graph
from osint_profiler.core.graph.model import NodeType
from osint_profiler.core.models import (
    Confidence,
    Engagement,
    EngagementType,
    Evidence,
    EvidenceType,
    Investigation,
    InvestigationStatus,
    Seed,
    SeedType,
    SourceReliability,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

pytestmark = pytest.mark.unit


def make_evidence(value: str, evidence_id: str = "") -> Evidence:
    return Evidence(
        id=evidence_id or str(uuid4()),
        source_type="web",
        source_url="https://example.test/page",
        collector="website",
        content_hash="a" * 64,
        data_type=EvidenceType.OBSERVATION,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.7, explanation="observed"),
        source_reliability=SourceReliability.HIGH,
    )


def make_investigation(evidence: list[Evidence] | None = None) -> Investigation:
    investigation = Investigation(
        id=str(uuid4()),
        engagement_id="eng-1",
        title="Case",
        status=InvestigationStatus.COMPLETED,
    )
    investigation.seeds.append(
        Seed(id="s1", seed_type=SeedType.USERNAME, value="cyb3rkan")
    )
    investigation.evidence.extend(evidence or [])
    return investigation


class TestTheGraphIsTheSameWhoeverBuildsIt:
    """The regression: a run and the commands that read it disagreed."""

    def test_building_ingests_the_evidence(self):
        investigation = make_investigation(
            [make_evidence("https://github.com/cyb3rkan")]
        )

        graph = build_graph(investigation)

        assert graph.find(NodeType.PROFILE, "github.com/cyb3rkan") is not None

    def test_evidence_passed_explicitly_is_ingested(self):
        """The CLI path: evidence comes from the store, not the object."""
        investigation = make_investigation()
        evidence = [make_evidence("https://github.com/cyb3rkan")]

        graph = build_graph(investigation, evidence=evidence)

        assert graph.find(NodeType.PROFILE, "github.com/cyb3rkan") is not None

    def test_both_paths_produce_the_same_graph(self):
        """The invariant, stated directly."""
        evidence = [
            make_evidence("https://github.com/cyb3rkan"),
            make_evidence("https://github.com/cyb3rkan/osint-profiler"),
        ]
        investigation = make_investigation(evidence)

        from_object = build_graph(investigation)
        from_store = build_graph(investigation, evidence=evidence)

        assert from_object.summary().node_count == from_store.summary().node_count
        assert from_object.summary().edge_count == from_store.summary().edge_count

    def test_what_the_evidence_added_is_reported(self):
        """A thin graph must be a stated outcome, not a mystery."""
        investigation = make_investigation(
            [
                make_evidence("https://github.com/cyb3rkan"),
                make_evidence("og:site_name: GitHub"),
            ]
        )

        report = build(investigation)

        assert report.ingested.nodes_added >= 1
        assert report.ingested.non_identifying >= 1

    def test_an_investigation_with_no_evidence_still_builds(self):
        investigation = make_investigation()

        report = build(investigation)

        assert report.graph.summary().node_count == 1  # the seed
        assert report.ingested.nodes_added == 0

    def test_a_seed_profile_and_the_same_profile_observed_are_one_node(self):
        """Regression: the seed kept its scheme, the observation did not."""
        investigation = make_investigation(
            [make_evidence("https://github.com/cyb3rkan")]
        )
        investigation.seeds.append(
            Seed(
                id="s2",
                seed_type=SeedType.PUBLIC_SOCIAL_PROFILE,
                value="https://github.com/cyb3rkan",
            )
        )

        graph = build_graph(investigation)

        assert len(graph.nodes(node_type=NodeType.PROFILE)) == 1


class TestSavingPersistsEverything:
    """The second regression: the object and the store disagreed."""

    @pytest.fixture
    def store(self, tmp_path):
        store = SQLiteStore(tmp_path / "consistency.db")
        store.save_engagement(
            Engagement(
                id="eng-1",
                engagement_type=EngagementType.SELF_ASSESSMENT,
                name="Case",
            )
        )
        return store

    def test_evidence_survives_a_save_and_reload(self, store):
        investigation = make_investigation(
            [make_evidence("https://github.com/cyb3rkan", "ev-1")]
        )

        store.save_investigation(investigation)

        assert len(store.evidence.list(investigation.id)) == 1

    def test_the_reloaded_graph_matches_the_run(self, store):
        """The end-to-end shape of the bug, in one assertion."""
        evidence = [
            make_evidence("https://github.com/cyb3rkan", "ev-1"),
            make_evidence("https://github.com/cyb3rkan/osint-profiler", "ev-2"),
        ]
        investigation = make_investigation(evidence)
        during_run = build_graph(investigation).summary()

        store.save_investigation(investigation)
        reloaded = store.investigations.get(investigation.id)
        assert reloaded is not None
        after_reload = build_graph(
            reloaded,
            evidence=store.evidence.list(investigation.id),
            entities=store.entities.list(investigation.id),
            relations=store.relations.list(investigation.id),
        ).summary()

        assert after_reload.node_count == during_run.node_count
        assert after_reload.edge_count == during_run.edge_count

    def test_saving_twice_does_not_duplicate(self, store):
        """Writes are keyed by id, so a re-save is a no-op."""
        investigation = make_investigation(
            [make_evidence("https://github.com/cyb3rkan", "ev-1")]
        )

        store.save_investigation(investigation)
        store.save_investigation(investigation)

        assert len(store.evidence.list(investigation.id)) == 1

    def test_an_empty_investigation_saves_cleanly(self, store):
        investigation = make_investigation()

        store.save_investigation(investigation)

        assert store.investigations.get(investigation.id) is not None
        assert store.evidence.list(investigation.id) == []
