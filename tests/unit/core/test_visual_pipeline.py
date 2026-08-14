"""Image correlation, end to end through the orchestrator.

The correlation tests check the matching rules in isolation. These check that
the wiring actually carries them: an image seed reaching the pipeline must end
up as evidence, and the clues in that evidence must reach the correlation phase
with enough structure to match on.

That last part is the one worth testing here rather than trusting. Every image
clue but the file hash stores as a plain `observation`, so a location and a
camera model are indistinguishable once written to evidence — the clues have to
travel alongside it, and a refactor that quietly dropped them would leave the
correlation phase silently matching nothing.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.collectors.visual.collector import VisualCollector
from osint_profiler.core.engagement.service import EngagementService
from osint_profiler.core.evidence.service import EvidenceService
from osint_profiler.core.graph.model import NodeType
from osint_profiler.core.investigation.service import InvestigationService
from osint_profiler.core.models import (
    Engagement,
    EngagementType,
    InvestigationDepth,
    Seed,
    SeedType,
)
from osint_profiler.core.orchestrator.engine import (
    InvestigationOrchestrator,
    OrchestratorContext,
)
from osint_profiler.core.orchestrator.model import Phase
from tests.unit.core.test_visual_inspect import ascii_entry, build_exif, build_jpeg

pytestmark = pytest.mark.asyncio


@pytest.fixture
def engagement() -> Engagement:
    return Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Case",
    )


async def run_with_image(
    engagement: Engagement,
    tmp_path,
    *,
    image_bytes: bytes,
    extra_seeds: list[tuple[SeedType, str]] | None = None,
):
    """Run the pipeline over one local image plus any anchoring seeds."""
    (tmp_path / "photo.jpg").write_bytes(image_bytes)

    registry = CollectorRegistry()
    registry.register(VisualCollector(image_root=tmp_path))

    engagements = EngagementService()
    investigations = InvestigationService(known_engagement_ids={engagement.id})

    investigation = investigations.create_investigation(
        engagement_id=engagement.id,
        title="Case",
        depth=InvestigationDepth.STANDARD,
    )
    for seed_type, value in (extra_seeds or []) + [(SeedType.IMAGE, "photo.jpg")]:
        investigations.add_seed(
            investigation, Seed(id=str(uuid4()), seed_type=seed_type, value=value)
        )

    orchestrator = InvestigationOrchestrator(
        OrchestratorContext(
            engagement=engagement,
            investigations=investigations,
            collectors=registry,
            evidence=EvidenceService(),
            engagements=engagements,
        )
    )

    result = await orchestrator.run(investigation)
    return result, investigation


class TestEvidenceReachesThePipeline:
    async def test_an_image_seed_produces_evidence(self, engagement, tmp_path):
        exif = build_exif(entries=[ascii_entry(0x0110, "EOS 5D")])
        result, investigation = await run_with_image(
            engagement,
            tmp_path,
            image_bytes=build_jpeg(exif=exif),
            # A strong seed set, so the intelligence gate opens and the run
            # reaches discovery at all.
            extra_seeds=[
                (SeedType.FULL_NAME, "Erkan Şahin"),
                (SeedType.USERNAME, "erkanx99"),
                (SeedType.DOMAIN, "erkan.example"),
            ],
        )

        assert result.evidence_count > 0
        assert any(e.collector == "visual" for e in investigation.evidence)


class TestCorrelationRunsInThePipeline:
    """The wiring, not the matching rules."""

    async def test_an_attribution_match_is_reported(self, engagement, tmp_path):
        """The name in the file matches the person seed already in the graph."""
        exif = build_exif(entries=[ascii_entry(0x013B, "Erkan Şahin")])

        result, _ = await run_with_image(
            engagement,
            tmp_path,
            image_bytes=build_jpeg(exif=exif),
            extra_seeds=[
                (SeedType.FULL_NAME, "Erkan Şahin"),
                (SeedType.USERNAME, "erkanx99"),
                (SeedType.DOMAIN, "erkan.example"),
            ],
        )

        correlation = next(
            phase for phase in result.phases if phase.phase is Phase.CORRELATION
        )
        # Asserting on the match specifically, not merely that the phase said
        # something about images: "0 correlations" would pass the looser check.
        assert any(
            "image correlation(s) matched" in note for note in correlation.notes
        )
        assert correlation.relations_added >= 1

    async def test_an_image_naming_nobody_known_matches_nothing(
        self, engagement, tmp_path
    ):
        """A photograph must not attach itself to an identity it never named."""
        exif = build_exif(entries=[ascii_entry(0x013B, "Someone Unrelated")])

        result, _ = await run_with_image(
            engagement,
            tmp_path,
            image_bytes=build_jpeg(exif=exif),
            extra_seeds=[
                (SeedType.FULL_NAME, "Erkan Şahin"),
                (SeedType.USERNAME, "erkanx99"),
                (SeedType.DOMAIN, "erkan.example"),
            ],
        )

        correlation = next(
            phase for phase in result.phases if phase.phase is Phase.CORRELATION
        )
        assert not any(
            "image correlation(s) matched" in note for note in correlation.notes
        )

    async def test_a_correlated_edge_carries_its_caveat_into_the_graph(
        self, engagement, tmp_path
    ):
        """§18: a reviewer asking why an edge exists must get an answer.

        Checked end to end because the caveat passes through three layers — the
        clue, the correlation, the edge — and losing it anywhere would leave
        the graph holding a bare relation whose weakness nobody can see.
        """
        from osint_profiler.core.graph.builder import build_graph
        from osint_profiler.core.visual.correlate import apply, correlate, image_node_for

        exif = build_exif(entries=[ascii_entry(0x013B, "Erkan Şahin")])
        (tmp_path / "photo.jpg").write_bytes(build_jpeg(exif=exif))

        from osint_profiler.core.collectors.base import CollectorContext

        context = CollectorContext(
            investigation_id="inv-1",
            engagement=engagement,
            seeds=[Seed(id="s1", seed_type=SeedType.IMAGE, value="photo.jpg")],
            evidence=EvidenceService(),
            engagements=EngagementService(),
        )
        collected = await VisualCollector(image_root=tmp_path).collect(context)

        graph = build_graph(
            InvestigationService(
                known_engagement_ids={engagement.id}
            ).create_investigation(engagement_id=engagement.id, title="Case")
        )
        graph.add_node(NodeType.PERSON, "Erkan Şahin", is_seed=True)

        findings = collected.metadata["findings"][0]
        citations = collected.metadata["clue_evidence_ids"]["photo.jpg"]
        node = image_node_for("photo.jpg", list(citations.values()), graph)

        apply(correlate(findings, graph), graph, node, evidence_ids=citations)

        edge = graph.edges()[0]
        assert "not the photograph's subject" in edge.confidence.explanation
        assert edge.evidence_ids

    async def test_the_run_survives_an_image_with_no_metadata(
        self, engagement, tmp_path
    ):
        result, _ = await run_with_image(
            engagement,
            tmp_path,
            image_bytes=build_jpeg(),
            extra_seeds=[
                (SeedType.FULL_NAME, "Erkan Şahin"),
                (SeedType.USERNAME, "erkanx99"),
                (SeedType.DOMAIN, "erkan.example"),
            ],
        )

        assert not result.failures


class TestCluesSurviveTheHandoff:
    """The reason this wiring is not obvious.

    Evidence records cannot express a clue's kind: everything but the file hash
    stores as `observation`. So the collector hands its findings over on the
    result, and these tests are what would notice if that stopped happening.
    """

    async def test_the_collector_carries_its_findings(self, engagement, tmp_path):
        from osint_profiler.core.collectors.base import CollectorContext
        from osint_profiler.core.models import Seed
        from osint_profiler.core.visual.clues import VisualFindings

        (tmp_path / "photo.jpg").write_bytes(
            build_jpeg(exif=build_exif(entries=[ascii_entry(0x013B, "A Name")]))
        )

        context = CollectorContext(
            investigation_id="inv-1",
            engagement=engagement,
            seeds=[Seed(id="s1", seed_type=SeedType.IMAGE, value="photo.jpg")],
            evidence=EvidenceService(),
            engagements=EngagementService(),
        )
        collected = await VisualCollector(image_root=tmp_path).collect(context)

        findings = collected.metadata["findings"]
        assert findings
        assert all(isinstance(f, VisualFindings) for f in findings)

    async def test_every_clue_can_cite_its_evidence(self, engagement, tmp_path):
        """An uncited correlation is refused, so the citations must be there."""
        from osint_profiler.core.collectors.base import CollectorContext
        from osint_profiler.core.models import Seed

        (tmp_path / "photo.jpg").write_bytes(
            build_jpeg(exif=build_exif(entries=[ascii_entry(0x013B, "A Name")]))
        )

        context = CollectorContext(
            investigation_id="inv-1",
            engagement=engagement,
            seeds=[Seed(id="s1", seed_type=SeedType.IMAGE, value="photo.jpg")],
            evidence=EvidenceService(),
            engagements=EngagementService(),
        )
        collected = await VisualCollector(image_root=tmp_path).collect(context)

        citations = collected.metadata["clue_evidence_ids"]["photo.jpg"]
        findings = collected.metadata["findings"][0]

        for clue in findings.clues:
            assert clue.value in citations

    async def test_a_duplicate_clue_still_gets_a_citation(
        self, engagement, tmp_path
    ):
        """Two images sharing a value must not leave the second uncited."""
        from osint_profiler.core.collectors.base import CollectorContext
        from osint_profiler.core.models import Seed

        exif = build_exif(entries=[ascii_entry(0x013B, "Same Name")])
        (tmp_path / "one.jpg").write_bytes(build_jpeg(1920, 1080, exif=exif))
        (tmp_path / "two.jpg").write_bytes(build_jpeg(800, 600, exif=exif))

        context = CollectorContext(
            investigation_id="inv-1",
            engagement=engagement,
            seeds=[
                Seed(id="s1", seed_type=SeedType.IMAGE, value="one.jpg"),
                Seed(id="s2", seed_type=SeedType.IMAGE, value="two.jpg"),
            ],
            evidence=EvidenceService(),
            engagements=EngagementService(),
        )
        collected = await VisualCollector(image_root=tmp_path).collect(context)

        citations = collected.metadata["clue_evidence_ids"]
        assert "Same Name" in citations["one.jpg"]
        assert "Same Name" in citations["two.jpg"]


class TestImageNodesInTheGraph:
    async def test_an_image_seed_becomes_an_image_node(self, engagement, tmp_path):
        """Not a document node: the two answer different questions."""
        from osint_profiler.core.graph.builder import build_graph

        _, investigation = await run_with_image(
            engagement,
            tmp_path,
            image_bytes=build_jpeg(),
            extra_seeds=[
                (SeedType.FULL_NAME, "Erkan Şahin"),
                (SeedType.USERNAME, "erkanx99"),
                (SeedType.DOMAIN, "erkan.example"),
            ],
        )

        graph = build_graph(investigation)
        assert graph.find(NodeType.IMAGE, "photo.jpg") is not None
