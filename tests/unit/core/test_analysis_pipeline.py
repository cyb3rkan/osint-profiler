"""The evidence analyst, end to end through the orchestrator.

The analyst's own tests check its rules in isolation. These check that the
wiring carries them, and three properties in particular:

* **The deterministic pass does not depend on a model.** Contradictions are
  derived from what was observed, and an absent provider must cost inferences
  rather than the phase.
* **Inferences land beside evidence, never in it.** §16: a reader must be able
  to tell what a collector observed from what a model concluded.
* **A run with no model says so**, rather than looking like one whose model
  found nothing.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from osint_profiler.core.analysts.evidence import EvidenceAnalyst
from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.engagement.service import EngagementService
from osint_profiler.core.evidence.service import EvidenceService
from osint_profiler.core.investigation.service import InvestigationService
from osint_profiler.core.models import (
    Engagement,
    EngagementType,
    EvidenceType,
    InvestigationDepth,
    Seed,
    SeedType,
)
from osint_profiler.core.orchestrator.engine import (
    InvestigationOrchestrator,
    OrchestratorContext,
)
from osint_profiler.core.orchestrator.model import Phase
from osint_profiler.core.providers.ai.base import AIFinding
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.providers.ai.service import AIProviderRegistry, AIService
from osint_profiler.core.reliability.service import SourceContext, SourceKind

pytestmark = pytest.mark.asyncio

STRONG_SEEDS = [
    (SeedType.FULL_NAME, "Erkan Şahin"),
    (SeedType.USERNAME, "erkanx99"),
    (SeedType.DOMAIN, "erkan.example"),
]


@pytest.fixture
def engagement() -> Engagement:
    return Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Case",
    )


def build_analyst(
    findings: list[AIFinding] | None = None, **provider_kwargs: object
) -> tuple[EvidenceAnalyst, MockAIProvider]:
    provider = MockAIProvider(
        default_findings=findings or [], **provider_kwargs  # type: ignore[arg-type]
    )
    registry = AIProviderRegistry()
    registry.register(provider)
    return EvidenceAnalyst(ai=AIService(registry=registry)), provider


class StubCollector(Collector):
    """Produces evidence without touching anything, so the analyst has input.

    The pipeline tests need a run that actually collects something — an
    analyst handed nothing reports "no evidence" and never reaches the model,
    which would leave the interesting path untested.
    """

    name = "stub"

    def __init__(self, values: list[str]):
        self.values = values

    def supports(self, context: CollectorContext) -> bool:
        return True

    async def collect(self, context: CollectorContext) -> CollectorResult:
        result = CollectorResult(collector_name=self.name)
        for index, value in enumerate(self.values):
            intake = context.evidence.submit(
                source_type="web",
                collector=self.name,
                raw_value=value,
                normalized_value=value,
                data_type=EvidenceType.OBSERVATION,
                source_url=f"https://example.test/{index}",
                source_kind=SourceKind.PLATFORM_PROFILE,
                source_context=SourceContext(primary_source=True),
            )
            if not intake.is_duplicate:
                result.evidence.append(intake.evidence)
        return result


async def run_pipeline(
    engagement: Engagement,
    *,
    analyst: EvidenceAnalyst | None = None,
    collected: list[str] | None = None,
):
    """Run the whole pipeline, optionally collecting `collected` first."""
    investigations = InvestigationService(known_engagement_ids={engagement.id})
    investigation = investigations.create_investigation(
        engagement_id=engagement.id,
        title="Case",
        depth=InvestigationDepth.STANDARD,
    )
    for seed_type, value in STRONG_SEEDS:
        investigations.add_seed(
            investigation, Seed(id=str(uuid4()), seed_type=seed_type, value=value)
        )

    collectors = CollectorRegistry()
    if collected:
        collectors.register(StubCollector(collected))

    orchestrator = InvestigationOrchestrator(
        OrchestratorContext(
            engagement=engagement,
            investigations=investigations,
            collectors=collectors,
            evidence=EvidenceService(),
            engagements=EngagementService(),
        ),
        analyst=analyst,
    )

    result = await orchestrator.run(investigation)
    return result, investigation


async def run_pipeline_with_response(
    engagement: Engagement,
    analyst: EvidenceAnalyst,
    provider: MockAIProvider,
    responder,
    *,
    collected: list[str],
):
    """Run the pipeline, building the model's response from real evidence ids.

    Evidence ids are assigned during collection, so a finding that cites one
    cannot be written in advance. The provider's response is filled in on its
    first call, from the ids the request actually carried — which is also the
    only honest way to test that a *valid* citation survives the round trip.
    """
    original_analyze = provider.analyze

    async def analyze(request):
        if not provider.default_findings:
            await responder([item.id for item in request.evidence])
        return await original_analyze(request)

    provider.analyze = analyze  # type: ignore[method-assign]

    return await run_pipeline(engagement, analyst=analyst, collected=collected)


def analysis_phase(result):
    return next(p for p in result.phases if p.phase is Phase.ANALYSIS)


class TestTheDeterministicPassIsIndependent:
    async def test_analysis_runs_without_a_model(self, engagement):
        """§16: contradictions come from what was observed, not from a model."""
        result, _ = await run_pipeline(engagement)

        phase = analysis_phase(result)
        assert phase.succeeded
        assert any("contradiction" in note for note in phase.notes)

    async def test_no_analyst_adds_no_notes_of_its_own(self, engagement):
        """The majority case: nobody configured a model, and it stays quiet."""
        result, _ = await run_pipeline(engagement)

        phase = analysis_phase(result)
        assert not any("inference" in note for note in phase.notes)

    async def test_no_analyst_leaves_the_run_successful(self, engagement):
        result, _ = await run_pipeline(engagement)

        assert not result.failures


class TestInferencesLandBesideEvidence:
    """The interesting path: evidence was collected and a model read it."""

    async def test_a_cited_inference_reaches_the_investigation(self, engagement):
        analyst, provider = build_analyst()

        # The stub's evidence ids are assigned at collection time, so the
        # response is built once they exist.
        async def responder(evidence_ids: list[str]) -> None:
            provider.default_findings = [
                AIFinding(
                    finding="The handle is used consistently across sources",
                    evidence_ids=(evidence_ids[0],),
                    confidence=0.7,
                )
            ]

        _, investigation = await run_pipeline_with_response(
            engagement, analyst, provider, responder,
            collected=["github.com/erkanx99"],
        )

        assert len(investigation.inferences) == 1
        assert investigation.inferences[0].produced_by == "mock"
        assert investigation.inferences[0].evidence_ids

    async def test_an_inference_never_enters_the_evidence_list(self, engagement):
        """The separation a reader depends on: observed vs concluded."""
        analyst, provider = build_analyst()

        async def responder(evidence_ids: list[str]) -> None:
            provider.default_findings = [
                AIFinding(
                    finding="A conclusion",
                    evidence_ids=(evidence_ids[0],),
                    confidence=0.7,
                )
            ]

        _, investigation = await run_pipeline_with_response(
            engagement, analyst, provider, responder, collected=["a claim"]
        )

        assert len(investigation.inferences) == 1
        assert all(
            item.collector == "stub" for item in investigation.evidence
        )
        assert len(investigation.evidence) == 1  # nothing was added to it

    async def test_an_uncited_finding_does_not_reach_the_investigation(
        self, engagement
    ):
        """§16 holding end to end, not just in the analyst's own tests."""
        analyst, _ = build_analyst(
            [AIFinding(finding="Unsupported", evidence_ids=(), confidence=0.9)]
        )

        result, investigation = await run_pipeline(
            engagement, analyst=analyst, collected=["a claim"]
        )

        assert investigation.inferences == []
        phase = analysis_phase(result)
        assert any("refused" in note for note in phase.notes)

    async def test_a_finding_citing_invented_evidence_is_refused(self, engagement):
        analyst, _ = build_analyst(
            [
                AIFinding(
                    finding="Invented provenance",
                    evidence_ids=("ev-does-not-exist",),
                    confidence=0.9,
                )
            ]
        )

        _, investigation = await run_pipeline(
            engagement, analyst=analyst, collected=["a claim"]
        )

        assert investigation.inferences == []


class TestReporting:
    async def test_the_model_is_not_called_when_nothing_was_collected(
        self, engagement
    ):
        analyst, provider = build_analyst()

        result, _ = await run_pipeline(engagement, analyst=analyst)

        phase = analysis_phase(result)
        assert any("no analysis" in note for note in phase.notes)
        assert provider.calls == []

    async def test_an_analysis_that_ran_reports_what_it_read(self, engagement):
        analyst, _ = build_analyst()

        result, _ = await run_pipeline(
            engagement, analyst=analyst, collected=["a claim", "another claim"]
        )

        phase = analysis_phase(result)
        assert any("evidence item(s)" in note for note in phase.notes)

    async def test_a_provider_failure_does_not_fail_the_phase(self, engagement):
        from osint_profiler.core.providers.ai.base import AIResponseError

        analyst, _ = build_analyst(failure=AIResponseError("upstream 500"))

        result, _ = await run_pipeline(
            engagement, analyst=analyst, collected=["a claim"]
        )

        phase = analysis_phase(result)
        assert phase.succeeded
        assert any("upstream 500" in note for note in phase.notes)

    async def test_the_contradiction_note_survives_alongside_ai_notes(
        self, engagement
    ):
        """The deterministic finding is not displaced by the model's."""
        analyst, _ = build_analyst()

        result, _ = await run_pipeline(
            engagement, analyst=analyst, collected=["a claim"]
        )

        phase = analysis_phase(result)
        assert any("contradiction" in note for note in phase.notes)
