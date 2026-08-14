"""What running the pipeline end to end must get right.

Two properties dominate. The intelligence gate must actually stop a run, not
merely log its objection — a gate the orchestrator steps over is decorative.
And a truncated run must be distinguishable from a finished one, because their
results look alike and only one of them is a complete picture.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits, Resource
from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.investigation.service import InvestigationService
from osint_profiler.core.models import (
    Confidence,
    Engagement,
    EngagementType,
    Evidence,
    EvidenceType,
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Seed,
    SeedType,
    SourceReliability,
)
from osint_profiler.core.orchestrator.engine import (
    PIPELINE,
    STATE_BY_PHASE,
    InvestigationOrchestrator,
    OrchestratorContext,
    subject_of,
)
from osint_profiler.core.orchestrator.model import Phase, StopReason

pytestmark = pytest.mark.asyncio


def engagement() -> Engagement:
    return Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Self assessment",
    )


def strong_seeds() -> list[Seed]:
    """A seed set the gate will open for: a name plus a distinctive handle."""
    return [
        Seed(id="s1", seed_type=SeedType.FULL_NAME, value="Erkan Şahin"),
        Seed(id="s2", seed_type=SeedType.USERNAME, value="erkanx99"),
        Seed(id="s3", seed_type=SeedType.DOMAIN, value="erkan.example"),
    ]


def investigation(
    *, seeds: list[Seed] | None = None, depth: InvestigationDepth = InvestigationDepth.STANDARD
) -> Investigation:
    return Investigation(
        id="inv-1",
        engagement_id="eng-1",
        title="Case",
        depth=depth,
        seeds=seeds if seeds is not None else strong_seeds(),
    )


class RecordingCollector(Collector):
    """A collector that reports what it was given and produces one observation."""

    name = "recording"

    def __init__(
        self, *, fail: bool = False, evidence_count: int = 1
    ) -> None:
        self.fail = fail
        self.evidence_count = evidence_count
        self.contexts: list[CollectorContext] = []

    async def collect(self, context: CollectorContext) -> CollectorResult:
        self.contexts.append(context)
        if self.fail:
            raise RuntimeError("collector broke")

        return CollectorResult(
            collector_name=self.name,
            evidence=[
                Evidence(
                    id=f"ev-{index}",
                    source_type="web",
                    source_url=f"https://example.com/{index}",
                    collector=self.name,
                    data_type=EvidenceType.OBSERVATION,
                    raw_value=f"observation {index}",
                    normalized_value=f"observation {index}",
                    confidence=Confidence(score=0.8),
                    source_reliability=SourceReliability.MEDIUM,
                )
                for index in range(self.evidence_count)
            ],
        )


def context_for(
    target: Investigation,
    *,
    collectors: CollectorRegistry | None = None,
    budget: BudgetEngine | None = None,
) -> OrchestratorContext:
    return OrchestratorContext(
        engagement=engagement(),
        investigations=InvestigationService(investigations={target.id: target}),
        collectors=collectors or CollectorRegistry(),
        budget=budget,
    )


class TestPipelineShape:
    async def test_the_declared_order_is_the_order_that_runs(self) -> None:
        """The sequence is readable in one place and asserted here."""
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        assert [phase.phase for phase in result.phases] == list(PIPELINE)

    async def test_every_phase_has_a_lifecycle_state(self) -> None:
        assert set(STATE_BY_PHASE) == set(Phase)

    async def test_a_complete_run_ends_completed(self) -> None:
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        assert result.stop_reason is StopReason.COMPLETED
        assert result.final_status is InvestigationStatus.COMPLETED
        assert result.completed is True

    async def test_a_run_can_stop_at_a_named_phase(self) -> None:
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(
            target, until=Phase.CORRELATION
        )

        assert result.stop_reason is StopReason.REACHED_REQUESTED_PHASE
        assert result.reached(Phase.CORRELATION)
        assert not result.reached(Phase.EXPANSION)

    async def test_stopping_early_is_not_truncation(self) -> None:
        """The operator asked for it; nothing was cut short."""
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(
            target, until=Phase.DISCOVERY
        )

        assert result.was_truncated is False
        assert result.completed is True


class TestIntelligenceGate:
    """The gate is not advisory."""

    async def test_weak_seeds_stop_the_run(self) -> None:
        """A broad search from a common name profiles the wrong people."""
        target = investigation(
            seeds=[Seed(id="s1", seed_type=SeedType.CITY, value="İstanbul")]
        )

        result = await InvestigationOrchestrator(context_for(target)).run(target)

        assert result.stop_reason is StopReason.GATE_CLOSED

    async def test_a_closed_gate_reaches_nothing_outward(self) -> None:
        collector = RecordingCollector()
        registry = CollectorRegistry()
        registry.register(collector)
        target = investigation(
            seeds=[Seed(id="s1", seed_type=SeedType.CITY, value="İstanbul")]
        )

        await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        assert collector.contexts == []

    async def test_a_closed_gate_lands_in_insufficient_seed(self) -> None:
        target = investigation(
            seeds=[Seed(id="s1", seed_type=SeedType.CITY, value="İstanbul")]
        )

        result = await InvestigationOrchestrator(context_for(target)).run(target)

        assert result.final_status is InvestigationStatus.INSUFFICIENT_SEED

    async def test_a_closed_gate_counts_as_truncation_not_completion(self) -> None:
        target = investigation(seeds=[])

        result = await InvestigationOrchestrator(context_for(target)).run(target)

        assert result.was_truncated is True
        assert result.completed is False

    async def test_a_closed_gate_says_what_would_help(self) -> None:
        target = investigation(
            seeds=[Seed(id="s1", seed_type=SeedType.CITY, value="İstanbul")]
        )

        result = await InvestigationOrchestrator(context_for(target)).run(target)

        notes = " ".join(result.phases[0].notes)
        assert "would help" in notes


class TestDiscovery:
    async def test_collectors_receive_the_investigations_seeds(self) -> None:
        collector = RecordingCollector()
        registry = CollectorRegistry()
        registry.register(collector)
        target = investigation()

        await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        assert len(collector.contexts) == 1
        assert len(collector.contexts[0].seeds) == 3

    async def test_collectors_receive_the_run_budget(self) -> None:
        """A collector handed no budget would be unmetered."""
        collector = RecordingCollector()
        registry = CollectorRegistry()
        registry.register(collector)
        target = investigation()

        await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        assert collector.contexts[0].budget is not None

    async def test_collected_evidence_reaches_the_investigation(self) -> None:
        registry = CollectorRegistry()
        registry.register(RecordingCollector(evidence_count=3))
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        assert result.evidence_count == 3
        assert len(target.evidence) == 3

    async def test_a_broken_collector_does_not_end_the_run(self) -> None:
        """One broken adapter costs its own results and nothing else."""
        registry = CollectorRegistry()
        registry.register(RecordingCollector(fail=True))
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        assert result.stop_reason is StopReason.COMPLETED
        assert result.failures

    async def test_a_failure_is_recorded_rather_than_swallowed(self) -> None:
        """A source going missing otherwise looks like a source with nothing."""
        registry = CollectorRegistry()
        registry.register(RecordingCollector(fail=True))
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        assert any("collector broke" in failure for failure in result.failures)

    async def test_no_collectors_is_reported_as_a_configuration_gap(self) -> None:
        """Not as an absence of results, which is what it looks like."""
        target = investigation()

        result = await InvestigationOrchestrator(context_for(target)).run(target)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        assert discovery.was_skipped
        assert "configuration gap" in " ".join(discovery.notes)


class TestBudget:
    async def test_an_exhausted_budget_stops_the_run(self) -> None:
        budget = BudgetEngine(BudgetLimits(max_searches=1))
        budget.record(Resource.SEARCH, 1)
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, budget=budget)
        ).run(target)

        assert result.stop_reason is StopReason.BUDGET_EXHAUSTED

    async def test_an_exhausted_run_lands_in_budget_exhausted(self) -> None:
        budget = BudgetEngine(BudgetLimits(max_searches=1))
        budget.record(Resource.SEARCH, 1)
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, budget=budget)
        ).run(target)

        assert result.final_status is InvestigationStatus.BUDGET_EXHAUSTED

    async def test_an_exhausted_run_is_truncated_not_failed(self) -> None:
        """Its findings are real; they are just incomplete."""
        budget = BudgetEngine(BudgetLimits(max_searches=1))
        budget.record(Resource.SEARCH, 1)
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, budget=budget)
        ).run(target)

        assert result.was_truncated is True
        assert result.stop_reason is not StopReason.FAILED

    async def test_free_phases_still_run_on_an_exhausted_budget(self) -> None:
        """Local analysis over work already paid for costs nothing, and
        refusing it would throw that work away."""
        budget = BudgetEngine(BudgetLimits(max_searches=1))
        budget.record(Resource.SEARCH, 1)
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, budget=budget)
        ).run(target)

        assert result.reached(Phase.SEED_RESOLUTION)
        assert result.reached(Phase.IDENTITY_RESOLUTION)

    async def test_a_run_reports_what_it_spent(self) -> None:
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        assert result.budget is not None


class TestStateMachine:
    async def test_state_moves_only_through_the_service(self) -> None:
        """So an illegal sequence is refused here as it would be from the CLI."""
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        moves = [item.to_status for item in target.history]
        assert InvestigationStatus.IDENTITY_CONFIRMED in moves
        assert result.final_status is InvestigationStatus.COMPLETED

    async def test_the_history_records_every_move(self) -> None:
        target = investigation()
        await InvestigationOrchestrator(context_for(target)).run(target)

        assert all(item.reason for item in target.history)

    async def test_a_finished_investigation_reports_having_nothing_to_do(
        self,
    ) -> None:
        """Not a failure (§44).

        This used to report FAILED, because the pipeline restarted from the top
        and the state machine refused to move a completed investigation back to
        seed resolution. Re-running something already finished is an ordinary
        thing for an operator to do, and the answer is "it is finished" — a
        failure here also meant a partially run investigation could not be
        continued at all, which was the real cost.
        """
        target = investigation()
        target.status = InvestigationStatus.COMPLETED

        result = await InvestigationOrchestrator(context_for(target)).run(target)

        assert result.stop_reason is StopReason.NOTHING_LEFT
        assert result.phases == []
        # Still says why, so the outcome is legible rather than merely quiet.
        assert result.error


class TestPhaseFailure:
    async def test_a_phase_raising_is_recorded_not_propagated(self) -> None:
        """A caller forced to catch exceptions for ordinary outcomes will
        catch real errors with them."""

        class Exploding(InvestigationOrchestrator):
            async def _correlation(self, investigation, budget):  # type: ignore[no-untyped-def]
                raise RuntimeError("phase broke")

        target = investigation()
        result = await Exploding(context_for(target)).run(target)

        assert result.stop_reason is StopReason.FAILED
        assert "phase broke" in result.error

    async def test_a_failed_run_lands_in_failed(self) -> None:
        class Exploding(InvestigationOrchestrator):
            async def _correlation(self, investigation, budget):  # type: ignore[no-untyped-def]
                raise RuntimeError("phase broke")

        target = investigation()
        result = await Exploding(context_for(target)).run(target)

        assert result.final_status is InvestigationStatus.FAILED


class TestReporting:
    async def test_a_phase_describes_what_it_did(self) -> None:
        registry = CollectorRegistry()
        registry.register(RecordingCollector(evidence_count=2))
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        assert "2 evidence" in discovery.describe()

    async def test_an_analytic_phase_reads_as_done_not_empty(self) -> None:
        """Analysis adds no entities by design. Reporting that as 'nothing
        new' reads as a failure, and an operator who believes the analysis
        did not run will mistrust the conflicts it actually produced."""
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        analysis = result.phase(Phase.ANALYSIS)
        assert analysis is not None
        assert analysis.describe().endswith("done")

    async def test_a_collecting_phase_that_found_nothing_says_so(self) -> None:
        """Discovery adding nothing *is* a result about the collection."""
        registry = CollectorRegistry()
        registry.register(RecordingCollector(evidence_count=0))
        target = investigation()

        result = await InvestigationOrchestrator(
            context_for(target, collectors=registry)
        ).run(target)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        assert discovery.describe().endswith("nothing new")

    async def test_a_skipped_phase_says_why(self) -> None:
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        assert "skipped" in discovery.describe()

    async def test_analysis_reports_what_it_found(self) -> None:
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        analysis = result.phase(Phase.ANALYSIS)
        assert analysis is not None
        assert any("contradiction" in note for note in analysis.notes)

    async def test_verification_reports_coverage(self) -> None:
        target = investigation()
        result = await InvestigationOrchestrator(context_for(target)).run(target)

        verification = result.phase(Phase.VERIFICATION)
        assert verification is not None
        assert any("coverage" in note for note in verification.notes)


class TestSubject:
    async def test_the_subject_comes_from_the_name_seed(self) -> None:
        assert subject_of(investigation()) == "Erkan Şahin"

    async def test_no_name_seed_yields_no_subject(self) -> None:
        """Searching for whatever the operator called the case helps nobody."""
        target = investigation(
            seeds=[Seed(id="s1", seed_type=SeedType.USERNAME, value="erkanx99")]
        )

        assert subject_of(target) == ""
