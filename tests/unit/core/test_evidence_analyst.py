"""Evidence analyst tests.

§37 lets a model classify, summarize and correlate what was collected. §16
says it may not invent evidence. These tests hold the analyst to both, plus
the thing that makes the first one honest in practice:

**Selection is part of the finding.** A run producing four hundred
observations sends forty, and which forty decides what the model can conclude.
So the ranking is deterministic and the omission is reported — a report that
hides how much was left out invites the reader to over-read it.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.analysts.evidence import (
    DEFAULT_EVIDENCE_LIMIT,
    AnalysisReport,
    EvidenceAnalyst,
)
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
)
from osint_profiler.core.providers.ai.base import (
    MAX_EVIDENCE_ITEMS,
    AIFinding,
    FindingType,
)
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.providers.ai.service import AIProviderRegistry, AIService

ASYNC = pytest.mark.asyncio


def make_evidence(
    evidence_id: str = "ev-1",
    value: str = "a public claim",
    *,
    reliability: SourceReliability = SourceReliability.MEDIUM,
    confidence: float = 0.5,
) -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="web",
        source_url="https://example.test/page",
        collector="website",
        content_hash="a" * 64,
        data_type=EvidenceType.OBSERVATION,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=confidence, explanation="observed"),
        source_reliability=reliability,
    )


def make_finding(
    text: str = "The subject publishes under one handle",
    *,
    evidence_ids: tuple[str, ...] = ("ev-1",),
    kind: FindingType = FindingType.INFERENCE,
    confidence: float = 0.75,
) -> AIFinding:
    return AIFinding(
        finding=text,
        evidence_ids=evidence_ids,
        confidence=confidence,
        finding_type=kind,
        reasoning_summary="two sources agree",
    )


def analyst_with(
    findings: list[AIFinding] | None = None,
    *,
    available: bool = True,
    budget: BudgetEngine | None = None,
    **provider_kwargs: object,
) -> tuple[EvidenceAnalyst, MockAIProvider]:
    provider = MockAIProvider(
        default_findings=findings or [],
        available=available,
        **provider_kwargs,  # type: ignore[arg-type]
    )
    registry = AIProviderRegistry()
    registry.register(provider)
    return EvidenceAnalyst(ai=AIService(registry=registry, budget=budget)), provider


# ---------------------------------------------------------------------------
# §16 — the analyst produces inferences, never evidence
# ---------------------------------------------------------------------------


@ASYNC
class TestOutputIsAlwaysAnInference:
    async def test_a_finding_becomes_a_cited_inference(self):
        analyst, _ = analyst_with([make_finding()])

        report = await analyst.analyze([make_evidence()])

        assert len(report.inferences) == 1
        assert report.inferences[0].evidence_ids == ["ev-1"]

    async def test_the_inference_names_what_produced_it(self):
        """A reader must be able to tell a collector from a model."""
        analyst, _ = analyst_with([make_finding()])

        report = await analyst.analyze([make_evidence()])

        assert report.inferences[0].produced_by == "mock"
        assert "mock" in report.inferences[0].confidence.explanation

    async def test_an_uncited_finding_never_reaches_an_inference(self):
        """The service refuses it; the analyst would be unable to build one."""
        analyst, _ = analyst_with([make_finding(evidence_ids=())])

        report = await analyst.analyze([make_evidence()])

        assert report.inferences == []
        assert report.rejected

    async def test_a_finding_citing_unsupplied_evidence_is_refused(self):
        analyst, _ = analyst_with([make_finding(evidence_ids=("ev-invented",))])

        report = await analyst.analyze([make_evidence()])

        assert report.inferences == []
        assert report.rejected

    async def test_the_analyst_never_writes_to_the_evidence_store(self):
        """The store is not even reachable from here — asserted on the input."""
        evidence = [make_evidence()]
        analyst, _ = analyst_with([make_finding()])

        await analyst.analyze(evidence)

        assert len(evidence) == 1  # nothing appended

    async def test_contradictions_are_carried_onto_the_inference(self):
        finding = AIFinding(
            finding="These disagree",
            evidence_ids=("ev-1",),
            confidence=0.6,
            finding_type=FindingType.CONTRADICTION,
            contradicts=("ev-2",),
        )
        analyst, _ = analyst_with([finding])

        report = await analyst.analyze([make_evidence("ev-1"), make_evidence("ev-2", "other")])

        assert report.inferences[0].contradictions == ["ev-2"]


@ASYNC
class TestObservationAndInferenceStayApart:
    """§37's distinction, and the one a reader most needs."""

    async def test_an_observation_is_marked_as_one(self):
        analyst, _ = analyst_with([make_finding(kind=FindingType.OBSERVATION)])

        report = await analyst.analyze([make_evidence()])

        assert len(report.observations) == 1

    async def test_an_inference_is_not_counted_as_an_observation(self):
        analyst, _ = analyst_with([make_finding(kind=FindingType.INFERENCE)])

        report = await analyst.analyze([make_evidence()])

        assert report.observations == []
        assert len(report.of_kind(FindingType.INFERENCE)) == 1

    async def test_gaps_are_separable(self):
        analyst, _ = analyst_with([make_finding(kind=FindingType.GAP)])

        report = await analyst.analyze([make_evidence()])

        assert len(report.of_kind(FindingType.GAP)) == 1

    async def test_the_kind_is_not_smuggled_into_the_summary(self):
        """Carried alongside, so nothing has to parse a text field for it."""
        analyst, _ = analyst_with([make_finding(kind=FindingType.OBSERVATION)])

        report = await analyst.analyze([make_evidence()])

        assert report.inferences[0].reasoning_summary == "two sources agree"


# ---------------------------------------------------------------------------
# Selection — which evidence the model gets to reason over
# ---------------------------------------------------------------------------


class TestSelection:
    def test_everything_fits_when_it_fits(self):
        analyst, _ = analyst_with()
        evidence = [make_evidence(f"ev-{i}", f"value {i}") for i in range(5)]

        assert len(analyst.select(evidence)) == 5

    def test_selection_is_bounded(self):
        analyst, _ = analyst_with()
        evidence = [
            make_evidence(f"ev-{i}", f"value {i}")
            for i in range(DEFAULT_EVIDENCE_LIMIT + 20)
        ]

        assert len(analyst.select(evidence)) == DEFAULT_EVIDENCE_LIMIT

    def test_the_interface_ceiling_is_never_exceeded(self):
        """A request over the limit is refused by AIRequest; never build one."""
        analyst, _ = analyst_with()
        analyst.evidence_limit = MAX_EVIDENCE_ITEMS + 50
        evidence = [
            make_evidence(f"ev-{i}", f"value {i}") for i in range(MAX_EVIDENCE_ITEMS + 60)
        ]

        assert len(analyst.select(evidence)) == MAX_EVIDENCE_ITEMS

    def test_reliable_sources_are_preferred(self):
        """An official record outranks a forum post for the same slot."""
        analyst, _ = analyst_with()
        analyst.evidence_limit = 2
        evidence = [
            make_evidence("low", "a", reliability=SourceReliability.LOW),
            make_evidence("high", "b", reliability=SourceReliability.HIGH),
            make_evidence("medium", "c", reliability=SourceReliability.MEDIUM),
        ]

        chosen = [item.id for item in analyst.select(evidence)]

        assert chosen == ["high", "medium"]

    def test_confidence_breaks_ties_within_a_tier(self):
        analyst, _ = analyst_with()
        analyst.evidence_limit = 1
        evidence = [
            make_evidence("weak", "a", confidence=0.2),
            make_evidence("strong", "b", confidence=0.9),
        ]

        assert analyst.select(evidence)[0].id == "strong"

    def test_duplicate_values_do_not_take_two_slots(self):
        """A near-duplicate adds nothing to reason over and costs a slot."""
        analyst, _ = analyst_with()
        evidence = [
            make_evidence("a", "github.com/erkanx99"),
            make_evidence("b", "GitHub.com/ErkanX99"),
            make_evidence("c", "a different claim"),
        ]

        chosen = [item.id for item in analyst.select(evidence)]

        assert len(chosen) == 2
        assert "c" in chosen

    def test_selection_is_deterministic(self):
        """An analyst that varied run to run could not be verified."""
        analyst, _ = analyst_with()
        analyst.evidence_limit = 3
        evidence = [make_evidence(f"ev-{i}", f"value {i}") for i in range(10)]

        assert analyst.select(evidence) == analyst.select(evidence)

    def test_ties_keep_collection_order(self):
        analyst, _ = analyst_with()
        analyst.evidence_limit = 2
        evidence = [make_evidence(f"ev-{i}", f"value {i}") for i in range(5)]

        assert [item.id for item in analyst.select(evidence)] == ["ev-0", "ev-1"]


@ASYNC
class TestSelectionIsReported:
    async def test_what_was_analyzed_is_counted(self):
        analyst, _ = analyst_with([make_finding()])

        report = await analyst.analyze([make_evidence("ev-1"), make_evidence("ev-2", "b")])

        assert report.analyzed == 2
        assert report.unanalyzed == 0

    async def test_what_was_left_out_is_counted(self):
        """A finding from a tenth of the evidence is a different claim."""
        analyst, _ = analyst_with([make_finding()])
        analyst.evidence_limit = 3
        evidence = [make_evidence(f"ev-{i}", f"value {i}") for i in range(10)]

        report = await analyst.analyze(evidence)

        assert report.analyzed == 3
        assert report.unanalyzed == 7

    async def test_the_description_names_the_omission(self):
        analyst, _ = analyst_with([make_finding()])
        analyst.evidence_limit = 2
        evidence = [make_evidence(f"ev-{i}", f"value {i}") for i in range(6)]

        report = await analyst.analyze(evidence)

        assert "not analyzed" in report.describe()

    async def test_only_the_selected_evidence_reaches_the_model(self):
        analyst, provider = analyst_with([])
        analyst.evidence_limit = 2
        evidence = [make_evidence(f"ev-{i}", f"value {i}") for i in range(6)]

        await analyst.analyze(evidence)

        assert provider.last_request is not None
        assert len(provider.last_request.evidence) == 2


# ---------------------------------------------------------------------------
# "Could not run" is not "found nothing"
# ---------------------------------------------------------------------------


@ASYNC
class TestUnavailability:
    async def test_no_provider_is_reported_as_such(self):
        analyst = EvidenceAnalyst(ai=AIService())

        report = await analyst.analyze([make_evidence()])

        assert not report.ran
        assert "no AI provider" in report.unavailable_reason

    async def test_no_evidence_is_reported_rather_than_analyzed(self):
        analyst, provider = analyst_with([make_finding()])

        report = await analyst.analyze([])

        assert not report.ran
        assert provider.calls == []

    async def test_a_budget_refusal_is_not_an_empty_result(self):
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=1))
        analyst, provider = analyst_with([make_finding()], budget=budget)

        report = await analyst.analyze([make_evidence()])

        assert not report.ran
        assert "budget refused" in report.unavailable_reason
        assert provider.calls == []

    async def test_a_provider_failure_is_reported_not_raised(self):
        from osint_profiler.core.providers.ai.base import AIResponseError

        analyst, _ = analyst_with(failure=AIResponseError("malformed JSON"))

        report = await analyst.analyze([make_evidence()])

        assert not report.ran
        assert "malformed JSON" in report.unavailable_reason

    async def test_a_model_that_found_nothing_still_ran(self):
        """The distinction the whole layer exists to preserve."""
        analyst, _ = analyst_with([])

        report = await analyst.analyze([make_evidence()])

        assert report.ran
        assert report.inferences == []

    async def test_a_call_that_produced_nothing_still_reports_its_cost(self):
        """Regression: AIResult defines __len__, so an empty result is falsy.

        Testing it for truth dropped the tokens a refused-everything call had
        already spent — a budget leak that only appears when a model returns
        nothing usable, which is exactly when nobody is looking.
        """
        analyst, provider = analyst_with([])
        provider.cost_per_call = 0.01

        report = await analyst.analyze([make_evidence()])

        assert report.tokens == 150
        assert report.cost == pytest.approx(0.01)

    async def test_rejections_survive_when_every_finding_is_refused(self):
        """The same falsy-result bug hid why nothing came back."""
        analyst, _ = analyst_with(
            [make_finding(evidence_ids=()), make_finding(evidence_ids=("nope",))]
        )

        report = await analyst.analyze([make_evidence()])

        assert report.inferences == []
        assert len(report.rejected) == 2

    async def test_an_empty_report_describes_itself(self):
        assert "no analysis" in AnalysisReport(
            unavailable_reason="no AI provider is configured"
        ).describe()


# ---------------------------------------------------------------------------
# Request shape and accounting
# ---------------------------------------------------------------------------


@ASYNC
class TestRequestAndAccounting:
    async def test_the_instructions_do_not_invite_speculation(self):
        analyst, provider = analyst_with([])

        await analyst.analyze([make_evidence()])

        assert provider.last_request is not None
        assert "Do not speculate" in provider.last_request.instructions

    async def test_the_task_is_labelled_for_cost_attribution(self):
        analyst, provider = analyst_with([])

        await analyst.analyze([make_evidence()])

        assert provider.last_request is not None
        assert provider.last_request.task == "evidence_analysis"

    async def test_tokens_and_cost_are_reported(self):
        analyst, provider = analyst_with([make_finding()])
        provider.cost_per_call = 0.02

        report = await analyst.analyze([make_evidence()])

        assert report.tokens == 150
        assert report.cost == pytest.approx(0.02)

    async def test_the_budget_records_what_the_analysis_spent(self):
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=100_000))
        analyst, _ = analyst_with([make_finding()], budget=budget)

        await analyst.analyze([make_evidence()])

        from osint_profiler.core.budget.model import Resource

        spent = {s.resource: s.used for s in budget.report().statuses}
        assert spent[Resource.AI_TOKENS] == 150
