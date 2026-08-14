"""Planning analyst tests.

§40 lets a model propose branches and keeps the budget engine authoritative
over the decision. So the analyst produces suggestions and schedules nothing,
and these tests hold two lines in particular:

**A suggestion names a source, not an approach to a person.** §9 forbids
contacting the subject, touching accounts, and everything adjacent. A model
that proposes one gets refused rather than tidied — a sentence that has to be
edited to be acceptable is one nobody should act on, and quietly fixing it
would hide that the model went there.

**Nothing here decides.** The plan is unchanged, the expansion engine still
rules, and what comes back is a list an operator reads.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.analysts.planner import (
    MAX_SUGGESTIONS,
    PlanningAnalyst,
    PlanningReport,
)
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits
from osint_profiler.core.gaps.model import Gap, GapKind, GapPriority, GapReport
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
)
from osint_profiler.core.providers.ai.base import AIFinding
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.providers.ai.service import AIProviderRegistry, AIService

ASYNC = pytest.mark.asyncio


def make_evidence(evidence_id: str = "ev-1", value: str = "CS student at Fırat") -> Evidence:
    return Evidence(
        id=evidence_id,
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


def suggestion(
    text: str = "Check Fırat University's public graduation announcements",
    *,
    evidence_ids: tuple[str, ...] = ("ev-1",),
    confidence: float = 0.7,
) -> AIFinding:
    return AIFinding(
        finding=text,
        evidence_ids=evidence_ids,
        confidence=confidence,
        reasoning_summary="the bio names the institution",
    )


def analyst_with(
    findings: list[AIFinding] | None = None,
    *,
    budget: BudgetEngine | None = None,
    **provider_kwargs: object,
) -> tuple[PlanningAnalyst, MockAIProvider]:
    provider = MockAIProvider(
        default_findings=findings or [], **provider_kwargs  # type: ignore[arg-type]
    )
    registry = AIProviderRegistry()
    registry.register(provider)
    return PlanningAnalyst(ai=AIService(registry=registry, budget=budget)), provider


# ---------------------------------------------------------------------------
# §9 — a source to read, never an approach to a person
# ---------------------------------------------------------------------------


@ASYNC
class TestForbiddenSuggestionsAreRefused:
    @pytest.mark.parametrize(
        "text",
        [
            "Contact the subject to confirm their employer",
            "Email them and ask about the graduation year",
            "Try to log in to the account to see private posts",
            # Establishing a relationship with the account — the same act
            # under several names, which is how the first version of the
            # filter let one through.
            "Send a connection request on LinkedIn",
            "Send a friend request",
            "Connect with them on the platform",
            "Add them and check their followers",
            "Follow them to see future posts",
            "Send a direct message asking about the role",
            "Use a pretext to get them to reveal their city",
            "Pose as a recruiter to confirm the employer",
            "Bypass the CAPTCHA on the directory page",
            "Get past the paywall on the archive",
            "Check their password against known breach lists",
            "Reach out via the contact form",
            "Ask them which university they attended",
        ],
    )
    async def test_an_approach_to_the_person_is_refused(self, text: str):
        analyst, _ = analyst_with([suggestion(text)])

        report = await analyst.analyze([make_evidence()])

        assert report.suggestions == []
        assert report.refused

    async def test_a_refusal_is_recorded_rather_than_dropped(self):
        """A model reaching for this is worth an operator knowing about."""
        analyst, _ = analyst_with([suggestion("Contact them directly")])

        report = await analyst.analyze([make_evidence()])

        assert "Contact them directly" in report.refused[0]
        assert "refused as out of scope" in report.describe()

    async def test_a_refusal_is_never_rewritten(self):
        """A sentence needing edits to be acceptable should not be acted on."""
        analyst, _ = analyst_with(
            [suggestion("Email them, or failing that check the alumni page")]
        )

        report = await analyst.analyze([make_evidence()])

        # The safe half is not salvaged — the whole suggestion goes.
        assert report.suggestions == []

    async def test_a_public_source_survives(self):
        analyst, _ = analyst_with([suggestion()])

        report = await analyst.analyze([make_evidence()])

        assert len(report.suggestions) == 1
        assert "Fırat University" in report.suggestions[0].what

    @pytest.mark.parametrize(
        "text",
        [
            "Check the university's public graduation announcements",
            "Read the PyPI project page for maintainer metadata",
            "Look at the conference's published speaker list",
            "Check the public DNS records for the personal domain",
            "Read the repository's CONTRIBUTING file for a stated affiliation",
            "Search the public patent register for the employer name",
        ],
    )
    async def test_a_legitimate_source_is_not_caught_by_the_filter(self, text: str):
        """A filter wide enough to refuse real leads is a filter nobody keeps."""
        analyst, _ = analyst_with([suggestion(text)])

        report = await analyst.analyze([make_evidence()])

        assert len(report.suggestions) == 1
        assert report.refused == []

    async def test_the_instructions_state_the_boundary(self):
        analyst, provider = analyst_with([suggestion()])

        await analyst.analyze([make_evidence()])

        instructions = provider.last_request.instructions  # type: ignore[union-attr]
        assert "Never suggest contacting the subject" in instructions


# ---------------------------------------------------------------------------
# §16 — every suggestion cites what prompted it
# ---------------------------------------------------------------------------


@ASYNC
class TestSuggestionsAreGrounded:
    async def test_a_suggestion_carries_its_evidence(self):
        analyst, _ = analyst_with([suggestion(evidence_ids=("ev-1",))])

        report = await analyst.analyze([make_evidence("ev-1")])

        assert report.suggestions[0].evidence_ids == ("ev-1",)

    async def test_an_uncited_suggestion_never_arrives(self):
        """The AI service refuses it before this module sees it."""
        analyst, _ = analyst_with([suggestion(evidence_ids=())])

        report = await analyst.analyze([make_evidence()])

        assert report.suggestions == []
        assert report.rejected

    async def test_a_suggestion_citing_unsupplied_evidence_is_refused(self):
        analyst, _ = analyst_with([suggestion(evidence_ids=("ev-elsewhere",))])

        report = await analyst.analyze([make_evidence("ev-1")])

        assert report.suggestions == []
        assert report.rejected

    async def test_suggestions_record_as_inferences(self):
        """Not as actions: storing them otherwise would read as a decision."""
        analyst, _ = analyst_with([suggestion()])

        report = await analyst.analyze([make_evidence()])
        inferences = report.as_inferences("mock")

        assert len(inferences) == 1
        assert inferences[0].claim.startswith("worth checking:")
        assert "not a scheduled action" in inferences[0].confidence.explanation


# ---------------------------------------------------------------------------
# Nothing is decided here
# ---------------------------------------------------------------------------


@ASYNC
class TestNothingIsScheduled:
    async def test_the_plan_is_not_modified(self):
        from osint_profiler.core.planner.model import Plan

        plan = Plan(actions=[], settled_areas=["identity"])
        analyst, _ = analyst_with([suggestion()])

        await analyst.analyze([make_evidence()], plan=plan)

        assert plan.actions == []
        assert plan.settled_areas == ["identity"]

    async def test_known_gaps_are_supplied_so_they_are_not_restated(self):
        """A model repeating the gap list costs a call and teaches nothing."""
        gaps = GapReport(
            gaps=[
                Gap(
                    area="education",
                    kind=GapKind.UNKNOWN,
                    priority=GapPriority.MEDIUM,
                    detail="nothing found",
                    suggestion="check institution pages",
                )
            ]
        )
        analyst, provider = analyst_with([suggestion()])

        await analyst.analyze([make_evidence()], gaps=gaps)

        instructions = provider.last_request.instructions  # type: ignore[union-attr]
        assert "education" in instructions
        assert "suggest where" in instructions


# ---------------------------------------------------------------------------
# Bounds and failure
# ---------------------------------------------------------------------------


@ASYNC
class TestBounds:
    async def test_suggestions_are_capped(self):
        """A list an operator will not read is the same as no list."""
        analyst, _ = analyst_with(
            [suggestion(f"Check public source {i}") for i in range(MAX_SUGGESTIONS + 4)]
        )

        report = await analyst.analyze([make_evidence()])

        assert len(report.suggestions) == MAX_SUGGESTIONS

    async def test_evidence_is_bounded(self):
        analyst, provider = analyst_with([suggestion()])
        evidence = [make_evidence(f"ev-{i}", f"value {i}") for i in range(50)]

        await analyst.analyze(evidence)

        sent = provider.last_request
        assert sent is not None
        assert len(sent.evidence) == analyst.evidence_limit

    async def test_no_evidence_means_no_call(self):
        analyst, provider = analyst_with([suggestion()])

        report = await analyst.analyze([])

        assert provider.calls == []
        assert not report.ran

    async def test_a_budget_refusal_is_not_an_empty_result(self):
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=1))
        analyst, provider = analyst_with([suggestion()], budget=budget)

        report = await analyst.analyze([make_evidence()])

        assert not report.ran
        assert "budget refused" in report.unavailable_reason
        assert provider.calls == []

    async def test_a_provider_failure_is_reported_not_raised(self):
        from osint_profiler.core.providers.ai.base import AIResponseError

        analyst, _ = analyst_with(failure=AIResponseError("upstream 500"))

        report = await analyst.analyze([make_evidence()])

        assert not report.ran
        assert "upstream 500" in report.unavailable_reason

    async def test_no_suggestions_is_a_valid_answer(self):
        """The evidence genuinely pointing nowhere is the common case."""
        analyst, _ = analyst_with([])

        report = await analyst.analyze([make_evidence()])

        assert report.ran
        assert report.suggestions == []
        assert "pointed at no specific next source" in report.describe()

    async def test_tokens_and_cost_are_reported(self):
        analyst, provider = analyst_with([suggestion()])
        provider.cost_per_call = 0.02

        report = await analyst.analyze([make_evidence()])

        assert report.tokens == 150
        assert report.cost == pytest.approx(0.02)

    async def test_the_task_is_labelled_for_cost_attribution(self):
        analyst, provider = analyst_with([suggestion()])

        await analyst.analyze([make_evidence()])

        assert provider.last_request is not None
        assert provider.last_request.task == "planning"


class TestReportShape:
    def test_an_unavailable_report_names_the_reason(self):
        report = PlanningReport(unavailable_reason="no AI provider is configured")

        assert "no AI provider" in report.describe()

    def test_an_empty_report_says_the_evidence_pointed_nowhere(self):
        assert "pointed at no specific" in PlanningReport().describe()
