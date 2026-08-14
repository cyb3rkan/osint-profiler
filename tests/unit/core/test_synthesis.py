"""Tests for the analyst synthesis (§42)."""

from __future__ import annotations

import pytest

from osint_profiler.core.analysts.critic import Critic, CriticReport, Critique, Defect
from osint_profiler.core.analysts.evidence import (
    AnalysisReport,
    AnalyzedFinding,
    FindingType,
)
from osint_profiler.core.analysts.identity import IdentityReport, SecondOpinion
from osint_profiler.core.analysts.planner import PlanningReport, Suggestion
from osint_profiler.core.analysts.synthesis import synthesise
from osint_profiler.core.analysts.timeline import (
    TemporalReading,
    TimelineAnalysisReport,
)
from osint_profiler.core.contradiction.model import (
    Claim,
    Conflict,
    ConflictKind,
    Severity,
)
from osint_profiler.core.entities.resolver import Resolution, Verdict
from osint_profiler.core.models import Confidence, Inference


def make_inference(
    *,
    id: str = "inf-1",
    claim: str = "works at ACME",
    evidence_ids: list[str] | None = None,
    score: float = 0.5,
    reasoning: str = "the profile page names the employer",
) -> Inference:
    return Inference(
        id=id,
        claim=claim,
        confidence=Confidence(score=score, explanation="from one source"),
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
        produced_by="ai",
        reasoning_summary=reasoning,
    )


def make_finding(inference: Inference) -> AnalyzedFinding:
    return AnalyzedFinding(inference=inference, kind=FindingType.INFERENCE)


def make_reading(inference: Inference) -> TemporalReading:
    return TemporalReading(
        conflict=Conflict(
            attribute="employer",
            left=Claim(attribute="employer", value="ACME", evidence_ids=["ev-1"]),
            right=Claim(attribute="employer", value="Globex", evidence_ids=["ev-2"]),
            kind=ConflictKind.UNRESOLVED,
            severity=Severity.LOW,
            explanation="neither claim carries a date",
        ),
        clues=(inference,),
    )


class TestEmptySynthesis:
    """A run with no analysts configured still synthesises."""

    def test_no_reports_produces_an_empty_synthesis(self) -> None:
        synthesis = synthesise()

        assert synthesis.claims == []
        assert synthesis.tokens == 0
        assert synthesis.cost == 0.0
        assert synthesis.describe() == "no analysis was produced"

    def test_absent_analysts_are_recorded_not_inferred(self) -> None:
        """§16 in spirit: a run without a model must not read like a clean one."""
        synthesis = synthesise(
            evidence=AnalysisReport(unavailable_reason="no provider configured"),
            planning=PlanningReport(unavailable_reason="no provider configured"),
        )

        assert synthesis.unavailable == [
            "evidence analysis: no provider configured",
            "planning: no provider configured",
        ]
        # Not "no analysis was produced": that reads like a model looked and
        # found nothing, which is the §16 confusion the platform exists to
        # avoid. The line has to say the analysis did not run.
        line = synthesis.describe()
        assert "no analysis ran" in line
        assert "2 analyst(s) unavailable" in line

    def test_a_thin_run_still_names_the_missing_analysts(self) -> None:
        """A claim was produced, but the reader must still see what was absent."""
        synthesis = synthesise(
            evidence=AnalysisReport(findings=[make_finding(make_inference())]),
            planning=PlanningReport(unavailable_reason="no provider configured"),
        )

        line = synthesis.describe()
        assert "1 claim(s)" in line
        assert "1 analyst(s) unavailable" in line


class TestJoiningClaims:
    def test_claims_carry_the_analyst_that_produced_them(self) -> None:
        evidence = AnalysisReport(findings=[make_finding(make_inference())], analyzed=1)
        timeline = TimelineAnalysisReport(
            readings=[make_reading(make_inference(id="inf-2", evidence_ids=["ev-9"]))]
        )

        synthesis = synthesise(evidence=evidence, timeline=timeline)

        assert [c.source for c in synthesis.claims] == ["evidence", "timeline"]

    def test_cost_and_tokens_sum_across_analysts(self) -> None:
        synthesis = synthesise(
            evidence=AnalysisReport(tokens=100, cost=0.01),
            identity=IdentityReport(tokens=50, cost=0.005),
            timeline=TimelineAnalysisReport(tokens=25, cost=0.002),
            planning=PlanningReport(tokens=10, cost=0.001),
            critic=CriticReport(tokens=5, cost=0.0005),
        )

        assert synthesis.tokens == 190
        assert synthesis.cost == pytest.approx(0.0185)


class TestCorroboration:
    """Agreement is computed from shared citations, not from similar wording."""

    def test_two_analysts_citing_the_same_evidence_corroborate(self) -> None:
        evidence = AnalysisReport(
            findings=[make_finding(make_inference(id="a", evidence_ids=["ev-1"]))]
        )
        timeline = TimelineAnalysisReport(
            readings=[make_reading(make_inference(id="b", evidence_ids=["ev-1"]))]
        )

        synthesis = synthesise(evidence=evidence, timeline=timeline)

        assert len(synthesis.corroborated) == 2
        by_id = {c.inference.id: c for c in synthesis.claims}
        assert by_id["a"].corroborated_by == ("b",)
        assert by_id["b"].corroborated_by == ("a",)

    def test_claims_on_different_evidence_do_not_corroborate(self) -> None:
        evidence = AnalysisReport(
            findings=[
                make_finding(make_inference(id="a", evidence_ids=["ev-1"])),
                make_finding(make_inference(id="b", evidence_ids=["ev-2"])),
            ]
        )

        synthesis = synthesise(evidence=evidence)

        assert synthesis.corroborated == []

    def test_identical_wording_on_different_evidence_is_not_corroboration(self) -> None:
        """Two sentences agreeing is not two readings resting on the same source."""
        evidence = AnalysisReport(
            findings=[
                make_finding(
                    make_inference(id="a", claim="works at ACME", evidence_ids=["ev-1"])
                ),
                make_finding(
                    make_inference(id="b", claim="works at ACME", evidence_ids=["ev-2"])
                ),
            ]
        )

        synthesis = synthesise(evidence=evidence)

        assert synthesis.corroborated == []

    def test_a_claim_never_corroborates_itself(self) -> None:
        evidence = AnalysisReport(
            findings=[
                make_finding(make_inference(id="a", evidence_ids=["ev-1", "ev-2"]))
            ]
        )

        synthesis = synthesise(evidence=evidence)

        assert synthesis.claims[0].corroborated_by == ()


class TestDefectJoining:
    def test_a_critic_finding_lands_on_the_claim_it_faults(self) -> None:
        inference = make_inference(id="inf-1")
        critic = CriticReport(
            critiques=[
                Critique(
                    inference_id="inf-1",
                    claim=inference.claim,
                    defect=Defect.OVERCONFIDENT,
                    detail="0.95 from one low-reliability source",
                )
            ],
            passed=0,
        )

        synthesis = synthesise(
            evidence=AnalysisReport(findings=[make_finding(inference)]),
            critic=critic,
        )

        assert len(synthesis.faulted) == 1
        assert synthesis.sound == []
        assert synthesis.faulted[0].defects[0].defect is Defect.OVERCONFIDENT

    def test_a_faulted_claim_is_marked_not_removed(self) -> None:
        """§37: a report that reads clean because problems were deleted is worse."""
        inference = make_inference(id="inf-1")
        critic = CriticReport(
            critiques=[
                Critique(
                    inference_id="inf-1",
                    claim=inference.claim,
                    defect=Defect.CIRCULAR,
                    detail="the reasoning restates the claim",
                )
            ]
        )

        synthesis = synthesise(
            evidence=AnalysisReport(findings=[make_finding(inference)]),
            critic=critic,
        )

        assert len(synthesis.claims) == 1
        assert synthesis.claims[0].inference is inference

    def test_a_claim_can_carry_several_defects(self) -> None:
        inference = make_inference(id="inf-1")
        critic = CriticReport(
            critiques=[
                Critique(
                    inference_id="inf-1",
                    claim=inference.claim,
                    defect=Defect.CIRCULAR,
                    detail="restates itself",
                ),
                Critique(
                    inference_id="inf-1",
                    claim=inference.claim,
                    defect=Defect.OVERCONFIDENT,
                    detail="too sure",
                ),
            ]
        )

        synthesis = synthesise(
            evidence=AnalysisReport(findings=[make_finding(inference)]),
            critic=critic,
        )

        assert len(synthesis.claims[0].defects) == 2

    def test_a_critique_with_no_matching_claim_is_not_invented_as_one(self) -> None:
        critic = CriticReport(
            critiques=[
                Critique(
                    inference_id="unknown",
                    claim="something",
                    defect=Defect.UNSUPPORTED,
                    detail="no",
                )
            ]
        )

        synthesis = synthesise(critic=critic)

        assert synthesis.claims == []


class TestCoverage:
    def test_a_complete_run_says_so(self) -> None:
        synthesis = synthesise(
            evidence=AnalysisReport(analyzed=10, unanalyzed=0),
            critic=CriticReport(passed=3, not_reviewed=0),
        )

        assert not synthesis.coverage.anything_skipped
        assert synthesis.coverage.describe() == "everything collected was analyzed"

    def test_each_analyst_contributes_without_clobbering_the_others(self) -> None:
        """The bug this guards: a later `_with_*` resetting an earlier one's counts."""
        synthesis = synthesise(
            evidence=AnalysisReport(analyzed=40, unanalyzed=360),
            identity=IdentityReport(not_compared=130),
            timeline=TimelineAnalysisReport(not_examined=7),
            critic=CriticReport(passed=2, not_reviewed=5),
        )

        coverage = synthesis.coverage
        assert coverage.evidence_analyzed == 40
        assert coverage.evidence_skipped == 360
        assert coverage.pairs_skipped == 130
        assert coverage.conflicts_skipped == 7
        assert coverage.claims_unreviewed == 5

    def test_a_thin_run_is_stated_in_the_summary_line(self) -> None:
        """A reader who sees only counts will take a thin analysis for a full one."""
        synthesis = synthesise(
            evidence=AnalysisReport(
                findings=[make_finding(make_inference())],
                analyzed=40,
                unanalyzed=360,
            )
        )

        line = synthesis.describe()
        assert "1 claim(s)" in line
        assert "360 observation(s)" in line

    def test_reviewed_count_includes_both_passed_and_faulted(self) -> None:
        critic = CriticReport(
            critiques=[
                Critique(
                    inference_id="x",
                    claim="c",
                    defect=Defect.THIN_IDENTITY,
                    detail="d",
                )
            ],
            passed=4,
        )

        synthesis = synthesise(critic=critic)

        assert synthesis.coverage.claims_reviewed == 5


class TestDisagreementsAndSources:
    def test_identity_disagreements_are_carried_not_turned_into_claims(self) -> None:
        """A disagreement is a question, not a conclusion about the subject."""
        report = IdentityReport(
            opinions=[
                SecondOpinion(
                    left="github:kan",
                    right="linkedin:kan",
                    heuristic=Resolution(verdict=Verdict.DIFFERENT, score=0.1),
                    ai_verdict=Verdict.SAME_PERSON,
                    ai_confidence=0.8,
                    reasoning="the display names match exactly",
                    evidence_ids=("ev-1",),
                )
            ]
        )

        synthesis = synthesise(identity=report)

        assert len(synthesis.disagreements) == 1
        assert synthesis.claims == []
        assert "identity disagreement(s)" in synthesis.describe()

    def test_planner_suggestions_appear_as_both_claims_and_next_sources(self) -> None:
        report = PlanningReport(
            suggestions=[
                Suggestion(
                    what="the conference speaker page",
                    reasoning="a talk is referenced in the bio",
                    confidence=0.6,
                    evidence_ids=("ev-1",),
                )
            ]
        )

        synthesis = synthesise(planning=report)

        assert len(synthesis.next_sources) == 1
        assert len(synthesis.claims) == 1
        assert synthesis.claims[0].source == "planner"

    def test_planner_inference_ids_are_stable_across_calls(self) -> None:
        """The join depends on it: the orchestrator records these, then joins by ID."""
        report = PlanningReport(
            suggestions=[
                Suggestion(
                    what="a page",
                    reasoning="because",
                    confidence=0.5,
                    evidence_ids=("ev-1",),
                )
            ]
        )

        first = [i.id for i in report.as_inferences()]
        second = [i.id for i in report.as_inferences()]

        assert first == second


class TestDescribe:
    def test_a_claim_line_names_its_defects_and_corroboration(self) -> None:
        inference = make_inference(id="a", evidence_ids=["ev-1"])
        other = make_inference(id="b", evidence_ids=["ev-1"])
        critic = CriticReport(
            critiques=[
                Critique(
                    inference_id="a",
                    claim=inference.claim,
                    defect=Defect.UNSUPPORTED,
                    detail="the evidence does not say this",
                )
            ]
        )

        synthesis = synthesise(
            evidence=AnalysisReport(
                findings=[make_finding(inference), make_finding(other)]
            ),
            critic=critic,
        )

        line = next(c for c in synthesis.claims if c.inference.id == "a").describe()
        assert "unsupported" in line
        assert "corroborated by 1" in line
        assert "works at ACME" in line

    def test_a_clean_claim_line_carries_no_marks(self) -> None:
        synthesis = synthesise(
            evidence=AnalysisReport(findings=[make_finding(make_inference())])
        )

        assert synthesis.claims[0].describe() == "(evidence) works at ACME"


class TestNoModelCall:
    """§42: synthesis must not add a model call to look multi-agent."""

    def test_synthesise_is_synchronous(self) -> None:
        import inspect

        assert not inspect.iscoroutinefunction(synthesise)

    def test_synthesise_costs_nothing_of_its_own(self) -> None:
        """Every token reported comes from an analyst; none is spent here."""
        synthesis = synthesise(
            evidence=AnalysisReport(
                findings=[make_finding(make_inference())], tokens=0, cost=0.0
            )
        )

        assert synthesis.tokens == 0
        assert synthesis.cost == 0.0
        assert len(synthesis.claims) == 1


@pytest.mark.asyncio
class TestCriticIntegration:
    """The synthesis joins real critic output, not just hand-built reports."""

    async def test_a_real_circular_claim_arrives_marked(self) -> None:
        from osint_profiler.core.models import (
            Evidence,
            EvidenceType,
            SourceReliability,
        )

        evidence = Evidence(
            id="ev-1",
            source_type="web",
            source_url="https://example.test/p",
            collector="website",
            content_hash="a" * 64,
            data_type=EvidenceType.OBSERVATION,
            raw_value="works at ACME",
            normalized_value="works at ACME",
            confidence=Confidence(score=0.7, explanation="observed"),
            source_reliability=SourceReliability.MEDIUM,
        )
        inference = make_inference(
            id="inf-1",
            claim="works at ACME",
            reasoning="works at ACME",
        )

        report = await Critic().review([inference], [evidence])
        synthesis = synthesise(
            evidence=AnalysisReport(findings=[make_finding(inference)]),
            critic=report,
        )

        assert len(synthesis.faulted) == 1
        assert synthesis.faulted[0].defects[0].defect is Defect.CIRCULAR
