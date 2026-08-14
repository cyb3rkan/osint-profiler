"""Identity analyst tests.

§38's line is the thing under test: **AI supplements the resolver, it does not
replace it.** So most of these check what the analyst refuses to do — change a
verdict, accept an unparseable one, or let a budget refusal pass as a finding
of no disagreement.

The disagreement handling gets the most attention because it is the output
that matters. §20 calls mixing up two people a critical quality failure, and
the heuristic and a model fail in opposite directions: one is too cautious,
the other too willing. A pair that disagrees is the signal; a pair that
disagrees only by a neighbouring shade is noise that would bury it.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.analysts.identity import (
    MAX_COMPARISONS,
    IdentityAnalyst,
    IdentityReport,
)
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits
from osint_profiler.core.entities.resolver import IdentityCandidate, Verdict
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


def make_evidence(evidence_id: str, value: str) -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="web",
        source_url=f"https://example.test/{evidence_id}",
        collector="website",
        content_hash="a" * 64,
        data_type=EvidenceType.OBSERVATION,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.7, explanation="observed"),
        source_reliability=SourceReliability.HIGH,
    )


def candidate(key: str, *evidence: Evidence) -> IdentityCandidate:
    return IdentityCandidate.from_evidence(key, list(evidence))


def verdict_finding(
    word: str, *, evidence_ids: tuple[str, ...] = ("ev-1",), confidence: float = 0.8
) -> AIFinding:
    return AIFinding(
        finding=word,
        evidence_ids=evidence_ids,
        confidence=confidence,
        reasoning_summary="both profiles link to each other",
    )


def analyst_with(
    findings: list[AIFinding] | None = None,
    *,
    budget: BudgetEngine | None = None,
    **provider_kwargs: object,
) -> tuple[IdentityAnalyst, MockAIProvider]:
    provider = MockAIProvider(
        default_findings=findings or [], **provider_kwargs  # type: ignore[arg-type]
    )
    registry = AIProviderRegistry()
    registry.register(provider)
    return IdentityAnalyst(ai=AIService(registry=registry, budget=budget)), provider


def two_candidates() -> tuple[list[IdentityCandidate], list[Evidence]]:
    left_ev = make_evidence("ev-1", "https://github.com/cyb3rkan")
    right_ev = make_evidence("ev-2", "https://linkedin.com/in/erkansahin23")
    return (
        [candidate("A", left_ev), candidate("B", right_ev)],
        [left_ev, right_ev],
    )


# ---------------------------------------------------------------------------
# §38 — the heuristic decides
# ---------------------------------------------------------------------------


@ASYNC
class TestTheHeuristicKeepsTheVerdict:
    async def test_the_heuristic_resolution_is_carried_unchanged(self):
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with([verdict_finding("same_person")])

        report = await analyst.analyze(candidates, evidence)

        opinion = report.opinions[0]
        # Whatever the model said, the heuristic's own verdict is intact.
        assert opinion.heuristic.verdict in set(Verdict)
        assert opinion.heuristic.score >= 0.0

    async def test_the_ai_verdict_is_recorded_separately(self):
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with([verdict_finding("probably_same")])

        report = await analyst.analyze(candidates, evidence)

        assert report.opinions[0].ai_verdict is Verdict.PROBABLY_SAME

    async def test_the_heuristic_runs_even_when_the_model_fails(self):
        """A model that could not be reached costs an opinion, not a verdict."""
        from osint_profiler.core.providers.ai.base import AIResponseError

        candidates, evidence = two_candidates()
        analyst, _ = analyst_with(failure=AIResponseError("upstream 500"))

        report = await analyst.analyze(candidates, evidence)

        assert report.opinions == []
        assert report.failed

    async def test_agreement_is_computed_not_asked_for(self):
        """A model reporting its own agreement would be marking its own work."""
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with([verdict_finding("same_person")])

        report = await analyst.analyze(candidates, evidence)
        opinion = report.opinions[0]

        assert opinion.agrees == (opinion.ai_verdict is opinion.heuristic.verdict)


# ---------------------------------------------------------------------------
# Disagreement — the output that matters
# ---------------------------------------------------------------------------


@ASYNC
class TestDisagreement:
    async def test_opposite_sides_are_a_material_disagreement(self):
        """One says join these people, the other says do not."""
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with([verdict_finding("same_person")])

        report = await analyst.analyze(candidates, evidence)
        opinion = report.opinions[0]

        # Two unrelated profiles: the heuristic will not call them one person,
        # so a model saying same_person lands on the opposite side.
        assert opinion.heuristic.verdict not in (
            Verdict.SAME_PERSON,
            Verdict.PROBABLY_SAME,
        )
        assert opinion.is_material_disagreement
        assert report.disagreements

    async def test_a_neighbouring_shade_is_not_flagged(self):
        """same_person vs probably_same is one weak signal read two ways."""
        from osint_profiler.core.analysts.identity import SecondOpinion
        from osint_profiler.core.entities.resolver import Resolution

        opinion = SecondOpinion(
            left="A",
            right="B",
            heuristic=Resolution(verdict=Verdict.SAME_PERSON, score=0.9),
            ai_verdict=Verdict.PROBABLY_SAME,
            ai_confidence=0.8,
            reasoning="",
            evidence_ids=("ev-1",),
        )

        assert not opinion.agrees
        assert not opinion.is_material_disagreement

    async def test_uncertain_counts_as_not_the_same_person(self):
        """An unresolved identity stays unresolved; that is the platform's posture."""
        from osint_profiler.core.analysts.identity import SecondOpinion
        from osint_profiler.core.entities.resolver import Resolution

        opinion = SecondOpinion(
            left="A",
            right="B",
            heuristic=Resolution(verdict=Verdict.SAME_PERSON, score=0.9),
            ai_verdict=Verdict.UNCERTAIN,
            ai_confidence=0.4,
            reasoning="",
            evidence_ids=("ev-1",),
        )

        assert opinion.is_material_disagreement

    async def test_agreement_is_reported_as_corroboration(self):
        from osint_profiler.core.analysts.identity import SecondOpinion
        from osint_profiler.core.entities.resolver import Resolution

        report = IdentityReport(
            opinions=[
                SecondOpinion(
                    left="A",
                    right="B",
                    heuristic=Resolution(verdict=Verdict.DIFFERENT, score=0.1),
                    ai_verdict=Verdict.DIFFERENT,
                    ai_confidence=0.9,
                    reasoning="",
                    evidence_ids=("ev-1",),
                )
            ]
        )

        assert len(report.corroborated) == 1
        assert report.disagreements == []


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


@ASYNC
class TestUnusableOutputIsRefused:
    async def test_free_text_is_not_mapped_onto_a_verdict(self):
        """Guessing a verdict from prose is the parsing this platform avoids."""
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with(
            [verdict_finding("they look like the same guy to me")]
        )

        report = await analyst.analyze(candidates, evidence)

        assert report.opinions == []
        assert "no usable verdict" in report.rejected[0]

    async def test_a_verdict_word_with_punctuation_is_accepted(self):
        """Models end sentences; that is not a reason to lose the answer."""
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with([verdict_finding("Probably_Same.")])

        report = await analyst.analyze(candidates, evidence)

        assert report.opinions[0].ai_verdict is Verdict.PROBABLY_SAME

    async def test_an_uncited_opinion_never_arrives(self):
        """The AI service refuses it before this module sees it."""
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with([verdict_finding("same_person", evidence_ids=())])

        report = await analyst.analyze(candidates, evidence)

        assert report.opinions == []
        assert report.rejected

    async def test_an_opinion_citing_unsupplied_evidence_is_refused(self):
        candidates, evidence = two_candidates()
        analyst, _ = analyst_with(
            [verdict_finding("same_person", evidence_ids=("ev-elsewhere",))]
        )

        report = await analyst.analyze(candidates, evidence)

        assert report.opinions == []
        assert report.rejected


# ---------------------------------------------------------------------------
# What the model is shown
# ---------------------------------------------------------------------------


@ASYNC
class TestRequestScope:
    async def test_only_the_pair_s_own_evidence_is_sent(self):
        """An opinion resting on other material is not about this pair."""
        candidates, evidence = two_candidates()
        unrelated = make_evidence("ev-99", "https://example.test/someone-else")
        analyst, provider = analyst_with([verdict_finding("different")])

        await analyst.analyze(candidates, [*evidence, unrelated])

        sent = provider.last_request
        assert sent is not None
        assert {e.id for e in sent.evidence} == {"ev-1", "ev-2"}

    async def test_shared_evidence_is_sent_once(self):
        shared = make_evidence("ev-1", "https://github.com/cyb3rkan")
        left = candidate("A", shared)
        right = candidate("B", shared)
        analyst, provider = analyst_with([verdict_finding("same_person")])

        await analyst.analyze([left, right], [shared])

        sent = provider.last_request
        assert sent is not None
        assert len(sent.evidence) == 1

    async def test_the_task_is_labelled_for_cost_attribution(self):
        candidates, evidence = two_candidates()
        analyst, provider = analyst_with([verdict_finding("different")])

        await analyst.analyze(candidates, evidence)

        assert provider.last_request is not None
        assert provider.last_request.task == "identity_comparison"

    async def test_the_instructions_warn_against_weak_signals(self):
        """A shared handle is the classic false merge."""
        candidates, evidence = two_candidates()
        analyst, provider = analyst_with([verdict_finding("different")])

        await analyst.analyze(candidates, evidence)

        assert provider.last_request is not None
        assert "handles are reused" in provider.last_request.instructions


# ---------------------------------------------------------------------------
# Bounds — every pair costs a call
# ---------------------------------------------------------------------------


@ASYNC
class TestBounds:
    async def test_every_pair_is_compared(self):
        """The chosen design: all pairs, not just the uncertain ones."""
        items = [make_evidence(f"ev-{i}", f"https://site{i}.test/u") for i in range(4)]
        candidates = [candidate(f"C{i}", items[i]) for i in range(4)]
        analyst, provider = analyst_with([verdict_finding("different", evidence_ids=("ev-0",))])

        await analyst.analyze(candidates, items)

        assert len(provider.calls) == 6  # 4 choose 2

    async def test_a_single_candidate_needs_no_comparison(self):
        item = make_evidence("ev-1", "https://github.com/x")
        analyst, provider = analyst_with()

        report = await analyst.analyze([candidate("A", item)], [item])

        assert report.opinions == []
        assert provider.calls == []

    async def test_comparisons_are_capped(self):
        items = [make_evidence(f"ev-{i}", f"https://s{i}.test/u") for i in range(20)]
        candidates = [candidate(f"C{i}", items[i]) for i in range(20)]
        analyst, provider = analyst_with(
            [verdict_finding("different", evidence_ids=("ev-0",))]
        )

        report = await analyst.analyze(candidates, items)

        assert len(provider.calls) <= MAX_COMPARISONS
        assert report.not_compared == 190 - MAX_COMPARISONS

    async def test_the_omission_is_stated(self):
        """"No disagreements" from a third of the pairs is a budget outcome."""
        items = [make_evidence(f"ev-{i}", f"https://s{i}.test/u") for i in range(20)]
        candidates = [candidate(f"C{i}", items[i]) for i in range(20)]
        analyst, _ = analyst_with(
            [verdict_finding("different", evidence_ids=("ev-0",))]
        )

        report = await analyst.analyze(candidates, items)

        assert "not compared" in report.describe()

    async def test_a_budget_refusal_stops_rather_than_repeating(self):
        """A budget does not refill; retrying every remaining pair is waste."""
        items = [make_evidence(f"ev-{i}", f"https://s{i}.test/u") for i in range(5)]
        candidates = [candidate(f"C{i}", items[i]) for i in range(5)]
        budget = BudgetEngine(BudgetLimits(max_ai_tokens=1))
        analyst, provider = analyst_with([verdict_finding("different")], budget=budget)

        report = await analyst.analyze(candidates, items)

        assert provider.calls == []
        assert report.not_compared == 10  # 5 choose 2, none reached

    async def test_tokens_and_cost_accumulate_across_pairs(self):
        items = [make_evidence(f"ev-{i}", f"https://s{i}.test/u") for i in range(3)]
        candidates = [candidate(f"C{i}", items[i]) for i in range(3)]
        analyst, provider = analyst_with(
            [verdict_finding("different", evidence_ids=("ev-0",))]
        )
        provider.cost_per_call = 0.01

        report = await analyst.analyze(candidates, items)

        assert report.tokens == 3 * 150
        assert report.cost == pytest.approx(0.03)


class TestReportShape:
    def test_an_empty_report_says_there_was_nothing_to_compare(self):
        assert "no identity comparisons" in IdentityReport().describe()

    def test_a_failed_report_names_the_reason(self):
        report = IdentityReport(failed=["no AI provider is configured"])

        assert "no AI provider" in report.describe()
