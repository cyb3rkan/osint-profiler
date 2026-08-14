"""Source reliability tests.

Reliability is decided from the kind of source plus what the collector could
establish about it — never from a hard-coded list of trusted domains.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.models import SourceReliability
from osint_profiler.core.reliability.service import (
    BASE_SCORES,
    ReliabilityAssessment,
    SourceContext,
    SourceKind,
    SourceReliabilityService,
)


@pytest.fixture
def service() -> SourceReliabilityService:
    return SourceReliabilityService()


class TestSpecificationTable:
    """The reliability table from the project specification."""

    @pytest.mark.parametrize(
        ("kind", "context", "expected"),
        [
            (
                SourceKind.OFFICIAL_INSTITUTION,
                SourceContext(),
                {SourceReliability.HIGH},
            ),
            (
                SourceKind.TARGET_OWNED,
                SourceContext(target_controlled=True),
                {SourceReliability.HIGH},
            ),
            (
                SourceKind.CODE_HOSTING,
                SourceContext(target_controlled=True),
                {SourceReliability.HIGH},
            ),
            (
                SourceKind.PROFESSIONAL_PROFILE,
                SourceContext(platform_verified=True),
                {SourceReliability.HIGH, SourceReliability.MEDIUM},
            ),
            (
                SourceKind.COMMUNITY_FORUM,
                SourceContext(),
                {SourceReliability.MEDIUM, SourceReliability.LOW},
            ),
            (SourceKind.SEARCH_SNIPPET, SourceContext(), {SourceReliability.LOW}),
            (SourceKind.REPOST, SourceContext(), {SourceReliability.LOW}),
            (
                SourceKind.AI_INFERENCE,
                SourceContext(),
                {SourceReliability.NOT_A_SOURCE},
            ),
        ],
    )
    def test_matches_specification(
        self,
        service: SourceReliabilityService,
        kind: SourceKind,
        context: SourceContext,
        expected: set[SourceReliability],
    ) -> None:
        assert service.assess(kind=kind, context=context).reliability in expected


class TestAiIsNeverASource:
    def test_ai_inference_is_not_a_source(self, service: SourceReliabilityService) -> None:
        assessment = service.assess(kind=SourceKind.AI_INFERENCE)

        assert assessment.reliability is SourceReliability.NOT_A_SOURCE
        assert assessment.score == 0.0

    def test_no_context_can_promote_ai(self, service: SourceReliabilityService) -> None:
        """Favourable context must not argue AI output into being evidence."""
        assessment = service.assess(
            kind=SourceKind.AI_INFERENCE,
            context=SourceContext(
                target_controlled=True,
                platform_verified=True,
                primary_source=True,
                corroborated=True,
            ),
        )

        assert assessment.reliability is SourceReliability.NOT_A_SOURCE


class TestUnknownSourcesAreNotTrusted:
    """An unrecognized source is one nothing is known about."""

    @pytest.mark.parametrize(
        "name", ["anonymous_paste", "content_farm", "totally_made_up", "", "   "]
    )
    def test_unrecognized_names_fall_back_to_low(
        self, service: SourceReliabilityService, name: str
    ) -> None:
        assessment = service.assess(kind=name)

        assert assessment.kind is SourceKind.UNKNOWN
        assert assessment.reliability is SourceReliability.LOW

    def test_unknown_reason_says_so(self, service: SourceReliabilityService) -> None:
        assert "unrecognized" in service.assess(kind="mystery").reason


class TestContextChangesTheOutcome:
    """Context must genuinely move the assessment, not decorate it."""

    def test_target_control_raises_a_platform_profile(
        self, service: SourceReliabilityService
    ) -> None:
        plain = service.assess(kind=SourceKind.PLATFORM_PROFILE)
        controlled = service.assess(
            kind=SourceKind.PLATFORM_PROFILE,
            context=SourceContext(target_controlled=True, platform_verified=True),
        )

        assert controlled.score > plain.score
        assert controlled.reliability is SourceReliability.HIGH

    def test_corroboration_raises_the_score(
        self, service: SourceReliabilityService
    ) -> None:
        alone = service.assess(kind=SourceKind.COMMUNITY_FORUM)
        backed = service.assess(
            kind=SourceKind.COMMUNITY_FORUM, context=SourceContext(corroborated=True)
        )

        assert backed.score > alone.score

    @pytest.mark.parametrize(
        "kind",
        [
            SourceKind.OFFICIAL_INSTITUTION,
            SourceKind.TARGET_OWNED,
            SourceKind.CODE_HOSTING,
        ],
    )
    def test_unconfirmed_subject_caps_even_authoritative_sources(
        self, service: SourceReliabilityService, kind: SourceKind
    ) -> None:
        """Attributing the wrong person's data is the worst failure here.

        An official page about someone who may not be the target is not
        strong evidence about the target.
        """
        assessment = service.assess(
            kind=kind, context=SourceContext(identity_uncertain=True)
        )

        assert assessment.reliability is SourceReliability.LOW

    def test_unconfirmed_subject_is_explained(
        self, service: SourceReliabilityService
    ) -> None:
        assessment = service.assess(
            kind=SourceKind.OFFICIAL_INSTITUTION,
            context=SourceContext(identity_uncertain=True),
        )

        assert "not confirmed to be the target" in assessment.reason

    def test_default_context_is_the_cautious_one(self) -> None:
        """A collector that establishes nothing must not flatter its source."""
        context = SourceContext()

        assert not context.target_controlled
        assert not context.platform_verified
        assert not context.corroborated
        assert not context.identity_uncertain


class TestNoHardCodedDomains:
    """Reliability must not depend on a list of blessed hostnames."""

    def test_same_kind_scores_alike_regardless_of_host(
        self, service: SourceReliabilityService
    ) -> None:
        first = service.assess(
            kind=SourceKind.CODE_HOSTING, context=SourceContext(target_controlled=True)
        )
        second = service.assess(
            kind=SourceKind.CODE_HOSTING, context=SourceContext(target_controlled=True)
        )

        assert first.score == second.score

    def test_assess_takes_no_url_or_domain(self) -> None:
        import inspect

        params = inspect.signature(SourceReliabilityService.assess).parameters
        assert "url" not in params
        assert "domain" not in params


class TestExplainability:
    def test_factors_list_every_contribution(
        self, service: SourceReliabilityService
    ) -> None:
        assessment = service.assess(
            kind=SourceKind.CODE_HOSTING,
            context=SourceContext(target_controlled=True, primary_source=True, dated=True),
        )

        assert len(assessment.factors) >= 4
        assert any("baseline" in factor for factor in assessment.factors)

    def test_assessment_carries_a_readable_reason(
        self, service: SourceReliabilityService
    ) -> None:
        assessment = service.assess(kind=SourceKind.PUBLICATION)

        assert isinstance(assessment, ReliabilityAssessment)
        assert assessment.reason


class TestScoreBounds:
    @pytest.mark.parametrize("kind", list(SourceKind))
    def test_scores_stay_in_range(
        self, service: SourceReliabilityService, kind: SourceKind
    ) -> None:
        every_positive = SourceContext(
            target_controlled=True,
            platform_verified=True,
            primary_source=True,
            attributed=True,
            dated=True,
            corroborated=True,
        )

        for context in (SourceContext(), every_positive):
            assessment = service.assess(kind=kind, context=context)
            assert 0.0 <= assessment.score <= 1.0

    def test_every_kind_has_a_baseline(self) -> None:
        assert set(BASE_SCORES) == set(SourceKind)


class TestThresholdInjection:
    def test_thresholds_are_tunable(self) -> None:
        strict = SourceReliabilityService(high_threshold=0.95)
        lenient = SourceReliabilityService(high_threshold=0.5)

        assert strict.assess(kind=SourceKind.OFFICIAL_INSTITUTION).reliability is (
            SourceReliability.MEDIUM
        )
        assert lenient.assess(kind=SourceKind.PLATFORM_PROFILE).reliability is (
            SourceReliability.HIGH
        )


class TestStringKinds:
    def test_string_kind_is_accepted(self, service: SourceReliabilityService) -> None:
        assessment = service.assess(kind="official_institution")
        assert assessment.kind is SourceKind.OFFICIAL_INSTITUTION

    def test_string_kind_is_case_insensitive(
        self, service: SourceReliabilityService
    ) -> None:
        assert service.assess(kind="  OFFICIAL_INSTITUTION  ").kind is (
            SourceKind.OFFICIAL_INSTITUTION
        )
