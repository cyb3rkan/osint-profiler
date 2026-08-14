"""Unit tests for the core domain models."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from osint_profiler.core.models import (
    ClaimKind,
    Confidence,
    Engagement,
    EngagementType,
    Entity,
    Evidence,
    EvidenceType,
    Finding,
    Inference,
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Relation,
    Seed,
    SeedType,
    SourceReliability,
    VerificationState,
)


def test_confidence_constraints() -> None:
    confidence = Confidence(score=0.82, explanation="High confidence")
    assert confidence.score == 0.82


def test_seed_model_round_trip() -> None:
    seed = Seed(id="seed-1", seed_type=SeedType.FULL_NAME, value="Erkan Şahin")
    assert seed.seed_type == SeedType.FULL_NAME


def test_evidence_model_defaults() -> None:
    evidence = Evidence(
        id="ev-1",
        source_type="profile",
        collector="unit-test",
        data_type=EvidenceType.PROFILE,
        raw_value="Example",
        normalized_value="example",
        confidence=Confidence(score=0.9),
    )
    assert evidence.source_reliability == SourceReliability.MEDIUM
    assert evidence.verification_state == VerificationState.UNVERIFIED


def test_engagement_and_investigation_models() -> None:
    engagement = Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Self Assessment",
    )
    investigation = Investigation(id="inv-1", engagement_id=engagement.id, title="Test")
    assert engagement.engagement_type == EngagementType.SELF_ASSESSMENT
    assert investigation.status == InvestigationStatus.CREATED


def test_entity_relation_and_finding_models() -> None:
    entity = Entity(
        id="entity-1",
        entity_type="person",
        name="Erkan",
        confidence=Confidence(score=0.8),
    )
    relation = Relation(
        id="rel-1",
        source=entity.id,
        target="alias-1",
        relation_type="uses_alias",
        confidence=Confidence(score=0.7),
    )
    finding = Finding(
        id="finding-1",
        title="Alias",
        summary="Alias found",
        confidence=Confidence(score=0.8),
    )

    assert entity.name == "Erkan"
    assert relation.relation_type == "uses_alias"
    assert finding.summary == "Alias found"


class TestEvidenceIsNotAI:
    """AI output must never be storable as observed evidence."""

    def test_evidence_rejects_not_a_source_reliability(self) -> None:
        with pytest.raises(ValidationError, match="Inference"):
            Evidence(
                id="ev-ai",
                source_type="ai",
                collector="ai-analyst",
                data_type=EvidenceType.OBSERVATION,
                raw_value="The target probably lives in Istanbul",
                normalized_value="istanbul",
                confidence=Confidence(score=0.9),
                source_reliability=SourceReliability.NOT_A_SOURCE,
            )

    def test_inference_requires_supporting_evidence(self) -> None:
        """An inference with no evidence behind it is an unsupported claim."""
        with pytest.raises(ValidationError):
            Inference(
                id="inf-1",
                claim="Target graduated in 2026",
                confidence=Confidence(score=0.7),
                evidence_ids=[],
                produced_by="ai-analyst",
            )

    def test_inference_accepts_cited_evidence(self) -> None:
        inference = Inference(
            id="inf-2",
            claim="Target graduated in 2026",
            confidence=Confidence(score=0.7),
            evidence_ids=["ev-1"],
            produced_by="ai-analyst",
            reasoning_summary="Graduation banner text observed in supplied photo.",
        )
        assert inference.evidence_ids == ["ev-1"]


class TestConfidenceBounds:
    """Confidence is a probability, not an arbitrary number."""

    @pytest.mark.parametrize("score", [-0.1, 1.1, 42.0])
    def test_rejects_out_of_range(self, score: float) -> None:
        with pytest.raises(ValidationError):
            Confidence(score=score)

    @pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
    def test_accepts_valid_range(self, score: float) -> None:
        assert Confidence(score=score).score == score


class TestSeedValidation:
    """Blank seeds carry no identity signal and must be rejected."""

    @pytest.mark.parametrize("value", ["", "   ", "\t\n"])
    def test_rejects_blank_value(self, value: str) -> None:
        with pytest.raises(ValidationError):
            Seed(id="seed-x", seed_type=SeedType.USERNAME, value=value)

    def test_strips_surrounding_whitespace(self) -> None:
        seed = Seed(id="seed-y", seed_type=SeedType.USERNAME, value="  erkan  ")
        assert seed.value == "erkan"


class TestEngagementAuthorization:
    """Red-team work requires a recorded authorization."""

    def test_red_team_without_authorization_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="authorization_reference"):
            Engagement(
                id="eng-rt",
                engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
                name="Client Assessment",
            )

    def test_red_team_with_authorization_is_accepted(self) -> None:
        engagement = Engagement(
            id="eng-rt",
            engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
            name="Client Assessment",
            authorization_reference="SOW-2026-014",
            client="Example Corp",
        )
        assert engagement.authorization_reference == "SOW-2026-014"

    def test_self_assessment_needs_no_authorization(self) -> None:
        engagement = Engagement(
            id="eng-sa",
            engagement_type=EngagementType.SELF_ASSESSMENT,
            name="My own footprint",
        )
        assert engagement.authorization_reference is None


class TestTemporalRelation:
    """Relations carry validity windows so old facts are not read as conflicts."""

    def test_rejects_reversed_validity_window(self) -> None:
        now = datetime.now(UTC)
        with pytest.raises(ValidationError, match="valid_to"):
            Relation(
                id="rel-bad",
                source="person-1",
                target="city-1",
                relation_type="located_in",
                confidence=Confidence(score=0.6),
                valid_from=now,
                valid_to=now - timedelta(days=365),
            )

    def test_accepts_ordered_validity_window(self) -> None:
        start = datetime(2022, 1, 1, tzinfo=UTC)
        end = datetime(2023, 1, 1, tzinfo=UTC)
        relation = Relation(
            id="rel-ok",
            source="person-1",
            target="city-1",
            relation_type="located_in",
            confidence=Confidence(score=0.6),
            valid_from=start,
            valid_to=end,
        )
        assert relation.valid_to == end


class TestModelStrictness:
    """Unknown fields must fail loudly rather than silently dropping data."""

    def test_unknown_field_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Seed(
                id="seed-z",
                seed_type=SeedType.USERNAME,
                value="erkan",
                usernmae="typo",
            )


def test_investigation_defaults_to_standard_depth() -> None:
    investigation = Investigation(id="inv-2", engagement_id="eng-1", title="Test")
    assert investigation.depth is InvestigationDepth.STANDARD
    assert investigation.inferences == []


def test_finding_defaults_to_observation_kind() -> None:
    finding = Finding(
        id="f-1",
        title="Alias",
        summary="Alias found",
        confidence=Confidence(score=0.8),
    )
    assert finding.kind is ClaimKind.OBSERVATION
