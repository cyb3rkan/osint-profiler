"""Evidence engine tests — normalization, deduplication, provenance."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from osint_profiler.core.evidence.service import (
    MAX_RAW_VALUE_CHARS,
    TRUNCATION_MARKER,
    EvidenceError,
    EvidenceService,
    content_fingerprint,
)
from osint_profiler.core.models import (
    Engagement,
    EngagementType,
    EvidenceType,
    Investigation,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.reliability.service import SourceContext
from osint_profiler.core.storage.sqlite import SQLiteStore


@pytest.fixture
def service() -> EvidenceService:
    return EvidenceService()


def test_create_evidence_normalizes_and_hashes(service: EvidenceService) -> None:
    evidence = service.create_evidence(
        source_type="platform_profile",
        collector="unit-test",
        raw_value="Example Profile",
        data_type=EvidenceType.PROFILE,
        confidence=0.9,
    )

    assert evidence.normalized_value == "Example Profile"
    assert evidence.content_hash is not None
    assert evidence.confidence.score == 0.9
    assert evidence.source_reliability is SourceReliability.MEDIUM


def test_unrecognized_source_type_is_treated_as_low(service: EvidenceService) -> None:
    """A source nothing is known about must not inherit a flattering default."""
    evidence = service.create_evidence(
        source_type="some-unknown-place",
        collector="unit-test",
        raw_value="Example",
        data_type=EvidenceType.OBSERVATION,
    )

    assert evidence.source_reliability is SourceReliability.LOW


def test_create_evidence_rejects_missing_fields(service: EvidenceService) -> None:
    with pytest.raises(EvidenceError, match="Source type is required"):
        service.create_evidence(
            source_type="",
            collector="unit-test",
            raw_value="value",
            data_type=EvidenceType.OBSERVATION,
        )


def test_list_evidence_returns_created_items(service: EvidenceService) -> None:
    service.create_evidence(
        source_type="website",
        collector="unit-test",
        raw_value="Example",
        data_type=EvidenceType.WEBSITE,
        verification_state=VerificationState.VERIFIED,
    )

    assert len(service.list_evidence()) == 1


class TestDeduplication:
    """One observation is one record.

    Storing the same observation twice makes a single source look like two
    agreeing sources, which downstream confidence scoring reads as
    corroboration.
    """

    def test_identical_observation_is_stored_once(self, service: EvidenceService) -> None:
        first = service.submit(
            source_type="website",
            collector="web",
            raw_value="Erkan works at Example Corp",
            data_type=EvidenceType.WEBSITE,
        )
        second = service.submit(
            source_type="website",
            collector="web",
            raw_value="Erkan works at Example Corp",
            data_type=EvidenceType.WEBSITE,
        )

        assert second.is_duplicate is True
        assert second.evidence.id == first.evidence.id
        assert len(service.list_evidence()) == 1

    @pytest.mark.parametrize(
        "variant",
        ["Example Corp", "  Example Corp  ", "EXAMPLE CORP", "Example   Corp"],
    )
    def test_cosmetic_variants_are_the_same_observation(
        self, service: EvidenceService, variant: str
    ) -> None:
        service.submit(
            source_type="w",
            collector="c",
            raw_value="Example Corp",
            data_type=EvidenceType.WEBSITE,
        )
        again = service.submit(
            source_type="w", collector="c", raw_value=variant, data_type=EvidenceType.WEBSITE
        )

        assert again.is_duplicate is True
        assert len(service.list_evidence()) == 1

    def test_different_sources_are_not_duplicates(self, service: EvidenceService) -> None:
        """Two independent sources agreeing is real corroboration."""
        service.submit(
            source_type="github",
            collector="gh",
            raw_value="erkan",
            data_type=EvidenceType.PROFILE,
        )
        other = service.submit(
            source_type="linkedin",
            collector="li",
            raw_value="erkan",
            data_type=EvidenceType.PROFILE,
        )

        assert other.is_duplicate is False
        assert len(service.list_evidence()) == 2

    def test_different_data_types_are_not_duplicates(self, service: EvidenceService) -> None:
        """The same string means different things in different roles."""
        service.submit(
            source_type="w", collector="c", raw_value="erkan", data_type=EvidenceType.PROFILE
        )
        other = service.submit(
            source_type="w", collector="c", raw_value="erkan", data_type=EvidenceType.WEBSITE
        )

        assert other.is_duplicate is False

    def test_create_evidence_returns_the_existing_record(
        self, service: EvidenceService
    ) -> None:
        first = service.create_evidence(
            source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
        )
        second = service.create_evidence(
            source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
        )

        assert first.id == second.id

    def test_fingerprint_is_stable(self) -> None:
        args = {
            "source_type": "website",
            "data_type": EvidenceType.WEBSITE,
            "normalized_value": "Example Corp",
        }
        assert content_fingerprint(**args) == content_fingerprint(**args)

    def test_find_by_fingerprint(self, service: EvidenceService) -> None:
        evidence = service.create_evidence(
            source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
        )
        assert evidence.content_hash
        assert service.find_by_fingerprint(evidence.content_hash) is evidence


class TestProvenance:
    """Every record must answer: where did this come from?"""

    def test_source_url_is_retained(self, service: EvidenceService) -> None:
        evidence = service.create_evidence(
            source_type="website",
            collector="web-collector",
            raw_value="Erkan Şahin — Example University",
            data_type=EvidenceType.WEBSITE,
            source_url="https://example.edu/alumni/2026",
        )

        assert evidence.source_url == "https://example.edu/alumni/2026"

    def test_observed_at_is_distinct_from_collected_at(
        self, service: EvidenceService
    ) -> None:
        """When the source says it happened, vs when we saw it."""
        observed = datetime(2026, 6, 1, tzinfo=UTC)
        evidence = service.create_evidence(
            source_type="website",
            collector="web",
            raw_value="Graduated 2026",
            data_type=EvidenceType.WEBSITE,
            observed_at=observed,
        )

        assert evidence.observed_at == observed
        assert evidence.collected_at > observed

    def test_future_observed_at_is_rejected(self, service: EvidenceService) -> None:
        with pytest.raises(EvidenceError, match="future"):
            service.create_evidence(
                source_type="w",
                collector="c",
                raw_value="x",
                data_type=EvidenceType.WEBSITE,
                observed_at=datetime.now(UTC) + timedelta(days=30),
            )

    def test_collector_is_required(self, service: EvidenceService) -> None:
        with pytest.raises(EvidenceError, match="Collector is required"):
            service.create_evidence(
                source_type="w",
                collector="   ",
                raw_value="x",
                data_type=EvidenceType.WEBSITE,
            )

    def test_blank_source_url_becomes_none(self, service: EvidenceService) -> None:
        evidence = service.create_evidence(
            source_type="w",
            collector="c",
            raw_value="x",
            data_type=EvidenceType.WEBSITE,
            source_url="   ",
        )
        assert evidence.source_url is None


class TestAiIsNotASource:
    def test_ai_reliability_is_refused(self, service: EvidenceService) -> None:
        with pytest.raises(EvidenceError, match="Inference"):
            service.create_evidence(
                source_type="ai",
                collector="ai-analyst",
                raw_value="The target probably lives in Istanbul",
                data_type=EvidenceType.OBSERVATION,
                source_reliability=SourceReliability.NOT_A_SOURCE,
            )


class TestConfidence:
    @pytest.mark.parametrize(
        ("reliability", "expected"),
        [
            (SourceReliability.HIGH, 0.8),
            (SourceReliability.MEDIUM, 0.5),
            (SourceReliability.LOW, 0.3),
        ],
    )
    def test_default_confidence_follows_reliability(
        self, service: EvidenceService, reliability: SourceReliability, expected: float
    ) -> None:
        evidence = service.create_evidence(
            source_type="w",
            collector="c",
            raw_value=f"value-{reliability.value}",
            data_type=EvidenceType.WEBSITE,
            source_reliability=reliability,
        )
        assert evidence.confidence.score == expected

    def test_explicit_confidence_wins(self, service: EvidenceService) -> None:
        evidence = service.create_evidence(
            source_type="w",
            collector="c",
            raw_value="x",
            data_type=EvidenceType.WEBSITE,
            source_reliability=SourceReliability.LOW,
            confidence=0.95,
        )
        assert evidence.confidence.score == 0.95

    def test_explanation_names_the_source(self, service: EvidenceService) -> None:
        """A bare score is not reviewable; the reason has to travel with it."""
        evidence = service.create_evidence(
            source_type="official-page",
            collector="web",
            raw_value="x",
            data_type=EvidenceType.WEBSITE,
            source_reliability=SourceReliability.HIGH,
        )

        assert "official-page" in evidence.confidence.explanation
        assert "web" in evidence.confidence.explanation


class TestReliabilityIntegration:
    """Reliability is decided by one service, not asserted by each collector."""

    def test_reliability_is_derived_from_source_kind(
        self, service: EvidenceService
    ) -> None:
        evidence = service.create_evidence(
            source_type="official_institution",
            collector="web",
            raw_value="Graduated 2026",
            data_type=EvidenceType.WEBSITE,
        )

        assert evidence.source_reliability is SourceReliability.HIGH

    def test_source_context_raises_reliability(self, service: EvidenceService) -> None:
        plain = service.create_evidence(
            source_type="platform_profile",
            collector="web",
            raw_value="bio A",
            data_type=EvidenceType.PROFILE,
        )
        controlled = service.create_evidence(
            source_type="platform_profile",
            collector="web",
            raw_value="bio B",
            data_type=EvidenceType.PROFILE,
            source_context=SourceContext(target_controlled=True, platform_verified=True),
        )

        assert plain.source_reliability is SourceReliability.MEDIUM
        assert controlled.source_reliability is SourceReliability.HIGH

    def test_unconfirmed_subject_lowers_an_official_source(
        self, service: EvidenceService
    ) -> None:
        evidence = service.create_evidence(
            source_type="official_institution",
            collector="web",
            raw_value="Someone with the same name",
            data_type=EvidenceType.WEBSITE,
            source_context=SourceContext(identity_uncertain=True),
        )

        assert evidence.source_reliability is SourceReliability.LOW

    def test_explicit_reliability_still_wins(self, service: EvidenceService) -> None:
        evidence = service.create_evidence(
            source_type="official_institution",
            collector="web",
            raw_value="x",
            data_type=EvidenceType.WEBSITE,
            source_reliability=SourceReliability.LOW,
        )

        assert evidence.source_reliability is SourceReliability.LOW

    def test_explanation_comes_from_the_assessment(
        self, service: EvidenceService
    ) -> None:
        evidence = service.create_evidence(
            source_type="code_hosting",
            collector="gh",
            raw_value="x",
            data_type=EvidenceType.PROFILE,
            source_context=SourceContext(target_controlled=True),
        )

        assert "target demonstrably controls" in evidence.confidence.explanation


class TestVerificationState:
    def test_defaults_to_unverified(self, service: EvidenceService) -> None:
        evidence = service.create_evidence(
            source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
        )
        assert evidence.verification_state is VerificationState.UNVERIFIED

    def test_can_be_marked_verified(self, service: EvidenceService) -> None:
        evidence = service.create_evidence(
            source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
        )
        updated = service.mark_verified(evidence.id, state=VerificationState.VERIFIED)

        assert updated.verification_state is VerificationState.VERIFIED

    def test_marking_unknown_evidence_raises(self, service: EvidenceService) -> None:
        with pytest.raises(EvidenceError, match="No evidence"):
            service.mark_verified("nope", state=VerificationState.VERIFIED)


class TestFiltering:
    def test_filter_by_data_type(self, service: EvidenceService) -> None:
        service.create_evidence(
            source_type="w", collector="c", raw_value="a", data_type=EvidenceType.WEBSITE
        )
        service.create_evidence(
            source_type="p", collector="c", raw_value="b", data_type=EvidenceType.PROFILE
        )

        websites = service.list_evidence(data_type=EvidenceType.WEBSITE)
        assert [e.raw_value for e in websites] == ["a"]

    def test_filter_by_collector(self, service: EvidenceService) -> None:
        service.create_evidence(
            source_type="w", collector="alpha", raw_value="a", data_type=EvidenceType.WEBSITE
        )
        service.create_evidence(
            source_type="w", collector="beta", raw_value="b", data_type=EvidenceType.WEBSITE
        )

        assert len(service.list_evidence(collector="alpha")) == 1


class TestFromEvidence:
    def test_rebuilt_service_still_deduplicates(self, service: EvidenceService) -> None:
        """Dedup must survive a reload from storage."""
        original = service.create_evidence(
            source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
        )

        rebuilt = EvidenceService.from_evidence([original])
        again = rebuilt.submit(
            source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
        )

        assert again.is_duplicate is True
        assert len(rebuilt.list_evidence()) == 1

    def test_does_not_mutate_the_source_list(self, service: EvidenceService) -> None:
        original = [
            service.create_evidence(
                source_type="w", collector="c", raw_value="x", data_type=EvidenceType.WEBSITE
            )
        ]
        rebuilt = EvidenceService.from_evidence(original)
        rebuilt.create_evidence(
            source_type="w", collector="c", raw_value="y", data_type=EvidenceType.WEBSITE
        )

        assert len(original) == 1


class TestStorageIntegration:
    """The fingerprint the service computes must be the one storage indexes."""

    def test_dedup_survives_a_round_trip_through_storage(
        self, tmp_path: Path, service: EvidenceService
    ) -> None:
        store = SQLiteStore(tmp_path / "evidence.db")
        store.engagements.save(
            Engagement(
                id="e1", engagement_type=EngagementType.SELF_ASSESSMENT, name="E"
            )
        )
        store.investigations.save(Investigation(id="i1", engagement_id="e1", title="C"))

        evidence = service.create_evidence(
            source_type="website",
            collector="web",
            raw_value="Erkan works at Example Corp",
            data_type=EvidenceType.WEBSITE,
            source_url="https://example.com/about",
        )
        store.evidence.save("i1", evidence)

        assert evidence.content_hash
        assert store.evidence.find_by_hash("i1", evidence.content_hash) is not None

        reloaded = EvidenceService.from_evidence(store.evidence.list("i1"))
        again = reloaded.submit(
            source_type="website",
            collector="web",
            raw_value="  ERKAN works at   Example Corp  ",
            data_type=EvidenceType.WEBSITE,
        )

        assert again.is_duplicate is True
        assert len(reloaded.list_evidence()) == 1


class TestRawTextIsBounded:
    """§17, §52: raw source text is kept, but not in unlimited quantity.

    A page carries far more than the observation drawn from it — other people's
    names, contact details, whatever else the site published — and none of that
    was asked for. Storing it whole turns every fetch into an indefinite copy
    of someone else's page inside a file about one person.
    """

    def submit(self, raw: str) -> str:
        service = EvidenceService()
        intake = service.submit(
            source_type="website",
            collector="website",
            raw_value=raw,
            data_type=EvidenceType.OBSERVATION,
            normalized_value="normalized",
        )
        return intake.evidence.raw_value

    def test_text_within_the_limit_is_untouched(self) -> None:
        """Truncation must not touch the ordinary case, which is all of them."""
        assert self.submit("Erkan Şahin, Istanbul") == "Erkan Şahin, Istanbul"

    def test_a_long_page_is_truncated(self) -> None:
        stored = self.submit("word " * 500_000)

        assert len(stored) < MAX_RAW_VALUE_CHARS + len(TRUNCATION_MARKER) + 1

    def test_truncation_is_marked(self) -> None:
        """So a reader checking provenance never mistakes a cut passage for
        the whole of what the source said."""
        stored = self.submit("word " * 500_000)

        assert stored.endswith(TRUNCATION_MARKER)

    def test_truncation_prefers_a_word_boundary(self) -> None:
        """Nothing reasons over this text, but an operator reads it, and a cut
        mid-word reads as corrupted data rather than as a limit."""
        stored = self.submit("word " * 500_000)
        body = stored[: -len(TRUNCATION_MARKER)]

        assert body.endswith("word")

    def test_text_with_no_word_boundaries_is_still_truncated(self) -> None:
        """A boundary search that found nothing must not cut back to nothing."""
        stored = self.submit("X" * 500_000)

        assert stored.endswith(TRUNCATION_MARKER)
        assert len(stored) > MAX_RAW_VALUE_CHARS - 200

    def test_the_normalized_value_is_never_truncated(self) -> None:
        """It is what the platform reasons over; cutting it damages findings
        rather than reducing spill."""
        service = EvidenceService()
        long_normalized = "n" * (MAX_RAW_VALUE_CHARS * 2)

        intake = service.submit(
            source_type="website",
            collector="website",
            raw_value="short",
            data_type=EvidenceType.OBSERVATION,
            normalized_value=long_normalized,
        )

        assert intake.evidence.normalized_value == long_normalized
