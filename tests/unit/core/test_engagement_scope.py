"""Scope validation tests — the authorization boundary of the platform."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from osint_profiler.core.engagement.service import (
    EngagementError,
    EngagementService,
    ScopeViolationError,
)
from osint_profiler.core.models import EngagementType


@pytest.fixture
def service() -> EngagementService:
    return EngagementService()


class TestScopeMatching:
    """A declared scope must admit its own hosts and nothing else."""

    def test_exact_host_is_in_scope(self, service: EngagementService) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com"],
        )
        assert service.is_in_scope(engagement, "example.com")

    def test_subdomain_is_in_scope(self, service: EngagementService) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com"],
        )
        assert service.is_in_scope(engagement, "blog.example.com")

    def test_unrelated_host_is_out_of_scope(self, service: EngagementService) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com"],
        )
        assert not service.is_in_scope(engagement, "unrelated.org")

    def test_lookalike_suffix_host_is_out_of_scope(self, service: EngagementService) -> None:
        """example.com.attacker.net must not pass as example.com."""
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com"],
        )
        assert not service.is_in_scope(engagement, "example.com.attacker.net")

    def test_prefix_lookalike_host_is_out_of_scope(self, service: EngagementService) -> None:
        """notexample.com must not pass as example.com."""
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com"],
        )
        assert not service.is_in_scope(engagement, "notexample.com")

    @pytest.mark.parametrize(
        "target",
        [
            "https://blog.example.com/posts/1",
            "http://example.com:8080/path?q=1",
            "user@example.com",
            "HTTPS://BLOG.EXAMPLE.COM",
            "example.com.",
        ],
    )
    def test_target_forms_are_normalized(self, service: EngagementService, target: str) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com"],
        )
        assert service.is_in_scope(engagement, target)

    def test_wildcard_prefix_is_normalized(self, service: EngagementService) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["*.example.com"],
        )
        assert service.is_in_scope(engagement, "blog.example.com")

    def test_empty_scope_is_unrestricted(self, service: EngagementService) -> None:
        """No declared host allowlist means hosts are not the limiting factor."""
        engagement = service.create_engagement(
            name="Open",
            engagement_type=EngagementType.SELF_ASSESSMENT,
        )
        assert service.is_in_scope(engagement, "anything.example.org")

    def test_assert_raises_for_out_of_scope(self, service: EngagementService) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com"],
        )
        with pytest.raises(ScopeViolationError, match="not within the authorized scope"):
            service.assert_in_scope(engagement, "unrelated.org")


class TestEngagementWindow:
    """Work outside the authorized time window is a scope violation."""

    def test_before_start_is_rejected(self, service: EngagementService) -> None:
        start = datetime(2026, 6, 1, tzinfo=UTC)
        engagement = service.create_engagement(
            name="Future",
            engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
            authorization_reference="SOW-1",
            starts_at=start,
        )
        with pytest.raises(ScopeViolationError, match="has not started"):
            service.assert_in_scope(engagement, "example.com", now=start - timedelta(days=1))

    def test_after_end_is_rejected(self, service: EngagementService) -> None:
        end = datetime(2026, 6, 1, tzinfo=UTC)
        engagement = service.create_engagement(
            name="Past",
            engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
            authorization_reference="SOW-2",
            ends_at=end,
        )
        with pytest.raises(ScopeViolationError, match="ended at"):
            service.assert_in_scope(engagement, "example.com", now=end + timedelta(days=1))

    def test_inside_window_is_allowed(self, service: EngagementService) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        end = datetime(2026, 12, 31, tzinfo=UTC)
        engagement = service.create_engagement(
            name="Active",
            engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
            authorization_reference="SOW-3",
            starts_at=start,
            ends_at=end,
        )
        assert service.is_in_scope(engagement, "example.com", now=datetime(2026, 6, 1, tzinfo=UTC))

    def test_reversed_window_is_rejected_at_creation(self, service: EngagementService) -> None:
        with pytest.raises(EngagementError, match="ends before it starts"):
            service.create_engagement(
                name="Broken",
                engagement_type=EngagementType.SYNTHETIC_LAB,
                starts_at=datetime(2026, 12, 1, tzinfo=UTC),
                ends_at=datetime(2026, 1, 1, tzinfo=UTC),
            )


class TestScopeNormalization:
    """Scope entries are stored in a comparable form."""

    def test_duplicates_and_case_are_collapsed(self, service: EngagementService) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["Example.com", "example.com", "  EXAMPLE.COM  "],
        )
        assert engagement.allowed_sources == ["example.com"]

    def test_blank_entries_are_dropped(self, service: EngagementService) -> None:
        engagement = service.create_engagement(
            name="Scoped",
            engagement_type=EngagementType.SYNTHETIC_LAB,
            allowed_sources=["example.com", "   ", ""],
        )
        assert engagement.allowed_sources == ["example.com"]
