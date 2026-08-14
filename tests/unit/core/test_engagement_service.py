"""Unit tests for the engagement service."""

from __future__ import annotations

from osint_profiler.core.engagement.service import EngagementError, EngagementService
from osint_profiler.core.models import EngagementType


def test_create_engagement_success() -> None:
    service = EngagementService()
    engagement = service.create_engagement(
        name="Self Assessment",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        description="Local-only test engagement",
    )

    assert engagement.name == "Self Assessment"
    assert engagement.engagement_type == EngagementType.SELF_ASSESSMENT
    assert service.get_engagement(engagement.id) is not None


def test_create_engagement_rejects_empty_name() -> None:
    service = EngagementService()

    try:
        service.create_engagement(name="   ", engagement_type=EngagementType.SELF_ASSESSMENT)
    except EngagementError as exc:
        assert "Name is required" in str(exc)
    else:
        raise AssertionError("Expected EngagementError")


def test_list_engagements_returns_created_items() -> None:
    service = EngagementService()
    service.create_engagement(name="Lab", engagement_type=EngagementType.SYNTHETIC_LAB)
    service.create_engagement(
        name="Red Team",
        engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
        authorization_reference="SOW-2026-014",
    )

    assert len(service.list_engagements()) == 2


def test_red_team_requires_authorization_reference() -> None:
    """An authorized engagement must name what authorizes it."""
    service = EngagementService()

    try:
        service.create_engagement(
            name="Red Team",
            engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
        )
    except EngagementError as exc:
        assert "authorization_reference" in str(exc)
    else:
        raise AssertionError("Expected EngagementError for unauthorized red-team engagement")


def test_red_team_rejects_blank_authorization_reference() -> None:
    """Whitespace is not an authorization."""
    service = EngagementService()

    try:
        service.create_engagement(
            name="Red Team",
            engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
            authorization_reference="   ",
        )
    except EngagementError:
        pass
    else:
        raise AssertionError("Expected EngagementError for blank authorization reference")
