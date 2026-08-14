"""Unit tests for the investigation state machine."""

from __future__ import annotations

from osint_profiler.core.investigation.service import InvestigationError, InvestigationService
from osint_profiler.core.models import InvestigationStatus, Seed, SeedType


def test_create_investigation_initial_state() -> None:
    service = InvestigationService()
    investigation = service.create_investigation(engagement_id="eng-1", title="Initial")

    assert investigation.status == InvestigationStatus.CREATED
    assert investigation.title == "Initial"


def test_add_seed_allowed_before_identity_confirmation() -> None:
    service = InvestigationService()
    investigation = service.create_investigation(engagement_id="eng-1", title="Initial")
    seed = Seed(id="seed-1", seed_type=SeedType.USERNAME, value="erkan")

    service.add_seed(investigation, seed)

    assert investigation.seeds[0].value == "erkan"


def test_add_seed_rejected_after_transition() -> None:
    # Seed freezing is a lifecycle rule; the gate is tested separately.
    service = InvestigationService(enforce_intelligence_gate=False)
    investigation = service.create_investigation(engagement_id="eng-1", title="Initial")
    service.transition(investigation, InvestigationStatus.SEED_RESOLUTION)
    service.transition(investigation, InvestigationStatus.IDENTITY_RESOLUTION)
    service.transition(investigation, InvestigationStatus.IDENTITY_CONFIRMED)

    try:
        service.add_seed(
            investigation,
            Seed(id="seed-2", seed_type=SeedType.EMAIL, value="test@example.com"),
        )
    except InvestigationError as exc:
        assert "Seeds can no longer be added" in str(exc)
    else:
        raise AssertionError("Expected InvestigationError")


def test_transition_validation_rejects_illegal_moves() -> None:
    service = InvestigationService()
    investigation = service.create_investigation(engagement_id="eng-1", title="Initial")

    try:
        service.transition(investigation, InvestigationStatus.COMPLETED)
    except InvestigationError as exc:
        assert "Illegal transition" in str(exc)
    else:
        raise AssertionError("Expected InvestigationError")
