"""The intelligence gate as enforced by the state machine.

Confirming an identity is the point where an investigation stops being about
supplied facts and starts searching the open web. If the seeds cannot single
out one person, that search collects information about the wrong people — so
the gate refuses the transition rather than merely warning about it.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.investigation.service import (
    IntelligenceGateError,
    InvestigationService,
)
from osint_profiler.core.models import Investigation, InvestigationStatus, Seed, SeedType

S = InvestigationStatus


def sd(seed_type: SeedType, value: str, seed_id: str = "s") -> Seed:
    return Seed(id=seed_id, seed_type=seed_type, value=value)


WEAK_SEEDS = [sd(SeedType.FULL_NAME, "Mehmet Yılmaz", "1")]

STRONG_SEEDS = [
    sd(SeedType.FULL_NAME, "Erkan Şahin", "1"),
    sd(SeedType.USERNAME, "erkansahin", "2"),
    sd(SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/erkansahin", "3"),
]


@pytest.fixture
def service() -> InvestigationService:
    return InvestigationService()


def _ready(service: InvestigationService, seeds: list[Seed]) -> Investigation:
    """An investigation parked at IDENTITY_RESOLUTION with the given seeds."""
    investigation = service.create_investigation(engagement_id="eng-1", title="Case")
    investigation.seeds = list(seeds)
    investigation.status = S.IDENTITY_RESOLUTION
    return investigation


class TestGateBlocksWeakSeeds:
    def test_no_seeds_cannot_confirm_identity(self, service: InvestigationService) -> None:
        investigation = _ready(service, [])

        with pytest.raises(IntelligenceGateError, match="below the threshold"):
            service.transition(investigation, S.IDENTITY_CONFIRMED)

    def test_common_name_alone_cannot_confirm_identity(
        self, service: InvestigationService
    ) -> None:
        investigation = _ready(service, WEAK_SEEDS)

        with pytest.raises(IntelligenceGateError):
            service.transition(investigation, S.IDENTITY_CONFIRMED)

    def test_refused_transition_leaves_state_unchanged(
        self, service: InvestigationService
    ) -> None:
        investigation = _ready(service, WEAK_SEEDS)

        with pytest.raises(IntelligenceGateError):
            service.transition(investigation, S.IDENTITY_CONFIRMED)

        assert investigation.status is S.IDENTITY_RESOLUTION
        assert investigation.history == []

    def test_error_explains_why(self, service: InvestigationService) -> None:
        investigation = _ready(service, WEAK_SEEDS)

        with pytest.raises(IntelligenceGateError) as exc_info:
            service.transition(investigation, S.IDENTITY_CONFIRMED)

        message = str(exc_info.value)
        assert "insufficient_seed" in message
        assert "common name" in message or "anchoring" in message


class TestGateAllowsStrongSeeds:
    def test_strong_seeds_confirm_identity(self, service: InvestigationService) -> None:
        investigation = _ready(service, STRONG_SEEDS)

        service.transition(investigation, S.IDENTITY_CONFIRMED)

        assert investigation.status is S.IDENTITY_CONFIRMED

    def test_gate_applies_only_to_identity_confirmation(
        self, service: InvestigationService
    ) -> None:
        """Weak seeds must not block the earlier lifecycle steps."""
        investigation = service.create_investigation(engagement_id="eng-1", title="Case")
        investigation.seeds = list(WEAK_SEEDS)

        service.transition(investigation, S.SEED_RESOLUTION)
        service.transition(investigation, S.IDENTITY_RESOLUTION)

        assert investigation.status is S.IDENTITY_RESOLUTION

    def test_weak_seeds_can_still_be_marked_insufficient(
        self, service: InvestigationService
    ) -> None:
        """The dead-end path stays reachable when the gate refuses."""
        investigation = _ready(service, WEAK_SEEDS)

        service.transition(investigation, S.INSUFFICIENT_SEED)

        assert investigation.status is S.INSUFFICIENT_SEED


class TestGateCanBeDisabledForTesting:
    def test_disabled_gate_allows_confirmation(self) -> None:
        service = InvestigationService(enforce_intelligence_gate=False)
        investigation = _ready(service, [])

        service.transition(investigation, S.IDENTITY_CONFIRMED)

        assert investigation.status is S.IDENTITY_CONFIRMED

    def test_gate_is_on_by_default(self) -> None:
        assert InvestigationService().enforce_intelligence_gate is True


class TestResumeRespectsGate:
    def test_resuming_into_identity_confirmed_is_rechecked(
        self, service: InvestigationService
    ) -> None:
        """Pausing must not become a way around the gate."""
        investigation = _ready(service, STRONG_SEEDS)
        service.transition(investigation, S.IDENTITY_CONFIRMED)
        service.pause(investigation)

        # Seeds removed while paused; resuming must re-evaluate, not trust the
        # earlier decision.
        investigation.seeds = []

        with pytest.raises(IntelligenceGateError):
            service.resume(investigation)
