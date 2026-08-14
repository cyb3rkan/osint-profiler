"""State machine tests — legal paths, illegal moves, pause/resume, history."""

from __future__ import annotations

import pytest

from osint_profiler.core.investigation.service import (
    ALLOWED_TRANSITIONS,
    PAUSABLE_STATES,
    TERMINAL_STATES,
    IllegalTransitionError,
    InvestigationError,
    InvestigationService,
)
from osint_profiler.core.models import Investigation, InvestigationStatus

S = InvestigationStatus

#: The intended happy path through the lifecycle.
HAPPY_PATH = [
    S.SEED_RESOLUTION,
    S.IDENTITY_RESOLUTION,
    S.IDENTITY_CONFIRMED,
    S.DISCOVERY,
    S.CORRELATION,
    S.EXPANSION,
    S.VERIFICATION,
    S.ANALYSIS,
    S.COMPLETED,
]


@pytest.fixture
def service() -> InvestigationService:
    """Lifecycle rules in isolation.

    The intelligence gate is exercised separately in test_intelligence_gate.py;
    switching it off here keeps these tests about transitions alone.
    """
    return InvestigationService(enforce_intelligence_gate=False)


def _at(service: InvestigationService, status: S) -> Investigation:
    """Build an investigation parked in `status`."""
    investigation = service.create_investigation(engagement_id="eng-1", title="T")
    investigation.status = status
    return investigation


class TestHappyPath:
    def test_full_lifecycle_is_walkable(self, service: InvestigationService) -> None:
        investigation = service.create_investigation(engagement_id="eng-1", title="Full")
        for state in HAPPY_PATH:
            service.transition(investigation, state)
        assert investigation.status is S.COMPLETED

    def test_history_records_every_move(self, service: InvestigationService) -> None:
        investigation = service.create_investigation(engagement_id="eng-1", title="Full")
        for state in HAPPY_PATH:
            service.transition(investigation, state)

        assert len(investigation.history) == len(HAPPY_PATH)
        assert investigation.history[0].from_status is S.CREATED
        assert investigation.history[0].to_status is S.SEED_RESOLUTION
        assert investigation.history[-1].to_status is S.COMPLETED

    def test_transition_reason_is_retained(self, service: InvestigationService) -> None:
        investigation = service.create_investigation(engagement_id="eng-1", title="R")
        service.transition(investigation, S.SEED_RESOLUTION, reason="seeds supplied")
        assert investigation.history[-1].reason == "seeds supplied"


class TestIllegalTransitions:
    """Anything not declared legal must be refused."""

    def test_cannot_skip_to_completed(self, service: InvestigationService) -> None:
        investigation = service.create_investigation(engagement_id="eng-1", title="Skip")
        with pytest.raises(IllegalTransitionError, match="Illegal transition"):
            service.transition(investigation, S.COMPLETED)

    def test_cannot_skip_identity_resolution(self, service: InvestigationService) -> None:
        """Discovery must not start before an identity is confirmed."""
        investigation = _at(service, S.SEED_RESOLUTION)
        with pytest.raises(IllegalTransitionError):
            service.transition(investigation, S.DISCOVERY)

    def test_self_transition_is_refused(self, service: InvestigationService) -> None:
        investigation = service.create_investigation(engagement_id="eng-1", title="Self")
        with pytest.raises(IllegalTransitionError):
            service.transition(investigation, S.CREATED)

    def test_cannot_move_backwards(self, service: InvestigationService) -> None:
        investigation = _at(service, S.VERIFICATION)
        with pytest.raises(IllegalTransitionError):
            service.transition(investigation, S.DISCOVERY)

    @pytest.mark.parametrize("terminal", sorted(TERMINAL_STATES))
    def test_terminal_states_are_final(
        self, service: InvestigationService, terminal: S
    ) -> None:
        investigation = _at(service, terminal)
        with pytest.raises(IllegalTransitionError, match="cannot transition further"):
            service.transition(investigation, S.DISCOVERY)

    def test_failed_investigation_cannot_resume_work(self, service: InvestigationService) -> None:
        investigation = _at(service, S.FAILED)
        with pytest.raises(IllegalTransitionError):
            service.transition(investigation, S.DISCOVERY)

    def test_rejected_transition_leaves_state_untouched(
        self, service: InvestigationService
    ) -> None:
        investigation = service.create_investigation(engagement_id="eng-1", title="Untouched")
        with pytest.raises(IllegalTransitionError):
            service.transition(investigation, S.COMPLETED)

        assert investigation.status is S.CREATED
        assert investigation.history == []


class TestPauseResume:
    """Pausing must not become a way to skip phases."""

    @pytest.mark.parametrize("state", sorted(PAUSABLE_STATES))
    def test_resume_returns_to_the_state_it_paused_from(
        self, service: InvestigationService, state: S
    ) -> None:
        investigation = _at(service, state)
        service.pause(investigation, reason="operator paused")
        assert investigation.status is S.PAUSED
        assert investigation.paused_from is state

        service.resume(investigation)
        assert investigation.status is state
        assert investigation.paused_from is None

    def test_paused_investigation_cannot_jump_ahead(
        self, service: InvestigationService
    ) -> None:
        """Regression: resuming used to allow any of several later states."""
        investigation = _at(service, S.IDENTITY_CONFIRMED)
        service.pause(investigation)

        with pytest.raises(IllegalTransitionError):
            service.transition(investigation, S.VERIFICATION)

    def test_paused_investigation_can_still_be_cancelled(
        self, service: InvestigationService
    ) -> None:
        investigation = _at(service, S.DISCOVERY)
        service.pause(investigation)
        service.transition(investigation, S.CANCELLED)
        assert investigation.status is S.CANCELLED

    def test_resume_requires_paused_state(self, service: InvestigationService) -> None:
        investigation = _at(service, S.DISCOVERY)
        with pytest.raises(InvestigationError, match="Cannot resume"):
            service.resume(investigation)

    def test_pause_is_recorded_in_history(self, service: InvestigationService) -> None:
        investigation = _at(service, S.DISCOVERY)
        service.pause(investigation, reason="budget review")
        service.resume(investigation, reason="approved")

        assert [h.to_status for h in investigation.history] == [S.PAUSED, S.DISCOVERY]
        assert investigation.history[0].reason == "budget review"


class TestEngagementBinding:
    """An investigation must live inside a real engagement."""

    def test_unknown_engagement_is_rejected(self) -> None:
        service = InvestigationService(known_engagement_ids={"eng-real"})
        with pytest.raises(InvestigationError, match="Unknown engagement"):
            service.create_investigation(engagement_id="eng-ghost", title="Ghost")

    def test_known_engagement_is_accepted(self) -> None:
        service = InvestigationService(known_engagement_ids={"eng-real"})
        investigation = service.create_investigation(engagement_id="eng-real", title="Real")
        assert investigation.engagement_id == "eng-real"

    def test_unbound_service_accepts_any_engagement(self) -> None:
        """With no allowlist injected the check is inert — used by unit tests."""
        service = InvestigationService()
        assert service.create_investigation(engagement_id="anything", title="T")


class TestRecoveryPaths:
    """Dead ends that an operator should be able to work out of."""

    def test_insufficient_seed_can_retry_after_more_seeds(
        self, service: InvestigationService
    ) -> None:
        investigation = _at(service, S.INSUFFICIENT_SEED)
        service.transition(investigation, S.SEED_RESOLUTION)
        assert investigation.status is S.SEED_RESOLUTION

    def test_ambiguous_identity_can_retry_resolution(
        self, service: InvestigationService
    ) -> None:
        investigation = _at(service, S.AMBIGUOUS_IDENTITY)
        service.transition(investigation, S.IDENTITY_RESOLUTION)
        assert investigation.status is S.IDENTITY_RESOLUTION

    def test_budget_exhausted_can_be_paused_for_review(
        self, service: InvestigationService
    ) -> None:
        investigation = _at(service, S.BUDGET_EXHAUSTED)
        service.transition(investigation, S.PAUSED)
        assert investigation.status is S.PAUSED


class TestTransitionTableIntegrity:
    """Guard the table itself against drift."""

    def test_every_status_has_an_entry(self) -> None:
        assert set(ALLOWED_TRANSITIONS) == set(S)

    def test_terminal_states_declare_no_successors(self) -> None:
        for terminal in TERMINAL_STATES:
            assert ALLOWED_TRANSITIONS[terminal] == frozenset()

    def test_every_target_is_a_real_status(self) -> None:
        for targets in ALLOWED_TRANSITIONS.values():
            assert targets <= set(S)

    def test_can_transition_matches_transition(self, service: InvestigationService) -> None:
        investigation = service.create_investigation(engagement_id="eng-1", title="Q")
        assert service.can_transition(investigation, S.SEED_RESOLUTION)
        assert not service.can_transition(investigation, S.COMPLETED)


class TestSeedMutability:
    """Seeds feed identity resolution and freeze once identity is settled."""

    def test_seeds_frozen_after_identity_confirmed(
        self, service: InvestigationService
    ) -> None:
        from osint_profiler.core.models import Seed, SeedType

        investigation = _at(service, S.IDENTITY_CONFIRMED)
        with pytest.raises(InvestigationError, match="no longer be added"):
            service.add_seed(
                investigation, Seed(id="s", seed_type=SeedType.EMAIL, value="a@example.com")
            )
