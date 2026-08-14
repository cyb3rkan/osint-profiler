"""Investigation state machine.

The lifecycle is deliberately explicit: every legal move is declared in
`ALLOWED_TRANSITIONS`, and anything not declared is refused. Pausing remembers
the state it interrupted so that resuming cannot be used to skip phases.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from uuid import uuid4

from osint_profiler.core.models import (
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Seed,
    StateTransition,
)
from osint_profiler.core.scoring.seed_strength import SeedStrengthScorer

_S = InvestigationStatus

#: States in which the investigation is finished and cannot move again.
TERMINAL_STATES: frozenset[InvestigationStatus] = frozenset(
    {_S.COMPLETED, _S.CANCELLED}
)

#: States in which new seeds may still be supplied.
#:
#: INSUFFICIENT_SEED belongs here even though it is where a run stopped. The
#: freeze exists to protect a *confirmed* identity from a late seed that would
#: silently invalidate it — and in this state nothing was confirmed. The gate
#: refused precisely because the seeds were too thin, and it names the ones
#: that would help. Refusing to accept them afterwards would make that advice
#: unfollowable and force an operator to recreate the investigation to act on
#: the tool's own suggestion.
SEED_MUTABLE_STATES: frozenset[InvestigationStatus] = frozenset(
    {
        _S.CREATED,
        _S.SEED_RESOLUTION,
        _S.IDENTITY_RESOLUTION,
        _S.INSUFFICIENT_SEED,
    }
)

#: States an investigation may be paused from and resumed back into.
PAUSABLE_STATES: frozenset[InvestigationStatus] = frozenset(
    {
        _S.IDENTITY_CONFIRMED,
        _S.DISCOVERY,
        _S.CORRELATION,
        _S.EXPANSION,
        _S.VERIFICATION,
        _S.ANALYSIS,
    }
)

#: The forward lifecycle. PAUSED is handled separately because its legal
#: successor depends on where it was entered from.
ALLOWED_TRANSITIONS: Mapping[InvestigationStatus, frozenset[InvestigationStatus]] = (
    MappingProxyType(
        {
            _S.CREATED: frozenset({_S.SEED_RESOLUTION, _S.INSUFFICIENT_SEED, _S.CANCELLED}),
            _S.SEED_RESOLUTION: frozenset(
                {
                    _S.IDENTITY_RESOLUTION,
                    _S.INSUFFICIENT_SEED,
                    _S.AMBIGUOUS_IDENTITY,
                    _S.FAILED,
                    _S.CANCELLED,
                }
            ),
            _S.IDENTITY_RESOLUTION: frozenset(
                {
                    _S.IDENTITY_CONFIRMED,
                    _S.AMBIGUOUS_IDENTITY,
                    _S.INSUFFICIENT_SEED,
                    _S.FAILED,
                    _S.CANCELLED,
                }
            ),
            _S.IDENTITY_CONFIRMED: frozenset(
                {_S.DISCOVERY, _S.PAUSED, _S.BUDGET_EXHAUSTED, _S.FAILED, _S.CANCELLED}
            ),
            _S.DISCOVERY: frozenset(
                {_S.CORRELATION, _S.PAUSED, _S.BUDGET_EXHAUSTED, _S.FAILED, _S.CANCELLED}
            ),
            _S.CORRELATION: frozenset(
                {
                    _S.EXPANSION,
                    _S.VERIFICATION,
                    _S.PAUSED,
                    _S.BUDGET_EXHAUSTED,
                    _S.FAILED,
                    _S.CANCELLED,
                }
            ),
            _S.EXPANSION: frozenset(
                {
                    _S.CORRELATION,
                    _S.VERIFICATION,
                    _S.PAUSED,
                    _S.BUDGET_EXHAUSTED,
                    _S.FAILED,
                    _S.CANCELLED,
                }
            ),
            _S.VERIFICATION: frozenset(
                {_S.ANALYSIS, _S.PAUSED, _S.BUDGET_EXHAUSTED, _S.FAILED, _S.CANCELLED}
            ),
            _S.ANALYSIS: frozenset({_S.COMPLETED, _S.PAUSED, _S.FAILED, _S.CANCELLED}),
            # Dead ends: an operator may still cancel, or reopen a budget stop
            # once the ceiling is raised.
            _S.INSUFFICIENT_SEED: frozenset({_S.SEED_RESOLUTION, _S.CANCELLED}),
            _S.AMBIGUOUS_IDENTITY: frozenset({_S.IDENTITY_RESOLUTION, _S.CANCELLED}),
            _S.BUDGET_EXHAUSTED: frozenset({_S.PAUSED, _S.CANCELLED}),
            _S.FAILED: frozenset({_S.CANCELLED}),
            _S.PAUSED: frozenset(),  # resolved dynamically — see _allowed_targets
            _S.COMPLETED: frozenset(),
            _S.CANCELLED: frozenset(),
        }
    )
)


class InvestigationError(ValueError):
    """Raised when an investigation request or transition is invalid."""


class IllegalTransitionError(InvestigationError):
    """Raised when a lifecycle move is not permitted from the current state."""


class IntelligenceGateError(InvestigationError):
    """Raised when seeds are too weak to confirm an identity.

    This is the guard that stops a broad automated search from starting on a
    common name, which would collect information about the wrong people.
    """


@dataclass(slots=True)
class InvestigationService:
    """Investigation lifecycle manager.

    `known_engagement_ids` is the set of engagements this service will accept
    work for. It is injected rather than looked up so the state machine stays
    testable without a database.
    """

    investigations: dict[str, Investigation] = field(default_factory=dict)
    known_engagement_ids: set[str] | None = None
    enforce_intelligence_gate: bool = True

    def create_investigation(
        self,
        *,
        engagement_id: str,
        title: str,
        depth: InvestigationDepth = InvestigationDepth.STANDARD,
    ) -> Investigation:
        """Create a new investigation in the initial state.

        The engagement must exist: it carries the authorization and scope that
        govern everything the investigation is later allowed to do.
        """
        if not engagement_id.strip():
            raise InvestigationError("Engagement ID is required")
        if not title.strip():
            raise InvestigationError("Title is required")

        if self.known_engagement_ids is not None and engagement_id not in self.known_engagement_ids:
            raise InvestigationError(
                f"Unknown engagement {engagement_id!r}; "
                "an investigation must run inside an existing engagement"
            )

        investigation = Investigation(
            id=str(uuid4()),
            engagement_id=engagement_id.strip(),
            title=title.strip(),
            depth=depth,
        )
        self.investigations[investigation.id] = investigation
        return investigation

    def add_seed(self, investigation: Investigation, seed: Seed) -> Investigation:
        """Attach a seed to an investigation.

        Seeds are inputs to identity resolution, so they are frozen once the
        identity has been settled — otherwise a late seed could silently
        invalidate a confirmed identity.
        """
        if investigation.status not in SEED_MUTABLE_STATES:
            raise InvestigationError(
                f"Seeds can no longer be added in state {investigation.status.value}"
            )

        investigation.seeds.append(seed)
        return investigation

    def transition(
        self,
        investigation: Investigation,
        status: InvestigationStatus,
        *,
        reason: str = "",
    ) -> Investigation:
        """Move the investigation to `status` if the move is legal.

        Every accepted move is appended to the investigation's history.
        """
        current = investigation.status

        if current in TERMINAL_STATES:
            raise IllegalTransitionError(
                f"Investigation is {current.value} and cannot transition further"
            )

        if status not in self._allowed_targets(investigation):
            raise IllegalTransitionError(
                f"Illegal transition from {current.value} to {status.value}"
            )

        if status is _S.IDENTITY_CONFIRMED and self.enforce_intelligence_gate:
            self._assert_gate_open(investigation)

        if status is _S.PAUSED:
            investigation.paused_from = current
        elif current is _S.PAUSED:
            investigation.paused_from = None

        investigation.status = status
        investigation.history.append(
            StateTransition(from_status=current, to_status=status, reason=reason)
        )
        return investigation

    def pause(self, investigation: Investigation, *, reason: str = "") -> Investigation:
        """Pause an in-flight investigation, remembering where it stopped."""
        return self.transition(investigation, _S.PAUSED, reason=reason)

    def resume(self, investigation: Investigation, *, reason: str = "") -> Investigation:
        """Resume a paused investigation into the state it was paused from."""
        if investigation.status is not _S.PAUSED:
            raise InvestigationError(
                f"Cannot resume an investigation in state {investigation.status.value}"
            )

        target = investigation.paused_from
        if target is None:
            raise InvestigationError("Paused investigation has no recorded resume point")

        return self.transition(investigation, target, reason=reason)

    def can_transition(
        self, investigation: Investigation, status: InvestigationStatus
    ) -> bool:
        """Return whether `status` is reachable from the current state."""
        if investigation.status in TERMINAL_STATES:
            return False
        return status in self._allowed_targets(investigation)

    def get_investigation(self, investigation_id: str) -> Investigation | None:
        """Return an investigation by identifier."""
        return self.investigations.get(investigation_id)

    def list_investigations(self, *, engagement_id: str | None = None) -> list[Investigation]:
        """Return investigations, optionally filtered by engagement."""
        values = list(self.investigations.values())
        if engagement_id is None:
            return values
        return [item for item in values if item.engagement_id == engagement_id]

    @staticmethod
    def _assert_gate_open(investigation: Investigation) -> None:
        """Refuse to confirm an identity the seeds cannot support."""
        result = SeedStrengthScorer().score(investigation.seeds)
        if result.opens_intelligence_mode:
            return

        detail = " ".join(result.reasons) or "Seed set is too weak."
        raise IntelligenceGateError(
            f"Seed strength {result.score:.2f} ({result.strength.value}) is below "
            f"the threshold for confirming an identity. {detail}"
        )

    @staticmethod
    def _allowed_targets(investigation: Investigation) -> frozenset[InvestigationStatus]:
        """Return the legal successor states for the current state.

        PAUSED is the one state whose successors are not fixed: it may only
        return to the state it interrupted, so that resuming cannot be used to
        jump ahead in the lifecycle.
        """
        if investigation.status is not _S.PAUSED:
            return ALLOWED_TRANSITIONS.get(investigation.status, frozenset())

        targets = {_S.CANCELLED}
        if investigation.paused_from is not None:
            targets.add(investigation.paused_from)
        return frozenset(targets)
