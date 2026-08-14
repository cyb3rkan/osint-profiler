"""What a run of the investigation pipeline produced.

Everything the orchestrator does is recorded here rather than inferred later
from the graph, and the reason is that the graph cannot distinguish the
outcomes that matter most to an operator. An investigation that found three
things because that is all there was looks identical, in the graph, to one that
found three things because a collector broke, or because the budget ran out
after the first phase, or because the intelligence gate refused to open.

Those are four different results and only one of them is a finding. So a run
carries:

**Which phase it reached, and why it stopped there.** A run that ended at
DISCOVERY because it was told to is a partial investigation. One that ended
there because the budget expired is a truncated one. The state machine records
the phase; `StopReason` records the difference.

**What each phase actually did.** Counted, so "the graph gained two nodes"
cannot be confused with "two collectors ran and one failed".

**What failed.** Carried, never swallowed. A collector that errored costs its
own results and nothing else — but silently, it also costs the operator any
chance of noticing that a whole source went missing.

The one rule the module enforces on itself: **a run reports what happened, not
what it concluded.** Findings live in the graph and the report; this is the
record of the work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.budget.model import BudgetReport
from osint_profiler.core.models import InvestigationStatus


class Phase(StrEnum):
    """One step of the pipeline.

    Named for what the step does rather than for the lifecycle state it sits
    in, because two phases can share a state: expansion and re-collection both
    happen in EXPANSION, and an operator reading a run log needs them apart.
    """

    #: Score the seeds and decide whether the gate opens.
    SEED_RESOLUTION = "seed_resolution"
    #: Establish that the seeds describe one person.
    IDENTITY_RESOLUTION = "identity_resolution"
    #: Run the collectors.
    DISCOVERY = "discovery"
    #: Turn observations into entities and relations.
    CORRELATION = "correlation"
    #: Follow the leads worth following.
    EXPANSION = "expansion"
    #: Look for what the picture is missing.
    VERIFICATION = "verification"
    #: Derive gaps, conflicts and the timeline.
    ANALYSIS = "analysis"


class StopReason(StrEnum):
    """Why a run ended where it did.

    The distinction between these is the difference between a finished
    investigation and a truncated one, and nothing in the resulting graph
    records it.
    """

    #: Ran every phase it was asked to.
    COMPLETED = "completed"
    #: Stopped at the phase the operator named.
    REACHED_REQUESTED_PHASE = "reached_requested_phase"
    #: The seeds could not support confirming an identity.
    GATE_CLOSED = "gate_closed"
    #: A ceiling was reached.
    BUDGET_EXHAUSTED = "budget_exhausted"
    #: Nothing left worth doing.
    NOTHING_LEFT = "nothing_left"
    #: Something went wrong that the run could not continue past.
    FAILED = "failed"


#: Phases that reason over what is already held rather than adding to it.
#: They produce no entities by design, so an empty count is the expected
#: result and must not read as a failure.
ANALYTIC_PHASES: frozenset[Phase] = frozenset(
    {
        Phase.SEED_RESOLUTION,
        Phase.IDENTITY_RESOLUTION,
        Phase.VERIFICATION,
        Phase.ANALYSIS,
    }
)


@dataclass(slots=True)
class PhaseResult:
    """What one phase did.

    `notes` carries anything an operator would want in a run log — which
    collectors ran, how many leads were pruned, why the gate held. Kept as
    prose because the useful detail differs per phase and a schema wide enough
    for all of them would be mostly empty columns.
    """

    phase: Phase
    #: Whether the phase did its work. A phase that ran and found nothing
    #: succeeded; one that could not run did not.
    succeeded: bool = True
    #: Evidence this phase produced.
    evidence_count: int = 0
    #: Entities and relations this phase added.
    entities_added: int = 0
    relations_added: int = 0
    #: Leads this phase decided to follow.
    leads_followed: int = 0
    duration_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    #: Failures inside the phase that did not stop it — a collector that
    #: errored while others succeeded. Carried so a source going missing is
    #: visible rather than showing up as a thin result.
    failures: list[str] = field(default_factory=list)
    #: Why the phase could not run at all, when it could not.
    skipped_reason: str = ""

    @property
    def was_skipped(self) -> bool:
        return bool(self.skipped_reason)

    @property
    def produced_anything(self) -> bool:
        return bool(
            self.evidence_count or self.entities_added or self.relations_added
        )

    def describe(self) -> str:
        if self.was_skipped:
            return f"{self.phase.value}: skipped — {self.skipped_reason}"

        parts = []
        if self.evidence_count:
            parts.append(f"{self.evidence_count} evidence")
        if self.entities_added:
            parts.append(f"{self.entities_added} entities")
        if self.relations_added:
            parts.append(f"{self.relations_added} relations")
        if self.leads_followed:
            parts.append(f"{self.leads_followed} leads followed")

        if parts:
            return f"{self.phase.value}: {', '.join(parts)}"

        # A phase whose whole job is to reason over what is already held adds
        # no entities by design. Reporting that as "nothing new" reads as a
        # failure, and an operator who believes the analysis did not run will
        # mistrust the conflicts and gaps it actually produced.
        if self.phase in ANALYTIC_PHASES:
            return f"{self.phase.value}: done"
        return f"{self.phase.value}: nothing new"


@dataclass(slots=True)
class RunResult:
    """Everything one pass through the pipeline did.

    Deliberately not a success/failure boolean. A run that stopped early
    because the budget expired did real work and should not be reported as a
    failure; one that completed every phase and found nothing did not fail
    either. `stop_reason` is what an operator actually needs.
    """

    investigation_id: str
    stop_reason: StopReason = StopReason.COMPLETED
    #: The lifecycle state the investigation ended in.
    final_status: InvestigationStatus = InvestigationStatus.CREATED
    phases: list[PhaseResult] = field(default_factory=list)
    budget: BudgetReport | None = None
    duration_seconds: float = 0.0
    #: What stopped the run, when something did.
    error: str = ""
    #: Notes about the run itself rather than about any one phase — which
    #: phases were skipped as already done, where a pause resumed from. A
    #: resumed run and a fresh one otherwise look identical in the output, and
    #: the difference is exactly what an operator needs to see: one of them did
    #: not re-collect anything.
    notes: list[str] = field(default_factory=list)

    @property
    def completed(self) -> bool:
        """Whether the run got through everything it set out to do."""
        return self.stop_reason in (
            StopReason.COMPLETED,
            StopReason.REACHED_REQUESTED_PHASE,
            StopReason.NOTHING_LEFT,
        )

    @property
    def was_truncated(self) -> bool:
        """Whether the run stopped short of what it was asked to do.

        Distinct from failure: a truncated run's findings are real, they are
        just incomplete, and reporting them as a complete picture is the
        misreading this property exists to prevent.
        """
        return self.stop_reason in (
            StopReason.BUDGET_EXHAUSTED,
            StopReason.GATE_CLOSED,
        )

    @property
    def evidence_count(self) -> int:
        return sum(phase.evidence_count for phase in self.phases)

    @property
    def entities_added(self) -> int:
        return sum(phase.entities_added for phase in self.phases)

    @property
    def relations_added(self) -> int:
        return sum(phase.relations_added for phase in self.phases)

    @property
    def failures(self) -> list[str]:
        """Every failure across every phase, so none is buried in a phase log."""
        return [note for phase in self.phases for note in phase.failures]

    @property
    def phases_run(self) -> list[PhaseResult]:
        return [phase for phase in self.phases if not phase.was_skipped]

    def phase(self, phase: Phase) -> PhaseResult | None:
        return next((item for item in self.phases if item.phase is phase), None)

    def reached(self, phase: Phase) -> bool:
        """Whether a phase ran, as opposed to being skipped or never reached."""
        found = self.phase(phase)
        return found is not None and not found.was_skipped
