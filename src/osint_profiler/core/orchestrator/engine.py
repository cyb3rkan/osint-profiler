"""Running the investigation pipeline end to end.

Every engine built so far decides one thing well. This one decides the order
they run in, what each hands the next, and — the part that carries the most
weight — when to stop. It adds no intelligence of its own: a bug here produces
a shorter or longer investigation, never a wrong one, and that separation is
deliberate.

Four rules govern the sequencing.

**The gate is not advisory.** Seed strength is checked before anything reaches
outward, and a closed gate ends the run. The whole point of the gate is that a
broad automated search started from a common name collects information about
the wrong people, and an orchestrator that logged the refusal and proceeded
anyway would make it decorative.

**The budget is checked between phases as well as inside them.** The services
enforce their own ceilings, which stops individual calls. Checking here as well
stops the *next phase* from starting when there is nothing left to spend —
otherwise a run with an exhausted budget still pays the fixed cost of every
remaining phase to discover it can do nothing.

**A failure inside a phase is not a failure of the run.** Collectors are
adapters onto other people's systems. One broken adapter costs its own results;
the registry already isolates that, and this layer records it rather than
re-raising.

**State moves only through the state machine.** The orchestrator never assigns
`investigation.status` directly. Every move goes through the service so that an
illegal sequence is refused here exactly as it would be from the CLI, and the
history an operator later audits is complete.

The pipeline is a single pass. Adaptive re-expansion — collect, correlate,
expand, collect again — is what DEEP mode adds in a later phase; wiring the
loop before the single pass is trustworthy would make both hard to debug.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from osint_profiler.core.analysts.critic import Critic, CriticReport
from osint_profiler.core.analysts.evidence import AnalysisReport, EvidenceAnalyst
from osint_profiler.core.analysts.identity import IdentityAnalyst, IdentityReport
from osint_profiler.core.analysts.planner import PlanningAnalyst, PlanningReport
from osint_profiler.core.analysts.synthesis import Synthesis, synthesise
from osint_profiler.core.analysts.timeline import (
    TimelineAnalysisReport,
    TimelineAnalyst,
)
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.profiles import limits_for
from osint_profiler.core.collectors.base import CollectorContext, CollectorResult
from osint_profiler.core.collectors.factory import COLLECTOR_FACTORIES
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.contradiction.model import ContradictionReport
from osint_profiler.core.engagement.service import EngagementService
from osint_profiler.core.entities.resolver import EntityResolver, IdentityCandidate
from osint_profiler.core.evidence.service import EvidenceService
from osint_profiler.core.expansion.derive import leads_from_graph
from osint_profiler.core.expansion.engine import ExpansionEngine
from osint_profiler.core.expansion.follow import describe_hop, seed_from_lead
from osint_profiler.core.expansion.model import ExpansionPlan
from osint_profiler.core.expansion.scorer import (
    DEEP_EXPAND_THRESHOLD,
    EXPAND_THRESHOLD,
    LeadScorer,
)
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.graph.builder import BuildReport, build
from osint_profiler.core.graph.service import GraphSummary, KnowledgeGraph
from osint_profiler.core.investigation.service import (
    InvestigationError,
    InvestigationService,
)
from osint_profiler.core.models import (
    Engagement,
    Evidence,
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Seed,
    SeedType,
)
from osint_profiler.core.orchestrator.model import (
    Phase,
    PhaseResult,
    RunResult,
    StopReason,
)
from osint_profiler.core.providers.search.service import SearchService
from osint_profiler.core.scoring.seed_strength import SeedStrengthScorer
from osint_profiler.core.security.http_client import SecureHttpClient
from osint_profiler.core.visual.clues import VisualFindings
from osint_profiler.core.visual.correlate import apply, correlate, image_node_for

#: The order phases run in. Declared rather than implied by the code so the
#: sequence can be read in one place and asserted in a test.
PIPELINE: tuple[Phase, ...] = (
    Phase.SEED_RESOLUTION,
    Phase.IDENTITY_RESOLUTION,
    Phase.DISCOVERY,
    Phase.CORRELATION,
    Phase.EXPANSION,
    Phase.VERIFICATION,
    Phase.ANALYSIS,
)

#: Which lifecycle state each phase runs in. The orchestrator moves the
#: investigation into the state before the phase does its work, so an
#: investigation interrupted mid-phase is left in a state that says where it
#: was rather than where it had been.
STATE_BY_PHASE: dict[Phase, InvestigationStatus] = {
    Phase.SEED_RESOLUTION: InvestigationStatus.SEED_RESOLUTION,
    Phase.IDENTITY_RESOLUTION: InvestigationStatus.IDENTITY_RESOLUTION,
    Phase.DISCOVERY: InvestigationStatus.DISCOVERY,
    Phase.CORRELATION: InvestigationStatus.CORRELATION,
    Phase.EXPANSION: InvestigationStatus.EXPANSION,
    Phase.VERIFICATION: InvestigationStatus.VERIFICATION,
    Phase.ANALYSIS: InvestigationStatus.ANALYSIS,
}

#: Where a run resumes from, given the state it is currently in (§44).
#:
#: An investigation stopped part-way through — by `--until`, by a pause, by the
#: budget — is sitting in the state of the last phase it entered. Restarting
#: the pipeline from the top would ask the state machine to move it backwards,
#: which it correctly refuses, and the run fails with the work already done
#: still on disk. So a resume starts at the phase *after* the one the state
#: names.
#:
#: `IDENTITY_CONFIRMED` is the exception in the other direction: it is the
#: outcome of identity resolution rather than a phase's own state, so a run
#: resuming from it starts at discovery.
#:
#: Terminal and pre-flight states are absent on purpose. A run from `CREATED`
#: starts at the beginning, and one from `COMPLETED` or `FAILED` has nowhere
#: to resume to — the caller decides what to do about those, not this table.
RESUME_AFTER: dict[InvestigationStatus, Phase] = {
    InvestigationStatus.SEED_RESOLUTION: Phase.IDENTITY_RESOLUTION,
    InvestigationStatus.IDENTITY_RESOLUTION: Phase.DISCOVERY,
    InvestigationStatus.IDENTITY_CONFIRMED: Phase.DISCOVERY,
    InvestigationStatus.DISCOVERY: Phase.CORRELATION,
    InvestigationStatus.CORRELATION: Phase.EXPANSION,
    InvestigationStatus.EXPANSION: Phase.VERIFICATION,
    InvestigationStatus.VERIFICATION: Phase.ANALYSIS,
}

#: States a run starts over from, rather than resuming into.
#:
#: `CREATED` has done nothing yet. `INSUFFICIENT_SEED` and `BUDGET_EXHAUSTED`
#: are gates the operator has already acted on to get here — they added a seed
#: or raised the ceiling — and what they need is the run that was refused,
#: from the top. Re-running seed resolution is the point in both cases: it is
#: the check that was failing.
_RESTART_STATES: frozenset[InvestigationStatus] = frozenset(
    {
        InvestigationStatus.CREATED,
        InvestigationStatus.INSUFFICIENT_SEED,
        InvestigationStatus.BUDGET_EXHAUSTED,
    }
)


@dataclass(slots=True)
class OrchestratorContext:
    """Everything a run may use.

    Injected wholesale rather than constructed inside the orchestrator so a
    test can hand it fakes, and so no phase can quietly build an unguarded
    HTTP client or a budget-free search service.
    """

    engagement: Engagement
    investigations: InvestigationService
    collectors: CollectorRegistry = field(default_factory=CollectorRegistry)
    evidence: EvidenceService = field(default_factory=EvidenceService)
    engagements: EngagementService = field(default_factory=EngagementService)
    http: SecureHttpClient | None = None
    search: SearchService | None = None
    budget: BudgetEngine | None = None


class InvestigationOrchestrator:
    """Runs an investigation through the pipeline, once."""

    def __init__(
        self,
        context: OrchestratorContext,
        *,
        gap_engine: GapEngine | None = None,
        contradictions: ContradictionEngine | None = None,
        resolver: EntityResolver | None = None,
        analyst: EvidenceAnalyst | None = None,
        identity_analyst: IdentityAnalyst | None = None,
        timeline_analyst: TimelineAnalyst | None = None,
        planning_analyst: PlanningAnalyst | None = None,
        critic: Critic | None = None,
    ) -> None:
        self.context = context
        self.gaps = gap_engine or GapEngine()
        self.contradictions = contradictions or ContradictionEngine()
        self.resolver = resolver or EntityResolver()
        #: Optional. None means no model reads the evidence, which is the
        #: ordinary state of a BYOK platform and costs inferences rather than
        #: the run.
        self.analyst = analyst
        #: Optional, and separate from `analyst`: this one reads identities
        #: rather than evidence, and its output sits beside `resolver`'s
        #: verdict without replacing it (§38).
        self.identity_analyst = identity_analyst
        #: Optional. Reads the conflicts the contradiction engine left
        #: undated, and records what it read beside them (§39).
        self.timeline_analyst = timeline_analyst
        #: Optional. Suggests public sources the evidence points at, which
        #: the gap rules cannot see. Suggests only — §40 keeps the budget
        #: engine authoritative over what actually runs.
        self.planning_analyst = planning_analyst
        #: Not optional, unlike the analysts above. §37 makes the critic
        #: mandatory, and its rule checks need no provider — so a run
        #: always reviews what it concluded, with or without a model.
        self.critic = critic or Critic()
        #: What discovery collected, kept for the phases that need more than
        #: the evidence records carry. Image clues are the case: every kind but
        #: the file hash stores as a plain observation, so a location and a
        #: camera model are indistinguishable once written to evidence.
        self._collected: list[CollectorResult] = []
        #: Produced in correlation, read a phase later by the synthesis.
        self._identity_report: IdentityReport | None = None
        #: The analysts' output, joined (§42). Populated by the analysis phase
        #: and left for a caller to read: the notes carry a summary line, but a
        #: report or a dashboard needs the claims themselves.
        self.synthesis: Synthesis = Synthesis()

    async def run(
        self,
        investigation: Investigation,
        *,
        until: Phase | None = None,
    ) -> RunResult:
        """Run the pipeline from where the investigation currently stands.

        §44: a run that stopped part-way resumes rather than restarting. The
        investigation's state says which phase it last entered, and the work of
        the phases before it is already on disk — re-running them would refetch
        every source at the operator's expense and, worse, would ask the state
        machine to move backwards, which it refuses. Before this, a partially
        run investigation could not be continued at all: the second run failed
        on an illegal transition and left the evidence stranded.

        Never raises for anything a run can survive. A collector failing, a
        provider being absent, the budget running out — all of those are
        recorded in the result, because a caller forced to catch exceptions
        for ordinary outcomes will end up catching real errors with them.
        """
        started = time.monotonic()
        budget = self.context.budget or BudgetEngine(limits_for(investigation.depth))

        result = RunResult(
            investigation_id=investigation.id,
            final_status=investigation.status,
        )

        pipeline = self._remaining(investigation, result)
        if not pipeline:
            result.stop_reason = StopReason.NOTHING_LEFT
            self._settle(investigation, result, budget)
            result.duration_seconds = time.monotonic() - started
            result.budget = budget.report()
            result.final_status = investigation.status
            return result

        for phase in pipeline:
            stop = self._should_stop(phase, budget, until)
            if stop is not None:
                result.stop_reason = stop
                break

            try:
                self._enter(investigation, phase)
            except InvestigationError as exc:
                # An illegal move means the investigation is not where this
                # pipeline expects it. Refusing is right; hiding it is not.
                result.stop_reason = StopReason.FAILED
                result.error = str(exc)
                break

            outcome = await self._run_phase(phase, investigation, budget)
            result.phases.append(outcome)

            if not outcome.succeeded:
                result.stop_reason = (
                    StopReason.GATE_CLOSED
                    if phase is Phase.SEED_RESOLUTION
                    else StopReason.FAILED
                )
                result.error = outcome.skipped_reason
                break

            if until is not None and phase is until:
                result.stop_reason = StopReason.REACHED_REQUESTED_PHASE
                break

        self._settle(investigation, result, budget)
        result.duration_seconds = time.monotonic() - started
        result.budget = budget.report()
        result.final_status = investigation.status
        return result

    # -- sequencing --------------------------------------------------------

    def _remaining(
        self, investigation: Investigation, result: RunResult
    ) -> tuple[Phase, ...]:
        """The phases still to run, given where the investigation stands (§44).

        A paused investigation is resumed first — it has to re-enter the state
        it was paused from before anything can decide what comes next, and the
        service is the only thing allowed to make that move.

        Returns an empty tuple when there is nothing left. That is a real
        outcome rather than an error: an operator re-running a finished
        investigation should be told it is finished, not handed a failure.
        """
        service = self.context.investigations

        if investigation.status is InvestigationStatus.PAUSED:
            resumed_from = investigation.paused_from
            try:
                service.resume(investigation, reason="orchestrator: resuming a pause")
            except InvestigationError as exc:
                # A pause with no recorded resume point. Reported rather than
                # guessed at: picking a phase for it would restart collection
                # somewhere the operator never asked for.
                result.error = str(exc)
                return ()

            if resumed_from is not None:
                result.notes.append(f"resumed from {resumed_from.value}")

        status = investigation.status

        if status in _RESTART_STATES:
            return PIPELINE

        resume_at = RESUME_AFTER.get(status)
        if resume_at is None:
            # Terminal, or a gate state the operator has to act on. Neither is
            # this method's call to override.
            result.error = f"nothing to run from state {status.value}"
            return ()

        index = PIPELINE.index(resume_at)
        remaining = PIPELINE[index:]

        if index:
            done = ", ".join(phase.value for phase in PIPELINE[:index])
            result.notes.append(f"resuming at {resume_at.value}; already done: {done}")

        return remaining

    def _should_stop(
        self, phase: Phase, budget: BudgetEngine, until: Phase | None
    ) -> StopReason | None:
        """Whether the next phase should start at all.

        Checked between phases as well as inside them: a run with nothing left
        to spend should not pay the fixed cost of every remaining phase to
        discover it can do nothing.
        """
        del until  # handled after the phase runs, so the phase still executes
        if budget.is_exhausted() and phase not in _FREE_PHASES:
            return StopReason.BUDGET_EXHAUSTED
        return None

    def _enter(self, investigation: Investigation, phase: Phase) -> None:
        """Move the investigation into the state this phase runs in.

        Always through the service. Assigning the status directly would skip
        the transition rules and leave a history an audit cannot trust.
        """
        target = STATE_BY_PHASE[phase]
        if investigation.status is target:
            return
        self.context.investigations.transition(
            investigation, target, reason=f"orchestrator: {phase.value}"
        )

    def _settle(
        self, investigation: Investigation, result: RunResult, budget: BudgetEngine
    ) -> None:
        """Put the investigation into the state its outcome calls for."""
        service = self.context.investigations

        if result.stop_reason is StopReason.BUDGET_EXHAUSTED:
            if service.can_transition(investigation, InvestigationStatus.BUDGET_EXHAUSTED):
                service.transition(
                    investigation,
                    InvestigationStatus.BUDGET_EXHAUSTED,
                    reason="orchestrator: budget ceiling reached",
                )
            return

        if result.stop_reason is StopReason.GATE_CLOSED:
            if service.can_transition(investigation, InvestigationStatus.INSUFFICIENT_SEED):
                service.transition(
                    investigation,
                    InvestigationStatus.INSUFFICIENT_SEED,
                    reason="orchestrator: seeds cannot support an identity",
                )
            return

        if result.stop_reason is StopReason.FAILED:
            if service.can_transition(investigation, InvestigationStatus.FAILED):
                service.transition(
                    investigation, InvestigationStatus.FAILED, reason=result.error
                )
            return

        if result.stop_reason is StopReason.COMPLETED and service.can_transition(
            investigation, InvestigationStatus.COMPLETED
        ):
            service.transition(
                investigation,
                InvestigationStatus.COMPLETED,
                reason="orchestrator: pipeline finished",
            )
        del budget

    async def _run_phase(
        self, phase: Phase, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Run one phase, converting any failure into a recorded outcome."""
        started = time.monotonic()
        handler = {
            Phase.SEED_RESOLUTION: self._seed_resolution,
            Phase.IDENTITY_RESOLUTION: self._identity_resolution,
            Phase.DISCOVERY: self._discovery,
            Phase.CORRELATION: self._correlation,
            Phase.EXPANSION: self._expansion,
            Phase.VERIFICATION: self._verification,
            Phase.ANALYSIS: self._analysis,
        }[phase]

        try:
            outcome = await handler(investigation, budget)
        except Exception as exc:
            # Deliberately broad. A bug in one phase must produce a recorded
            # failure rather than an exception the CLI turns into a traceback
            # over a half-finished investigation.
            outcome = PhaseResult(
                phase=phase,
                succeeded=False,
                skipped_reason=f"{type(exc).__name__}: {exc}",
            )

        outcome.duration_seconds = time.monotonic() - started
        return outcome

    # -- phases ------------------------------------------------------------

    async def _seed_resolution(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Score the seeds and decide whether the run may reach outward."""
        del budget
        result = PhaseResult(phase=Phase.SEED_RESOLUTION)

        scored = SeedStrengthScorer().score(investigation.seeds)
        result.notes.append(
            f"seed strength {scored.score:.2f} ({scored.strength.value})"
        )
        result.notes.extend(scored.reasons)

        if not scored.opens_intelligence_mode:
            # Not advisory. The gate exists because a broad search from a
            # common name profiles the wrong people, and a gate the
            # orchestrator logs and steps over is not a gate.
            result.succeeded = False
            result.skipped_reason = (
                f"seed strength {scored.score:.2f} is below the threshold for "
                "confirming an identity"
            )
            if scored.missing_useful_seeds:
                result.notes.append(
                    "would help: " + ", ".join(scored.missing_useful_seeds[:4])
                )

        return result

    async def _identity_resolution(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Confirm the seeds describe one person, then open intelligence mode."""
        del budget
        result = PhaseResult(phase=Phase.IDENTITY_RESOLUTION)

        self.context.investigations.transition(
            investigation,
            InvestigationStatus.IDENTITY_CONFIRMED,
            reason="orchestrator: seeds support a single identity",
        )
        result.notes.append(
            f"identity confirmed from {len(investigation.seeds)} seed(s)"
        )
        return result

    async def _discovery(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Run the collectors and keep what they observed."""
        result = PhaseResult(phase=Phase.DISCOVERY)

        if not len(self.context.collectors):
            result.skipped_reason = "no collectors registered"
            result.notes.append(
                "nothing was collected; this is a configuration gap, not a finding"
            )
            return result

        http = self.context.http
        if http is not None and http.budget is None:
            # An unmetered client is one forgotten line away, and the run that
            # results looks identical to a metered one until the bill arrives.
            # Attaching the run's budget here means a caller cannot end up
            # with fetches that no ceiling counts.
            http.budget = budget
            result.notes.append("attached the run budget to an unmetered HTTP client")

        run = await self.context.collectors.run(self._collector_context(investigation, budget))
        self._collected = list(run.results)

        for collected in run.results:
            if collected.error:
                result.failures.append(f"{collected.collector_name}: {collected.error}")
            elif collected.was_skipped:
                result.notes.append(
                    f"{collected.collector_name}: {collected.skipped_reason}"
                )

        gathered = run.evidence
        investigation.evidence.extend(gathered)
        result.evidence_count = len(gathered)
        result.notes.append(
            f"{len(run.succeeded)} of {len(run.results)} collectors produced results"
        )

        # Computed from the roster that actually ran, not from the depth's
        # nominal list: a caller may have narrowed it further, and naming the
        # depth's skips would omit exactly the ones they dropped.
        asked = set(self.context.collectors.names())
        not_run = [name for name in COLLECTOR_FACTORIES if name not in asked]
        if not_run:
            # A source never asked and one that found nothing are the same
            # shape in a report. Naming the first is what lets an operator
            # tell a narrow run from an empty subject.
            result.notes.append(f"not run: {', '.join(not_run)}")

        if run.all_failed:
            # Every collector failing usually means something shared is
            # broken — no network, no credentials — rather than each source
            # independently having nothing.
            result.notes.append(
                "every collector failed; check network access and provider keys"
            )

        return result

    async def _correlation(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Turn observations into the graph's entities and relations."""
        del budget
        result = PhaseResult(phase=Phase.CORRELATION)

        # Building the graph now includes the identifiers the collectors
        # observed — done inside the builder so that every reader of this
        # graph, this phase and every later CLI command alike, sees the same
        # one. Reporting it here is what turns a thin graph from a mystery
        # into a stated outcome.
        report = self._build(investigation)
        graph = report.graph
        ingested = report.ingested

        if ingested.nodes_added or ingested.non_identifying:
            result.notes.append(ingested.describe())
        if ingested.refused:
            # The graph refusing a claim is worth seeing, not swallowing.
            result.notes.append(
                f"{len(ingested.refused)} claim(s) the graph would not accept"
            )

        summary = graph.summary()
        result.entities_added = summary.node_count
        result.relations_added = summary.edge_count
        result.notes.append(describe_graph_note(summary))

        if summary.isolated_nodes:
            # A node nothing connects to is usually a collector producing
            # observations that never got tied to the subject.
            result.notes.append(
                f"{summary.isolated_nodes} node(s) are not connected to anything"
            )

        self._correlate_images(graph, result)
        await self._compare_identities(investigation, result)

        return result

    async def _compare_identities(
        self, investigation: Investigation, result: PhaseResult
    ) -> None:
        """Put the identity candidates to a model, beside the resolver's verdict.

        §38: the resolver decides and the model offers a second opinion. What
        an operator reads is the disagreements — the resolver is deliberately
        cautious and a model is deliberately not, so the pairs they read
        differently are where a missed link or an invented one lives.
        """
        if self.identity_analyst is None:
            return

        candidates = self._identity_candidates(investigation)
        if len(candidates) < 2:
            return

        report = await self.identity_analyst.analyze(
            candidates, list(investigation.evidence)
        )

        # Held for the synthesis, which runs a phase later: identity is settled
        # during correlation but belongs in the joined reading with the rest.
        self._identity_report = report

        if not report.opinions and report.failed:
            result.notes.append(report.describe())
            return
        if not report.opinions:
            return

        result.notes.append(report.describe())

        for opinion in report.disagreements[:3]:
            # Named individually rather than counted: a disagreement is only
            # actionable if a reader can see which pair it was about.
            result.notes.append(opinion.describe())

    @staticmethod
    def _identity_candidates(investigation: Investigation) -> list[IdentityCandidate]:
        """Group the run's evidence into the identities it might describe.

        Grouped by source, because that is what a candidate is here: one
        source's account of a person. Two sources agreeing is exactly the
        question the resolver and the model are being asked.
        """
        by_source: dict[str, list[Evidence]] = {}
        for item in investigation.evidence:
            key = item.source_url or item.source_type
            by_source.setdefault(key, []).append(item)

        return [
            IdentityCandidate.from_evidence(key, items)
            for key, items in by_source.items()
        ]

    def _correlate_images(
        self, graph: KnowledgeGraph, result: PhaseResult
    ) -> None:
        """Match what the images carried against what the graph already holds.

        Correlation only ever agrees with something already present: an image
        naming a place nobody has heard of produces a lead, not a node. Letting
        a photograph mint entities would let one unverified file populate a
        graph nobody corroborated.
        """
        added = 0
        refused = 0
        leads = 0

        for collected in self._collected:
            findings_list = collected.metadata.get("findings")
            if not isinstance(findings_list, list):
                continue

            citations = collected.metadata.get("clue_evidence_ids")
            citations = citations if isinstance(citations, dict) else {}

            for findings in findings_list:
                if not isinstance(findings, VisualFindings):
                    continue

                report = correlate(findings, graph)
                leads += len(report.unmatched)

                evidence_ids = citations.get(findings.source, {})
                image_node = image_node_for(
                    findings.source, list(evidence_ids.values()), graph
                )
                if image_node is None:
                    continue

                applied = apply(
                    report, graph, image_node, evidence_ids=evidence_ids
                )
                added += applied.edges_added
                refused += len(applied.refused)

        if added:
            result.relations_added += added
            result.notes.append(
                f"{added} image correlation(s) matched the existing graph"
            )
        if refused:
            # Reported rather than swallowed: a correlation that vanished
            # silently looks exactly like one that was never found.
            result.notes.append(f"{refused} image correlation(s) could not be cited")
        if leads:
            # Not nodes. An image that named something unknown is a lead for
            # the expansion engine to weigh, not an entity.
            result.notes.append(
                f"{leads} image clue(s) pointed somewhere the graph has not been"
            )

    async def _expansion(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Follow what is worth following, hop by hop, until the depth runs out.

        §43: DEEP is a deeper investigation, not a larger allowance. Before
        this loop existed the phase planned a hop and then returned — every
        depth collected exactly what the operator's own seeds produced, and
        DEEP differed from STANDARD only in ceilings nothing ever reached.

        Each round re-plans against the graph the previous round produced,
        rather than working a queue built once at the start. A lead is worth
        following because of what is currently known, and what is known
        changes with every hop — a queue frozen before the first fetch would
        be answering a question the run has already moved past.
        """
        result = PhaseResult(phase=Phase.EXPANSION)

        limits = limits_for(investigation.depth)
        is_deep = investigation.depth is InvestigationDepth.DEEP
        engine = ExpansionEngine(
            scorer=LeadScorer(
                max_depth=limits.max_depth,
                # §43: DEEP follows leads a shallower run leaves. Only the
                # threshold moves — the disqualifications that keep a run on
                # its subject apply at every depth.
                expand_threshold=(
                    DEEP_EXPAND_THRESHOLD if is_deep else EXPAND_THRESHOLD
                ),
            ),
            budget=budget,
            in_scope=lambda target: self.context.engagements.is_in_scope(
                self.context.engagement, target
            ),
        )

        # Seeded with what the operator supplied, so the first hop does not
        # re-collect the ground the discovery phase already covered.
        seen: set[str] = {
            f"{seed.seed_type.value}:{seed.value.strip().lower()}"
            for seed in investigation.seeds
        }
        rounds = max(1, limits.max_depth or 1)

        if is_deep:
            # Stated, not silent. A run following weaker leads than the default
            # is a thing the operator asked for, and one they must be able to
            # see in the output when they read what it concluded.
            result.notes.append(
                f"deep: following leads from {DEEP_EXPAND_THRESHOLD:.2f} "
                f"(standard is {EXPAND_THRESHOLD:.2f}), up to {rounds} hop(s)"
            )

        for hop in range(1, rounds + 1):
            plan = engine.plan(leads_from_graph(self._graph(investigation)))

            if hop == 1:
                # Reported once, from the first round: the later rounds' counts
                # are about a graph this run itself produced, and adding them
                # here would read as leads the evidence offered.
                result.notes.append(
                    f"{plan.considered} lead(s) considered, "
                    f"{len(plan.expand)} worth following"
                )
                for reason, count in plan.pruned_by_reason().items():
                    result.notes.append(f"{count} pruned: {reason.value}")
                if plan.deferred:
                    result.notes.append(
                        f"{len(plan.deferred)} lead(s) deferred — "
                        "the budget could not cover them"
                    )

            followed = await self._follow(investigation, plan, budget, seen, result)
            result.leads_followed += followed

            if not followed:
                # Nothing new to act on. Stopping here rather than burning the
                # remaining rounds on a graph that will not change.
                if hop < rounds:
                    result.notes.append(
                        f"expansion settled after {hop} hop(s) of {rounds} allowed"
                    )
                break

            if budget.is_exhausted():
                result.notes.append(
                    f"expansion stopped after {hop} hop(s): the budget ran out"
                )
                break

        return result

    async def _follow(
        self,
        investigation: Investigation,
        plan: ExpansionPlan,
        budget: BudgetEngine,
        seen: set[str],
        result: PhaseResult,
    ) -> int:
        """Collect from the leads this round chose. Returns how many ran.

        The seeds built here are handed to the collectors and then dropped.
        They are never written onto the investigation: `Seed` carries no
        provenance, so a derived one stored beside the operator's would be
        indistinguishable from an assertion they made — and the seed list is
        what the strength gate reads. What survives is the evidence, which
        cites the source it came from.
        """
        if not len(self.context.collectors):
            return 0

        fresh: list[Seed] = []
        for scored in plan.expand:
            seed = seed_from_lead(scored.lead)
            if seed is None:
                continue

            key = f"{seed.seed_type.value}:{seed.value.strip().lower()}"
            if key in seen:
                continue

            seen.add(key)
            fresh.append(seed)
            result.notes.append(describe_hop(scored.lead))

        if not fresh:
            return 0

        context = self._collector_context(investigation, budget)
        # The derived seeds only — not the operator's. Re-running the original
        # seeds every hop would re-fetch what discovery already has and spend
        # the deeper budget on repeating itself.
        context.seeds = fresh

        run = await self.context.collectors.run(context)
        self._collected.extend(run.results)

        for collected in run.results:
            if collected.error:
                result.failures.append(
                    f"{collected.collector_name}: {collected.error}"
                )

        if run.evidence:
            investigation.evidence.extend(run.evidence)
            result.evidence_count += len(run.evidence)
            # Rebuilt rather than left for the correlation phase: the next hop
            # plans against the graph, and a hop that cannot see what the
            # previous one found would keep proposing the same leads.
            self._build(investigation)

        return len(fresh)

    async def _verification(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Report what the picture cannot currently support."""
        del budget
        result = PhaseResult(phase=Phase.VERIFICATION)

        graph = self._graph(investigation)
        report = self.gaps.analyse(
            graph,
            evidence=investigation.evidence,
            contradictions=self.contradictions.analyse(claims_from_graph(graph)),
        )

        result.notes.append(
            f"{len(report.unknown)} unknown, {len(report.weak)} weak, "
            f"{len(report.conflicting)} conflicting, {len(report.unverified)} unverified"
        )
        result.notes.append(f"area coverage {report.coverage:.0%}")
        return result

    async def _analysis(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> PhaseResult:
        """Derive the conflicts an operator needs to see, then read the evidence.

        The deterministic pass runs first and unconditionally. §16 again: the
        contradiction engine works from what was observed, and its output does
        not depend on a model being configured. AI reading comes after, adds
        inferences beside those findings, and its absence costs inferences
        rather than the phase.
        """
        del budget
        result = PhaseResult(phase=Phase.ANALYSIS)

        graph = self._graph(investigation)
        conflicts = self.contradictions.analyse(claims_from_graph(graph))

        result.notes.append(
            f"{len(conflicts.contradictions)} contradiction(s), "
            f"{len(conflicts.unresolved)} unresolved, "
            f"{len(conflicts.successions)} explained by time"
        )

        evidence_report = await self._analyse_evidence(investigation, result)
        timeline_report = await self._read_timeline(investigation, conflicts, result)
        planning_report = await self._suggest_next_sources(
            investigation, graph, result
        )

        # Last, and deliberately so: the critic reviews what the analysts above
        # produced, so it has to run after all of them.
        critic_report = await self._criticise(investigation, result)

        # §42: the analysts are done, and each said its piece separately. This
        # joins them — with no model call, because joining is structural work.
        self.synthesis = synthesise(
            evidence=evidence_report,
            identity=self._identity_report,
            timeline=timeline_report,
            planning=planning_report,
            critic=critic_report,
        )

        # An analyst that was never configured produced no report at all, so
        # the synthesis cannot see it and would otherwise report an empty
        # analysis with no reason. §16: a run that had no model must not read
        # like one whose model found nothing.
        for label, analyst in (
            ("evidence analysis", self.analyst),
            ("identity comparison", self.identity_analyst),
            ("timeline analysis", self.timeline_analyst),
            ("planning", self.planning_analyst),
        ):
            if analyst is None:
                self.synthesis.unavailable.append(f"{label}: no analyst configured")

        result.notes.append(f"synthesis: {self.synthesis.describe()}")

        for claim in self.synthesis.faulted[:3]:
            # The joined view's whole point: a claim and the defect against it
            # in one line, rather than in two lists a reader has to marry up.
            result.notes.append(claim.describe())

        return result

    async def _criticise(
        self, investigation: Investigation, result: PhaseResult
    ) -> CriticReport | None:
        """Review every inference this run recorded (§37).

        Runs unconditionally, unlike the analysts above. Its cheap checks need
        no provider — a platform whose only quality control requires an API key
        has none — and a run that produced inferences without reviewing them is
        exactly what §37 makes mandatory to avoid.

        Nothing is removed. A flagged inference stays, marked, because a report
        that reads clean because its problems were deleted is worse than one
        that names them.
        """
        if not investigation.inferences:
            return None

        report = await self.critic.review(
            list(investigation.inferences), list(investigation.evidence)
        )
        report.record_on(investigation)

        if report.is_clean and not report.model_unavailable:
            result.notes.append(
                f"critic: {report.passed} claim(s) reviewed, no defects"
            )
            return report

        result.notes.append(f"critic: {report.describe()}")

        for critique in report.critiques[:3]:
            # Named individually: a defect an operator cannot locate is a
            # count, not a finding.
            result.notes.append(critique.describe())

        return report

    async def _suggest_next_sources(
        self,
        investigation: Investigation,
        graph: KnowledgeGraph,
        result: PhaseResult,
    ) -> PlanningReport | None:
        """Ask a model what the evidence points at that the gap rules cannot see.

        §40 keeps the budget engine authoritative over what runs, so this
        schedules nothing: the expansion engine already decided this run's
        work under its ceiling, and what comes back here is a list for an
        operator to read next time.

        Run in analysis rather than expansion for that reason — placing it
        beside the decision would invite a later change to let it influence
        one.
        """
        if self.planning_analyst is None:
            return None

        gaps = self.gaps.analyse(graph, evidence=list(investigation.evidence))

        report = await self.planning_analyst.analyze(
            list(investigation.evidence), gaps=gaps
        )

        if not report.ran:
            result.notes.append(report.describe())
            return report

        if report.suggestions:
            investigation.inferences.extend(report.as_inferences())
            result.notes.append(report.describe())
            for item in report.suggestions[:2]:
                result.notes.append(f"suggested: {item.describe()}")
        elif report.refused:
            # Worth surfacing on its own: a model proposing an approach to the
            # subject is a thing an operator should know happened.
            result.notes.append(report.describe())

        return report

    async def _read_timeline(
        self,
        investigation: Investigation,
        conflicts: ContradictionReport,
        result: PhaseResult,
    ) -> TimelineAnalysisReport | None:
        """Read the undated conflicts for a date their metadata missed.

        §39, scoped to where a model helps: the engine settles what it can and
        deliberately leaves the rest unresolved, because calling an undated
        disagreement a contradiction would turn a gap in the evidence into a
        finding about the subject. What it cannot read is a year written in
        prose — and that is all this asks for.
        """
        if self.timeline_analyst is None:
            return None

        report = await self.timeline_analyst.analyze(
            conflicts, list(investigation.evidence)
        )

        if not report.readings and report.failed:
            result.notes.append(report.describe())
            return report
        if not report.readings:
            return report

        investigation.inferences.extend(report.inferences)
        result.notes.append(report.describe())

        for reading in report.informative[:2]:
            # Named individually: a temporal clue is only actionable if a
            # reader can see which disagreement it bears on.
            result.notes.append(reading.describe())

        return report

    async def _analyse_evidence(
        self, investigation: Investigation, result: PhaseResult
    ) -> AnalysisReport | None:
        """Read the collected evidence through a model, if one is configured.

        Inferences are recorded on the investigation rather than merged into
        its evidence: an operator reading a result must be able to tell what a
        collector observed from what a model concluded, and keeping the two
        lists apart is what makes that possible without inspecting each item.
        """
        if self.analyst is None:
            return None

        report = await self.analyst.analyze(list(investigation.evidence))

        if not report.ran:
            # Reported, not swallowed. A run with no model must not read like
            # one whose model found nothing.
            result.notes.append(report.describe())
            return report

        investigation.inferences.extend(report.inferences)

        result.notes.append(report.describe())
        if report.rejected:
            # A model whose output is being discarded is worth seeing.
            result.notes.append(
                f"{len(report.rejected)} AI finding(s) refused for citing "
                "nothing or citing evidence that was never supplied"
            )

        return report

    # -- helpers -----------------------------------------------------------

    def _build(self, investigation: Investigation) -> BuildReport:
        """Rebuild the graph, keeping the report of what the evidence added."""
        return build(
            investigation,
            evidence=investigation.evidence,
            entities=investigation.entities,
            relations=investigation.relations,
        )

    def _graph(self, investigation: Investigation) -> KnowledgeGraph:
        """Rebuild the graph from what the investigation currently holds."""
        return self._build(investigation).graph

    def _collector_context(
        self, investigation: Investigation, budget: BudgetEngine
    ) -> CollectorContext:
        """Everything the collectors may use, and nothing they may not."""
        return CollectorContext(
            investigation_id=investigation.id,
            engagement=self.context.engagement,
            seeds=list(investigation.seeds),
            depth=investigation.depth,
            http=self.context.http,
            search=self.context.search,
            evidence=self.context.evidence,
            engagements=self.context.engagements,
            budget=budget,
        )


#: Phases that consume nothing and so may run on an exhausted budget. Local
#: analysis over what was already collected costs nothing, and refusing it
#: would throw away the work already paid for.
_FREE_PHASES: frozenset[Phase] = frozenset(
    {
        Phase.SEED_RESOLUTION,
        Phase.IDENTITY_RESOLUTION,
        Phase.CORRELATION,
        Phase.VERIFICATION,
        Phase.ANALYSIS,
    }
)


def describe_graph_note(summary: GraphSummary) -> str:
    """The line reporting what the correlation phase built.

    Named rather than inlined so its wording can be tested: an offline run
    collects nothing, so every count is zero, and the singular case — where
    "1 edges" appears — never occurs in an end-to-end test.
    """
    return (
        f"graph holds {summary.node_count} node(s) and {summary.edge_count} "
        f"edge(s) from {summary.evidence_count} observation(s)"
    )


def subject_of(investigation: Investigation) -> str:
    """The subject's name, from the seeds rather than the title.

    A title is whatever the operator called the case; using it to build
    searches would be worse than not searching.
    """
    names = [
        seed.value
        for seed in investigation.seeds
        if seed.seed_type is SeedType.FULL_NAME
    ]
    return names[0] if names else ""
