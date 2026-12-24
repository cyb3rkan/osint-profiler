"""Running agent mode for an operator, across the pauses it takes.

`AgentInvestigationOrchestrator` does one run. This is what the command line
and the web interface both put around it: choosing a provider, setting the
limits, storing what happened, and carrying the operator's decisions about
leads into the next run. It is here, once, so the two cannot differ on what an
approval means.

**An approval is for one subject.** It becomes an entry in the orchestrator's
`approved` list and nothing else: not a seed, not a change of scope, and the
resumed run gets the limits the last one had.

**One cost ceiling covers a run and everything that resumes it.** Otherwise
each approval would hand out the whole sum again. It is read afresh every time:
the operator's own figure, or the configured one if that is lower by now.

**A cloud provider does not run in strict_local (§7).** The providers refuse
it themselves. It is asked here first so that the case is not touched.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

from osint_profiler.config import AppSettings, get_settings
from osint_profiler.core.agent import (
    AgentInvestigationOrchestrator,
    AgentInvestigationResult,
    AgentStop,
    GitHubTool,
)
from osint_profiler.core.agent.orchestrator import DEFAULT_MAX_ROUNDS
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import Resource
from osint_profiler.core.budget.profiles import limits_for
from osint_profiler.core.collectors.base import CollectorContext
from osint_profiler.core.engagement.service import EngagementService
from osint_profiler.core.evidence.service import EvidenceService
from osint_profiler.core.expansion.follow import seed_from_lead
from osint_profiler.core.expansion.model import Lead
from osint_profiler.core.investigation.agent_record import (
    AgentLead,
    AgentRunRecord,
    AgentSession,
    LeadStatus,
    RoundRecord,
)
from osint_profiler.core.investigation.rehearsal import RehearsalProvider
from osint_profiler.core.investigation.service import (
    PAUSABLE_STATES,
    InvestigationService,
)
from osint_profiler.core.models import (
    Engagement,
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Seed,
)
from osint_profiler.core.providers.ai.base import AIProvider
from osint_profiler.core.providers.ai.factory import build_registry
from osint_profiler.core.providers.ai.groq import GroqProvider
from osint_profiler.core.security.http_client import SecureHttpClient
from osint_profiler.core.storage.sqlite import SQLiteStore

_S = InvestigationStatus


class AgentProvider(StrEnum):
    """Providers agent mode can be asked for by name."""

    ANTHROPIC = "anthropic"
    GROQ = "groq"
    #: No model at all. See `rehearsal`.
    MOCK = "mock"


class AgentSessionError(ValueError):
    """The run cannot be started as asked. Nothing was fetched or changed."""


class AgentConflictError(AgentSessionError):
    """The investigation is not in a state that allows it."""


@dataclass(frozen=True, slots=True)
class AgentOptions:
    """What the operator set. None leaves it to the last run, then the default.

    A new start does not inherit `max_cost`: it has a ceiling of its own.
    """

    provider: AgentProvider | None = None
    depth: InvestigationDepth | None = None
    max_cost: float | None = None
    max_rounds: int | None = None


class _Lifecycle(InvestigationService):
    """Keeps a case open while the operator still has leads to decide on.

    The orchestrator knows only the leads of its own run. Told to conclude, it
    would complete the case, which is final, and an earlier lead nobody had
    decided on could never be followed.
    """

    undecided: bool = False

    def can_transition(
        self, investigation: Investigation, status: InvestigationStatus
    ) -> bool:
        if self.undecided and status in (_S.CORRELATION, _S.COMPLETED):
            return False
        return super().can_transition(investigation, status)


#: Investigations being run by this process.
_running: set[str] = set()


def build_provider(name: AgentProvider) -> AIProvider:
    """The named provider, ready to run. Raises AgentSessionError if it is not."""
    if name is AgentProvider.MOCK:
        return RehearsalProvider()

    provider = build_registry().get(name.value)
    assert provider is not None
    refusal = provider.privacy_refusal()
    if refusal:
        raise AgentSessionError(refusal)
    if not provider.is_available():
        raise AgentSessionError(
            provider.unavailable_reason()
            if isinstance(provider, GroqProvider)
            else "anthropic needs ANTHROPIC_API_KEY and the SDK (pip install -e '.[ai]')"
        )
    return provider


async def start_agent(
    store: SQLiteStore, investigation: Investigation, options: AgentOptions
) -> AgentSession:
    """Run agent mode on an investigation and store what happened."""
    return await _run(
        store, investigation, options, store.agent_sessions.get(investigation.id), resuming=False
    )


async def resume_agent(
    store: SQLiteStore,
    investigation: Investigation,
    options: AgentOptions,
    *,
    approve: Sequence[str] = (),
    reject: Sequence[str] = (),
) -> AgentSession:
    """Record the operator's decisions, then continue a paused run."""
    session = store.agent_sessions.get(investigation.id)
    if session is None or investigation.status is not _S.PAUSED:
        raise AgentConflictError(
            f"there is no paused agent run to resume; the investigation is "
            f"{investigation.status.value}"
        )
    return await _run(
        store, investigation, options, _decide(session, approve, reject), resuming=True
    )


def reject_leads(
    store: SQLiteStore, investigation_id: str, lead_ids: Sequence[str]
) -> AgentSession:
    """Turn leads down without running anything."""
    session = store.agent_sessions.get(investigation_id)
    if session is None:
        raise AgentConflictError("no agent run has proposed any leads")
    if investigation_id in _running:
        raise AgentConflictError("an agent run is in progress; decide when it ends")
    session = _decide(session, (), lead_ids)
    store.agent_sessions.save(session)
    return session


def _decide(
    session: AgentSession, approve: Sequence[str], reject: Sequence[str]
) -> AgentSession:
    """A copy of the session with the decisions in it."""
    session = session.model_copy(deep=True)
    pending = {lead.id: lead for lead in session.pending}
    if set(approve) & set(reject):
        raise AgentSessionError("the same lead cannot be both approved and rejected")
    unknown = [i for i in (*approve, *reject) if i not in pending]
    if unknown:
        raise AgentSessionError(
            f"no open lead {', '.join(unknown)}; open: {', '.join(pending) or 'none'}"
        )
    for lead_id in approve:
        lead = pending[lead_id]
        if not lead.grants:
            raise AgentSessionError(
                f"{lead.kind.value} {lead.target} cannot be looked up: agent mode has no "
                "tool for it yet, so approving it would do nothing"
            )
        lead.status = LeadStatus.APPROVED
    for lead_id in reject:
        pending[lead_id].status = LeadStatus.REJECTED
    return session


async def _run(
    store: SQLiteStore,
    investigation: Investigation,
    options: AgentOptions,
    session: AgentSession | None,
    *,
    resuming: bool,
) -> AgentSession:
    settings = get_settings()
    session = _limits(investigation, options, session, settings, resuming=resuming)
    ceiling = _ceiling(options, session, settings)
    spent = 0.0
    if resuming and session.runs:
        spent = session.runs[-1].spent_before + session.runs[-1].cost
    if spent and spent >= ceiling:
        # Run anyway, it would end budget_exhausted, which is final, and the
        # leads still open could never be followed.
        raise AgentSessionError(
            f"the ${ceiling:.2f} cost ceiling is spent: this run and those it continues "
            f"cost ${spent:.4f}. Raise it with --max-cost, or OSINT_MAX_COST if no "
            "lower figure was set for the run"
        )
    provider = build_provider(AgentProvider(session.provider))
    limits = limits_for(session.depth, max_cost=ceiling)
    if limits.max_ai_tokens == 0:
        # Run anyway, it would stop at once and leave the case
        # budget_exhausted, which cannot be continued.
        raise AgentSessionError(
            f"depth {session.depth.value} allows no AI tokens; agent mode needs "
            "standard or deep"
        )
    engagement = store.engagements.get(investigation.engagement_id)
    if engagement is None:
        raise AgentSessionError("the investigation's engagement no longer exists")
    if investigation.id in _running:
        raise AgentConflictError("an agent run is already in progress on this investigation")

    lifecycle = _Lifecycle(investigations={investigation.id: investigation})
    lifecycle.undecided = bool(session.pending)
    budget = BudgetEngine(limits, prices=settings.prices(), already_spent=spent)
    approved = [seed for lead in session.leads if (seed := _approved_seed(lead)) is not None]
    moves = len(investigation.history)

    _running.add(investigation.id)
    try:
        async with SecureHttpClient(budget=budget) as http:
            result = await AgentInvestigationOrchestrator(
                provider=provider,
                engagement=engagement,
                investigations=lifecycle,
                http=http,
                budget=budget,
                max_rounds=session.max_rounds,
            ).run(investigation, approved=approved)

        if result.stop is AgentStop.FAILED and len(investigation.history) == moves:
            # Turned away at the door: this state is not one a run starts from.
            raise AgentConflictError(result.error)
        if (
            result.completed
            and lifecycle.undecided
            and investigation.status in PAUSABLE_STATES
        ):
            lifecycle.pause(investigation, reason="agent: earlier leads await review")

        if store.investigations.get(investigation.id) is None:
            # Saving would undo a deletion somebody asked for.
            raise AgentConflictError(
                "the investigation was deleted while it ran; the results were discarded"
            )
        _add_leads(session, result.leads, investigation, engagement)
        if result.completed and not session.pending and investigation.status is _S.PAUSED:
            # It paused for leads the operator has already decided on.
            lifecycle.resume(investigation, reason="agent: every lead was decided on")
            for state in (_S.CORRELATION, _S.VERIFICATION, _S.ANALYSIS, _S.COMPLETED):
                if lifecycle.can_transition(investigation, state):
                    lifecycle.transition(
                        investigation, state, reason="agent: the model concluded"
                    )
        session.runs.append(
            _record(result, provider, investigation, budget, session, spent_before=spent)
        )
        store.save_investigation(investigation)
        store.agent_sessions.save(session)
    finally:
        _running.discard(investigation.id)
    return session


def _limits(
    investigation: Investigation,
    options: AgentOptions,
    session: AgentSession | None,
    settings: AppSettings,
    *,
    resuming: bool,
) -> AgentSession:
    """The session this run belongs to, with the limits it will run under."""
    before = session or AgentSession(
        investigation_id=investigation.id,
        provider=settings.ai_provider,
        depth=investigation.depth,
        max_cost=None,
        max_rounds=DEFAULT_MAX_ROUNDS,
    )
    try:
        provider = AgentProvider((options.provider or before.provider).strip().lower())
    except ValueError as exc:
        raise AgentSessionError(
            f"agent mode needs a provider: choose one with --provider ({', '.join(AgentProvider)})"
        ) from exc
    return before.model_copy(
        update={
            "provider": provider.value,
            "depth": options.depth or before.depth,
            "max_cost": (
                before.max_cost if resuming and options.max_cost is None else options.max_cost
            ),
            "max_rounds": options.max_rounds or before.max_rounds,
        },
        deep=True,
    )


def _ceiling(options: AgentOptions, session: AgentSession, settings: AppSettings) -> float:
    """The cost ceiling in force now.

    Naming a figure for this very run is the operator overriding the
    configuration. One carried over from an earlier run is not.
    """
    if options.max_cost is not None:
        return options.max_cost
    if session.max_cost is None:
        return settings.max_cost
    return min(session.max_cost, settings.max_cost)


def _approved_seed(lead: AgentLead) -> Seed | None:
    if lead.status is not LeadStatus.APPROVED:
        return None
    return seed_from_lead(Lead(kind=lead.kind, target=lead.target))


def _add_leads(
    session: AgentSession,
    found: Sequence[Lead],
    investigation: Investigation,
    engagement: Engagement,
) -> None:
    """Add new leads. One already decided on keeps its decision."""
    # Never executed: asked only which subject it would read a lead as, so
    # what the operator is shown is what an approval will be checked against.
    reader = GitHubTool(
        CollectorContext(
            investigation_id=investigation.id,
            engagement=engagement,
            evidence=EvidenceService(),
            engagements=EngagementService(),
            budget=BudgetEngine(),
        )
    )
    known = {lead.id: lead for lead in session.leads}
    for lead in found:
        lead_id = hashlib.sha256(lead.key.encode()).hexdigest()[:10]
        if lead_id in known:
            held = known[lead_id]
            held.evidence_ids = list(dict.fromkeys([*held.evidence_ids, *lead.evidence_ids]))
            continue
        seed = seed_from_lead(lead)
        login = reader.subject(seed) if seed is not None else None
        known[lead_id] = AgentLead(
            id=lead_id,
            kind=lead.kind,
            target=lead.target,
            origin=lead.origin,
            evidence_ids=lead.evidence_ids,
            grants=f"github account {login}" if login else "",
        )
    session.leads = list(known.values())


def _record(
    result: AgentInvestigationResult,
    provider: AIProvider,
    investigation: Investigation,
    budget: BudgetEngine,
    session: AgentSession,
    *,
    spent_before: float,
) -> AgentRunRecord:
    # The orchestrator counts the leads of its own run, decided ones included.
    counted = f"{len(result.leads)} lead(s) await the operator"
    notes = [note for note in result.notes if note != counted]
    if session.pending:
        notes.insert(0, f"{len(session.pending)} lead(s) await the operator")
    if session.provider == AgentProvider.MOCK:
        notes.append("mock provider: no model was asked, and the findings are canned")
    if spent_before:
        notes.append(f"earlier runs spent ${spent_before:.4f} of this ceiling")
    assert budget.limits.max_cost is not None
    return AgentRunRecord(
        provider=provider.name,
        model=provider.model,
        stop=result.stop.value,
        error=result.error,
        ended_in=investigation.status,
        summary=result.summary,
        rounds=[RoundRecord.model_validate(asdict(item)) for item in result.rounds],
        inferences=list(result.inferences),
        rejected=list(result.rejected),
        critic=result.critic.describe() if result.critic else "",
        critiques=[c.describe() for c in result.critic.critiques] if result.critic else [],
        notes=notes,
        # What the budget counted: failed generations are in it, at an estimate.
        tokens=int(budget.spend.of(Resource.AI_TOKENS)),
        cost=budget.spend.cost - spent_before,
        max_cost=budget.limits.max_cost,
        spent_before=spent_before,
    )
