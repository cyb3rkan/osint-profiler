"""Agent mode routes: start a run, read its trace, decide on its leads.

`core.investigation.agent_session` does the work, for this interface and the
command line alike. A resume accepts lead ids and nothing else, so an approval
cannot arrive with a larger budget or another provider attached.

A run is answered when it ends, which with a real model can take minutes.
"""

from __future__ import annotations

from collections.abc import Awaitable

from fastapi import APIRouter, HTTPException, status

from osint_profiler.api.deps import CurrentInvestigation, Store
from osint_profiler.api.schemas import (
    AgentEvidenceOut,
    AgentFindingOut,
    AgentLeadOut,
    AgentRunOut,
    AgentSessionOut,
    ResumeAgent,
    StartAgent,
)
from osint_profiler.config import get_settings
from osint_profiler.core.investigation.agent_record import AgentSession
from osint_profiler.core.investigation.agent_session import (
    AgentConflictError,
    AgentOptions,
    AgentSessionError,
    reject_leads,
    resume_agent,
    start_agent,
)
from osint_profiler.core.models import Investigation, InvestigationDepth

router = APIRouter(prefix="/investigations/{investigation_id}/agent", tags=["agent"])


def _out(session: AgentSession, investigation: Investigation) -> AgentSessionOut:
    held = {item.id: item for item in investigation.evidence}

    def evidence(ids: list[str]) -> list[AgentEvidenceOut]:
        return [
            AgentEvidenceOut(
                id=i,
                value=held[i].normalized_value if i in held else "",
                source_url=held[i].source_url if i in held else None,
            )
            for i in ids
        ]

    return AgentSessionOut(
        status=investigation.status,
        provider=session.provider,
        total_cost=session.total_cost,
        leads=[
            AgentLeadOut(
                **lead.model_dump(exclude={"evidence_ids"}),
                evidence=evidence(lead.evidence_ids),
            )
            for lead in session.leads
        ],
        runs=[
            AgentRunOut(
                **run.model_dump(exclude={"inferences"}),
                findings=[
                    AgentFindingOut(
                        claim=item.claim,
                        confidence=item.confidence.score,
                        reasoning=item.reasoning_summary,
                        evidence=evidence(item.evidence_ids),
                    )
                    for item in run.inferences
                ],
            )
            for run in session.runs
        ],
    )


def _refused(exc: AgentSessionError) -> HTTPException:
    """409 when the case is in the wrong state, 422 when the request is wrong."""
    return HTTPException(
        status_code=(
            status.HTTP_409_CONFLICT
            if isinstance(exc, AgentConflictError)
            else status.HTTP_422_UNPROCESSABLE_CONTENT
        ),
        detail=str(exc),
    )


async def _answer(
    run: Awaitable[AgentSession], investigation: Investigation
) -> AgentSessionOut:
    try:
        return _out(await run, investigation)
    except AgentSessionError as exc:
        raise _refused(exc) from exc


@router.get("", response_model=AgentSessionOut | None)
def read_session(investigation: CurrentInvestigation, store: Store) -> AgentSessionOut | None:
    """Every agent run on this investigation, or null if there was none."""
    session = store.agent_sessions.get(investigation.id)
    return _out(session, investigation) if session is not None else None


@router.post("", response_model=AgentSessionOut)
async def start(
    body: StartAgent, investigation: CurrentInvestigation, store: Store
) -> AgentSessionOut:
    """Run agent mode and answer with the trace.

    The cost ceiling may be lowered here and not raised: the configured one is
    the operator's, and this server cannot tell who is asking.

    A quick investigation runs with standard limits. Quick allows no AI tokens,
    so agent mode could not run on it at all, and there is no depth to choose
    here. The investigation itself stays quick.
    """
    ceiling = get_settings().max_cost
    if body.max_cost is not None and body.max_cost > ceiling:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"The configured cost ceiling is ${ceiling:.2f}; it can only be lowered.",
        )
    options = AgentOptions(
        provider=body.provider,
        depth=(
            InvestigationDepth.STANDARD
            if investigation.depth is InvestigationDepth.QUICK
            else investigation.depth
        ),
        max_cost=body.max_cost,
        max_rounds=body.max_rounds,
    )
    return await _answer(start_agent(store, investigation, options), investigation)


@router.post("/resume", response_model=AgentSessionOut)
async def resume(
    body: ResumeAgent, investigation: CurrentInvestigation, store: Store
) -> AgentSessionOut:
    """Approve leads and continue, under the limits of the run that paused.

    What that run spent counts against the cost ceiling, which is the one
    configured now unless a lower one was asked for at the start.
    """
    return await _answer(
        resume_agent(store, investigation, AgentOptions(), approve=body.approve), investigation
    )


@router.post("/leads/{lead_id}/reject", response_model=AgentSessionOut)
def reject(
    lead_id: str, investigation: CurrentInvestigation, store: Store
) -> AgentSessionOut:
    """Turn a lead down. Nothing runs."""
    try:
        return _out(reject_leads(store, investigation.id, [lead_id]), investigation)
    except AgentSessionError as exc:
        raise _refused(exc) from exc
