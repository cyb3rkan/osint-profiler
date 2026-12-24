"""What is kept about an investigation's agent runs.

A run can stop with questions only the operator can answer, and the answer may
come tomorrow. So the leads, what was decided about each, and the trace that led
to them are stored beside the investigation rather than on it: they describe how
it was investigated, not what is known about the subject.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import Field

from osint_profiler.core.expansion.model import LeadKind
from osint_profiler.core.models import (
    DomainModel,
    Inference,
    InvestigationDepth,
    InvestigationStatus,
)


class LeadStatus(StrEnum):
    """What the operator decided."""

    PENDING = "pending"
    #: May be looked up. Says nothing about whose it is.
    APPROVED = "approved"
    REJECTED = "rejected"


class AgentLead(DomainModel):
    """A target a model wanted to look at."""

    #: Derived from the target, so the same lead found twice keeps its id.
    id: str
    kind: LeadKind
    target: str
    origin: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    #: What approving it would allow, such as "github account bobsmith". Empty
    #: when no agent tool can read this kind of target.
    grants: str = ""
    status: LeadStatus = LeadStatus.PENDING


class ActionRecord(DomainModel):
    """`core.agent.AgentAction`, stored."""

    tool: str
    why: str
    arguments: str
    outcome: str


class RoundRecord(DomainModel):
    """`core.agent.AgentRound`, stored."""

    index: int
    reasoning: str
    actions: list[ActionRecord]
    evidence_added: int
    fetches: int
    tokens: int
    cost: float


class AgentRunRecord(DomainModel):
    """One run: what it did, what it concluded, how it ended."""

    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    provider: str
    model: str
    #: An `AgentStop` value.
    stop: str
    error: str = ""
    #: Where the run left the investigation.
    ended_in: InvestigationStatus
    summary: str = ""
    rounds: list[RoundRecord] = Field(default_factory=list)
    inferences: list[Inference] = Field(default_factory=list)
    #: Findings refused, with the reason for each.
    rejected: list[str] = Field(default_factory=list)
    #: Empty when the run ended before there was anything to review.
    critic: str = ""
    critiques: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    tokens: int = 0
    cost: float = 0.0
    #: The ceiling, over this run and `spent_before` together.
    max_cost: float
    #: What the runs this one resumes had already spent of it.
    spent_before: float = 0.0


class AgentSession(DomainModel):
    """Every agent run on one investigation, and the leads they left.

    The limits are those of the latest run. A resume uses them again, so
    approving a lead cannot also raise a ceiling. Cost is stricter: one ceiling
    covers a run and all that resume it.
    """

    investigation_id: str
    provider: str
    depth: InvestigationDepth
    #: What the operator asked for. None follows the configured ceiling.
    max_cost: float | None
    max_rounds: int
    leads: list[AgentLead] = Field(default_factory=list)
    runs: list[AgentRunRecord] = Field(default_factory=list)

    @property
    def pending(self) -> list[AgentLead]:
        return [lead for lead in self.leads if lead.status is LeadStatus.PENDING]

    @property
    def total_cost(self) -> float:
        return sum(run.cost for run in self.runs)
