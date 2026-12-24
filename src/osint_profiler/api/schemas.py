"""Request and response shapes for the HTTP boundary.

Separate from `core.models` on purpose. The core's models carry everything an
investigation knows, including fields that exist for internal reasoning; a
response schema states exactly what this API promises to keep stable. Serving
core models directly would make every internal field part of the public
contract, and the first refactor would break a client.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from osint_profiler.core.investigation.agent_record import LeadStatus, RoundRecord
from osint_profiler.core.investigation.agent_session import AgentProvider
from osint_profiler.core.models import (
    EngagementType,
    InvestigationDepth,
    InvestigationStatus,
    SeedType,
)


class CreateEngagement(BaseModel):
    """§8: work happens inside an authorization record, never outside one."""

    name: str = Field(min_length=1, max_length=200)
    engagement_type: EngagementType = EngagementType.SELF_ASSESSMENT
    description: str | None = Field(default=None, max_length=2000)
    client: str | None = Field(default=None, max_length=200)
    authorization_reference: str | None = Field(default=None, max_length=200)
    allowed_sources: list[str] = Field(default_factory=list, max_length=100)


class EngagementOut(BaseModel):
    id: str
    name: str
    engagement_type: EngagementType
    client: str | None = None
    authorization_reference: str | None = None
    allowed_sources: list[str] = Field(default_factory=list)
    created_at: datetime | None = None


class CreateInvestigation(BaseModel):
    engagement_id: str = Field(min_length=1)
    title: str = Field(min_length=1, max_length=200)
    depth: InvestigationDepth = InvestigationDepth.STANDARD


class InvestigationOut(BaseModel):
    id: str
    engagement_id: str
    title: str
    depth: InvestigationDepth
    status: InvestigationStatus
    seed_count: int = 0
    created_at: datetime | None = None


class AddSeed(BaseModel):
    seed_type: SeedType
    value: str = Field(min_length=1, max_length=500)


class SeedOut(BaseModel):
    id: str
    seed_type: SeedType
    value: str


class GateOut(BaseModel):
    """Whether the seeds are distinctive enough to search on (§12).

    Exposed as its own resource rather than folded into the investigation,
    because the gate's answer changes as seeds are added and a client needs to
    be able to re-ask it without re-reading everything else.
    """

    opens_intelligence_mode: bool
    score: float
    level: str
    explanation: str
    would_help: list[str] = Field(default_factory=list)


class StartAgent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: AgentProvider
    max_rounds: int = Field(default=8, ge=1, le=50)
    #: Lowers the configured ceiling. A higher figure is refused.
    max_cost: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class ResumeAgent(BaseModel):
    """Lead ids and nothing else: an approval cannot bring anything with it."""

    model_config = ConfigDict(extra="forbid")

    approve: list[str] = Field(default_factory=list, max_length=100)


class AgentEvidenceOut(BaseModel):
    """Evidence something cites. `value` is third-party text."""

    id: str
    value: str
    source_url: str | None = None


class AgentLeadOut(BaseModel):
    id: str
    kind: str
    target: str
    origin: str
    status: LeadStatus
    #: What approving it would allow. Empty when it cannot be approved.
    grants: str
    evidence: list[AgentEvidenceOut]


class AgentFindingOut(BaseModel):
    claim: str
    confidence: float
    reasoning: str
    evidence: list[AgentEvidenceOut]


class AgentRunOut(BaseModel):
    started_at: datetime
    provider: str
    model: str
    stop: str
    error: str
    ended_in: InvestigationStatus
    summary: str
    rounds: list[RoundRecord]
    findings: list[AgentFindingOut]
    rejected: list[str]
    critic: str
    critiques: list[str]
    notes: list[str]
    tokens: int
    cost: float
    max_cost: float


class AgentSessionOut(BaseModel):
    """Every agent run on an investigation, oldest first, and their leads."""

    status: InvestigationStatus
    provider: str
    total_cost: float
    leads: list[AgentLeadOut]
    runs: list[AgentRunOut]


class ErrorOut(BaseModel):
    """The one error shape every route uses.

    A client should not have to learn a different error format per endpoint,
    and an operator reading a log should not have to guess which field holds
    the reason.
    """

    detail: str
