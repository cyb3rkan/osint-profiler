"""Core domain models for engagements, investigations, and evidence.

These models are the single source of truth for the shape of intelligence data.
A central principle applies throughout: AI is not a source. Anything a model
infers is recorded as an inference with `SourceReliability.NOT_A_SOURCE`, never
as raw evidence.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _utc_now() -> datetime:
    """Return the current UTC time (timezone-aware)."""
    return datetime.now(UTC)


class EngagementType(StrEnum):
    """Supported engagement types."""

    SELF_ASSESSMENT = "self_assessment"
    AUTHORIZED_RED_TEAM = "authorized_red_team"
    SYNTHETIC_LAB = "synthetic_lab"


class InvestigationStatus(StrEnum):
    """Investigation lifecycle states."""

    CREATED = "created"
    SEED_RESOLUTION = "seed_resolution"
    IDENTITY_RESOLUTION = "identity_resolution"
    IDENTITY_CONFIRMED = "identity_confirmed"
    DISCOVERY = "discovery"
    CORRELATION = "correlation"
    EXPANSION = "expansion"
    VERIFICATION = "verification"
    ANALYSIS = "analysis"
    COMPLETED = "completed"
    INSUFFICIENT_SEED = "insufficient_seed"
    AMBIGUOUS_IDENTITY = "ambiguous_identity"
    PAUSED = "paused"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FAILED = "failed"
    CANCELLED = "cancelled"


class InvestigationDepth(StrEnum):
    """How far an investigation is allowed to go.

    Depth never overrides the budget ceiling — DEEP is bounded, not unlimited.
    """

    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"


class SeedType(StrEnum):
    """Supported seed types."""

    FULL_NAME = "full_name"
    USERNAME = "username"
    EMAIL = "email"
    DOMAIN = "domain"
    WEBSITE = "website"
    CITY = "city"
    COUNTRY = "country"
    SCHOOL = "school"
    COMPANY = "company"
    PUBLIC_SOCIAL_PROFILE = "public_social_profile"
    IMAGE = "image"
    KNOWN_ALIAS = "known_alias"
    PUBLIC_DOCUMENT = "public_document"


class EvidenceType(StrEnum):
    """High-level evidence categories."""

    OBSERVATION = "observation"
    DOCUMENT = "document"
    PROFILE = "profile"
    WEBSITE = "website"
    IMAGE = "image"
    RELATION = "relation"


class VerificationState(StrEnum):
    """Verification states for evidence."""

    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    CONFLICTING = "conflicting"
    WEAK = "weak"


class SourceReliability(StrEnum):
    """Representative reliability levels for evidence sources.

    NOT_A_SOURCE is reserved for AI output. It is never promoted to evidence.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NOT_A_SOURCE = "not_a_source"


class ClaimKind(StrEnum):
    """Separates what was observed from what was reasoned.

    OBSERVATION comes from a real source. INFERENCE is derived — by a heuristic
    or by an AI agent — and must always name the evidence it rests on.
    """

    OBSERVATION = "observation"
    INFERENCE = "inference"


class DomainModel(BaseModel):
    """Base for all domain models.

    `extra="forbid"` matters here: a typo in a field name must fail loudly
    rather than silently dropping intelligence data.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Confidence(DomainModel):
    """A confidence score paired with the reason it was assigned."""

    score: float = Field(ge=0.0, le=1.0, default=0.5)
    explanation: str = ""


class Seed(DomainModel):
    """An input seed for an investigation."""

    id: str
    seed_type: SeedType
    value: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=_utc_now)

    @field_validator("value")
    @classmethod
    def _reject_blank_value(cls, value: str) -> str:
        """A whitespace-only seed carries no identity signal."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("seed value must not be blank")
        return stripped


class Evidence(DomainModel):
    """A normalized observation taken from a real source.

    Evidence is only ever created from something a collector actually saw.
    AI output is never stored here — see `Inference`.
    """

    id: str
    source_type: str
    source_url: str | None = None
    collector: str
    collected_at: datetime = Field(default_factory=_utc_now)
    observed_at: datetime | None = None
    content_hash: str | None = None
    data_type: EvidenceType
    raw_value: str
    normalized_value: str
    confidence: Confidence
    source_reliability: SourceReliability = SourceReliability.MEDIUM
    verification_state: VerificationState = VerificationState.UNVERIFIED

    @field_validator("source_reliability")
    @classmethod
    def _reject_ai_as_evidence(cls, value: SourceReliability) -> SourceReliability:
        """Enforce the evidence-first rule at the type boundary.

        NOT_A_SOURCE marks AI-derived content. Such content belongs in
        `Inference`, so allowing it here would let a model's guess enter the
        graph disguised as an observation.
        """
        if value is SourceReliability.NOT_A_SOURCE:
            raise ValueError(
                "AI output cannot be stored as Evidence; record it as an Inference instead"
            )
        return value


class Entity(DomainModel):
    """A normalized entity discovered during an investigation."""

    id: str
    entity_type: str
    name: str
    confidence: Confidence
    evidence_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class Relation(DomainModel):
    """A relation between two entities, backed by the evidence that supports it.

    `valid_from` / `valid_to` carry temporal context so that a past fact (an
    old employer, a previous city) is not later mistaken for a contradiction.
    """

    id: str
    source: str
    target: str
    relation_type: str
    confidence: Confidence
    evidence_ids: list[str] = Field(default_factory=list)
    verification_state: VerificationState = VerificationState.UNVERIFIED
    observed_at: datetime | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    created_at: datetime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def _reject_reversed_validity(self) -> Relation:
        """Guard against an inverted validity window."""
        if self.valid_from and self.valid_to and self.valid_to < self.valid_from:
            raise ValueError("valid_to must not precede valid_from")
        return self


class Inference(DomainModel):
    """A conclusion derived from evidence rather than observed directly.

    This is where AI output lives. An inference must always cite the evidence
    it rests on, which is what makes an unsupported claim detectable.
    """

    id: str
    claim: str
    confidence: Confidence
    evidence_ids: list[str] = Field(min_length=1)
    produced_by: str
    reasoning_summary: str = ""
    contradictions: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class Finding(DomainModel):
    """A human-readable intelligence finding presented in a report."""

    id: str
    title: str
    summary: str
    confidence: Confidence
    kind: ClaimKind = ClaimKind.OBSERVATION
    evidence_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class Engagement(DomainModel):
    """A top-level engagement that owns investigations.

    The engagement is where authorization lives. A red-team engagement without
    an authorization reference is rejected outright — the boundary between an
    authorized assessment and unsanctioned profiling is not optional.
    """

    id: str
    engagement_type: EngagementType
    name: str = Field(min_length=1)
    description: str | None = None
    client: str | None = None
    authorization_reference: str | None = None
    allowed_sources: list[str] = Field(default_factory=list)
    starts_at: datetime | None = None
    ends_at: datetime | None = None
    created_at: datetime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def _require_authorization_for_red_team(self) -> Engagement:
        """AUTHORIZED_RED_TEAM must name the authorization that permits it."""
        if self.engagement_type is EngagementType.AUTHORIZED_RED_TEAM and not (
            self.authorization_reference and self.authorization_reference.strip()
        ):
            raise ValueError(
                "AUTHORIZED_RED_TEAM engagements require an authorization_reference"
            )
        return self


class StateTransition(DomainModel):
    """One recorded move through the investigation lifecycle.

    Kept so that a completed investigation can be audited: what state it
    passed through, when, and why.
    """

    from_status: InvestigationStatus
    to_status: InvestigationStatus
    at: datetime = Field(default_factory=_utc_now)
    reason: str = ""


class CritiqueRecord(DomainModel):
    """One defect the critic found in an inference. The inference stays."""

    inference_id: str
    claim: str
    defect: str
    #: What is wrong with the claim. For an unsupported one, which part.
    reason: str


class Investigation(DomainModel):
    """An investigation workflow state container."""

    id: str
    engagement_id: str
    title: str = Field(min_length=1)
    status: InvestigationStatus = InvestigationStatus.CREATED
    depth: InvestigationDepth = InvestigationDepth.STANDARD
    created_at: datetime = Field(default_factory=_utc_now)
    history: list[StateTransition] = Field(default_factory=list)
    paused_from: InvestigationStatus | None = None
    seeds: list[Seed] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    inferences: list[Inference] = Field(default_factory=list)
    critiques: list[CritiqueRecord] = Field(default_factory=list)
    #: The latest review in one line. Empty when none was recorded.
    critic: str = ""
    findings: list[Finding] = Field(default_factory=list)
