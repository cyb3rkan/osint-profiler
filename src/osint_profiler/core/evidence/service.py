"""Raw observation → normalized evidence.

Two rules govern this layer.

The first is deduplication. The same page fetched twice, or the same fact
reported by one source under two URLs, is *one* observation. Storing it twice
would make a single source look like several agreeing sources, and confidence
scoring downstream reads agreement as corroboration. That failure mode is
silent and it inflates certainty, so identity is decided by a content hash
rather than by whoever happened to call this service.

The second is provenance. Every evidence record must be able to answer "where
did this come from?" — the source, the collector, when it was collected, and
when the source itself claims it was observed.

The third is minimisation (§17, §52). Raw source text is kept because
provenance sometimes needs the original wording, but it is kept *bounded*. A
page carries far more than the observation drawn from it — other people's
names, contact details, whatever else the site happened to publish — and none
of that was asked for. Storing it in full turns every fetch into an
indefinite copy of someone else's page inside a file about one person.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from uuid import uuid4

from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.reliability.service import (
    ReliabilityAssessment,
    SourceContext,
    SourceKind,
    SourceReliabilityService,
)

#: Confidence assigned when the caller does not supply one, by how much the
#: source can be trusted. These are starting points; verification and
#: corroboration adjust them later.
DEFAULT_CONFIDENCE_BY_RELIABILITY = {
    SourceReliability.HIGH: 0.8,
    SourceReliability.MEDIUM: 0.5,
    SourceReliability.LOW: 0.3,
}


#: How much raw source text one evidence record keeps.
#:
#: Generous enough to hold the passage a finding was drawn from — a bio, a
#: profile blurb, the paragraph naming an employer — and far short of a page.
#: Truncation is the right response rather than rejection: the observation is
#: still valid, and refusing it would lose a real finding to protect against
#: storing too much of the page it came from.
MAX_RAW_VALUE_CHARS = 4000

#: Appended where text was cut, so a reader of the raw value never mistakes a
#: truncated passage for the whole of what the source said.
TRUNCATION_MARKER = " […truncated]"


class EvidenceError(ValueError):
    """Raised when evidence input is invalid."""


@dataclass(frozen=True, slots=True)
class EvidenceIntake:
    """Result of submitting an observation.

    `is_duplicate` tells the caller whether this observation was already known.
    Collectors use it to avoid re-parsing and to keep counts honest.
    """

    evidence: Evidence
    is_duplicate: bool


def content_fingerprint(
    *, source_type: str, data_type: EvidenceType, normalized_value: str
) -> str:
    """Return the identity of an observation.

    Built from the normalized value rather than the raw one, so that the same
    fact differing only in whitespace or Unicode form is recognized as one
    observation. The source type and data type are included because the same
    string means different things as a username and as a display name.
    """
    canonical = " ".join(unicodedata.normalize("NFC", normalized_value).split()).lower()
    payload = f"{source_type.strip().lower()}\x00{data_type.value}\x00{canonical}"
    return sha256(payload.encode("utf-8")).hexdigest()


def _bounded(raw: str) -> str:
    """Keep raw source text within the storage limit (§17, §52).

    Applied to the raw value only. The normalized value is what the platform
    reasons over and is short by construction; truncating it would damage
    findings rather than reduce spill.

    Cut at a word boundary where one is near the limit, so the stored passage
    ends mid-sentence rather than mid-word. Nothing reasons over this text, but
    an operator reads it when checking provenance, and a fragment ending in
    "he was appointed Dir" reads as corrupted data rather than as a cut.
    """
    if len(raw) <= MAX_RAW_VALUE_CHARS:
        return raw

    head = raw[:MAX_RAW_VALUE_CHARS]
    boundary = head.rfind(" ")
    # Only honour a boundary in the last stretch; a document with no spaces at
    # all would otherwise be cut back to nothing.
    if boundary > MAX_RAW_VALUE_CHARS - 200:
        head = head[:boundary]

    return head.rstrip() + TRUNCATION_MARKER


@dataclass(slots=True)
class EvidenceService:
    """Converts raw observations into normalized, deduplicated evidence."""

    evidence_items: list[Evidence] = field(default_factory=list)
    reliability: SourceReliabilityService = field(
        default_factory=SourceReliabilityService
    )
    _by_fingerprint: dict[str, Evidence] = field(default_factory=dict, repr=False)

    def create_evidence(
        self,
        *,
        source_type: str,
        collector: str,
        raw_value: str,
        data_type: EvidenceType,
        normalized_value: str | None = None,
        source_url: str | None = None,
        observed_at: datetime | None = None,
        confidence: float | None = None,
        confidence_explanation: str | None = None,
        source_reliability: SourceReliability | None = None,
        source_kind: SourceKind | str | None = None,
        source_context: SourceContext | None = None,
        verification_state: VerificationState = VerificationState.UNVERIFIED,
    ) -> Evidence:
        """Create normalized evidence, or return the existing record for it."""
        return self.submit(
            source_type=source_type,
            collector=collector,
            raw_value=raw_value,
            data_type=data_type,
            normalized_value=normalized_value,
            source_url=source_url,
            observed_at=observed_at,
            confidence=confidence,
            confidence_explanation=confidence_explanation,
            source_reliability=source_reliability,
            source_kind=source_kind,
            source_context=source_context,
            verification_state=verification_state,
        ).evidence

    def submit(
        self,
        *,
        source_type: str,
        collector: str,
        raw_value: str,
        data_type: EvidenceType,
        normalized_value: str | None = None,
        source_url: str | None = None,
        observed_at: datetime | None = None,
        confidence: float | None = None,
        confidence_explanation: str | None = None,
        source_reliability: SourceReliability | None = None,
        source_kind: SourceKind | str | None = None,
        source_context: SourceContext | None = None,
        verification_state: VerificationState = VerificationState.UNVERIFIED,
    ) -> EvidenceIntake:
        """Submit an observation and report whether it was already known.

        Reliability may be supplied directly, or derived from `source_kind` and
        `source_context` by the reliability service — the latter is preferred,
        since it keeps that judgement in one place instead of leaving each
        collector to assert its own trustworthiness.

        Raises EvidenceError when required provenance is missing, or when the
        caller tries to store AI output as an observation.
        """
        source_type = source_type.strip()
        collector = collector.strip()

        assessment: ReliabilityAssessment | None = None
        if source_reliability is None:
            assessment = self.reliability.assess(
                kind=source_kind or source_type,
                context=source_context,
            )
            source_reliability = assessment.reliability

        if not source_type:
            raise EvidenceError("Source type is required")
        if not collector:
            raise EvidenceError("Collector is required")
        if not raw_value.strip():
            raise EvidenceError("Raw value is required")

        if source_reliability is SourceReliability.NOT_A_SOURCE:
            raise EvidenceError(
                "AI output cannot be recorded as evidence; record it as an Inference"
            )

        if observed_at is not None and observed_at > datetime.now(UTC):
            raise EvidenceError("observed_at cannot be in the future")

        normalized = (normalized_value or raw_value).strip()
        if not normalized:
            raise EvidenceError("Normalized value is required")

        fingerprint = content_fingerprint(
            source_type=source_type,
            data_type=data_type,
            normalized_value=normalized,
        )

        existing = self._by_fingerprint.get(fingerprint)
        if existing is not None:
            return EvidenceIntake(evidence=existing, is_duplicate=True)

        score = (
            confidence
            if confidence is not None
            else DEFAULT_CONFIDENCE_BY_RELIABILITY.get(source_reliability, 0.5)
        )
        explanation = confidence_explanation or (
            assessment.reason
            if assessment is not None
            else f"{source_reliability.value} reliability {source_type} observed by {collector}"
        )

        evidence = Evidence(
            id=str(uuid4()),
            source_type=source_type,
            source_url=source_url.strip() if source_url and source_url.strip() else None,
            collector=collector,
            observed_at=observed_at,
            content_hash=fingerprint,
            data_type=data_type,
            raw_value=_bounded(raw_value.strip()),
            normalized_value=normalized,
            confidence=Confidence(score=score, explanation=explanation),
            source_reliability=source_reliability,
            verification_state=verification_state,
        )

        self.evidence_items.append(evidence)
        self._by_fingerprint[fingerprint] = evidence
        return EvidenceIntake(evidence=evidence, is_duplicate=False)

    def find_by_fingerprint(self, fingerprint: str) -> Evidence | None:
        """Return evidence with this content fingerprint, if known."""
        return self._by_fingerprint.get(fingerprint)

    def list_evidence(
        self,
        *,
        data_type: EvidenceType | None = None,
        collector: str | None = None,
    ) -> list[Evidence]:
        """Return recorded evidence, optionally filtered."""
        items = list(self.evidence_items)
        if data_type is not None:
            items = [e for e in items if e.data_type is data_type]
        if collector is not None:
            items = [e for e in items if e.collector == collector]
        return items

    def mark_verified(
        self, evidence_id: str, *, state: VerificationState
    ) -> Evidence:
        """Update the verification state of a stored evidence record."""
        for evidence in self.evidence_items:
            if evidence.id == evidence_id:
                evidence.verification_state = state
                return evidence
        raise EvidenceError(f"No evidence with ID {evidence_id!r}")

    @classmethod
    def from_evidence(cls, items: list[Evidence]) -> EvidenceService:
        """Rebuild a service around evidence already attached to an investigation."""
        service = cls(evidence_items=list(items))
        for evidence in service.evidence_items:
            if evidence.content_hash:
                service._by_fingerprint[evidence.content_hash] = evidence
        return service
