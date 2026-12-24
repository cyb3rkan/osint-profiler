"""An investigation as a versioned document (§49).

Every other reporting surface in this package renders for a person reading a
terminal. This one renders for a program — a diffing script, an importer, §56's
API, a version of this platform that does not exist yet. That difference drives
three decisions worth stating.

**The schema is versioned, and the version is the first thing in the file.** A
consumer that has to infer which shape it received by probing for keys will
guess wrong exactly once, on the release that changes something. `schema_version`
sits at the top level so the check is unconditional and cheap. It is bumped when
a field's meaning changes or one is removed — additive fields do not bump it,
since a consumer that ignores unknown keys keeps working.

**Provenance survives the round trip.** §22 requires that any relation can
answer "why?", and an export that flattens findings into readable prose destroys
exactly the link that answers it. Evidence keeps its identifiers here and
entities and relations keep their `evidence_ids`, so the graph a consumer
rebuilds is the graph the platform reasoned over — not a summary of it.

**Absence is stated, never implied.** §24's distinction, in serialised form: an
investigation with no contradictions and an investigation whose contradiction
engine never ran both produce `[]`. So the export carries what the run actually
did — its status, its collected totals, its unexamined dimensions, its silent
collectors — beside the findings. A consumer computing statistics over many
exports would otherwise average thorough runs together with runs that never
started, and nothing in the file would reveal it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from osint_profiler.core.contradiction.model import Claim
from osint_profiler.core.models import Entity, Evidence, Relation
from osint_profiler.core.reporting.dashboard import Dashboard
from osint_profiler.core.reporting.masking import (
    MASK_MARKER,
    MaskingNote,
    MaskPolicy,
    describe,
    mask_url,
    mask_value,
)
from osint_profiler.core.timeline.model import TimePoint

#: The shape of the document this module writes.
#:
#: Bumped on removal or change of meaning; additive fields do not bump it. A
#: consumer should refuse a major version it does not know rather than
#: best-effort its way through a shape that may have moved underneath it.
SCHEMA_VERSION = "1.0"

#: Named in the file so a consumer can tell a platform export from any other
#: JSON it is handed, without matching on filename.
DOCUMENT_KIND = "osint-profiler.investigation"


@dataclass(frozen=True, slots=True)
class ExportOptions:
    """What to include and what to withhold.

    Defaults are the honest ones rather than the safe-looking ones: nothing
    masked, everything included. A default that quietly dropped data would mean
    the common invocation produces a file that disagrees with the local
    investigation, and nothing in the file would say why.
    """

    policy: MaskPolicy = MaskPolicy.NONE
    #: Whether to carry every observation. Off produces a document of findings
    #: without their basis, which §22 makes unciteable — worth allowing for
    #: size, never worth defaulting to.
    include_evidence: bool = True
    include_graph: bool = True
    include_timeline: bool = True


def export_investigation(
    dashboard: Dashboard,
    *,
    evidence: list[Evidence],
    entities: list[Entity],
    relations: list[Relation],
    options: ExportOptions | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Render one investigation as a versioned, machine-readable document.

    Takes an assembled `Dashboard` rather than deriving its own findings. The
    two must agree: an export whose contradiction count differs from the one on
    screen leaves an operator with two numbers and no way to choose, and §47
    already settled that every engine is called once.
    """
    opts = options or ExportOptions()
    note = describe(opts.policy)
    stamped = now or datetime.now(UTC)

    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": DOCUMENT_KIND,
        "exported_at": stamped.isoformat(),
        "masking": _masking_section(note),
        "caveat": dashboard.caveat(),
        "investigation": _investigation_section(dashboard),
        "coverage": _coverage_section(dashboard),
        "identity": _identity_section(dashboard),
        "findings": _findings_section(dashboard),
        "critic": _critic_section(dashboard, opts.policy),
        "exposure": _exposure_section(dashboard),
    }

    if opts.include_evidence:
        document["evidence"] = [
            _evidence_entry(item, opts.policy) for item in evidence
        ]
    if opts.include_graph:
        document["graph"] = _graph_section(entities, relations, opts.policy)
    if opts.include_timeline:
        document["timeline"] = _timeline_section(dashboard)

    return document


def _masking_section(note: MaskingNote) -> dict[str, Any]:
    """What was withheld, and what withholding did not accomplish."""
    return {
        "policy": note.policy.value,
        "applied": list(note.applied),
        "limitation": note.limitation,
    }


def _investigation_section(dashboard: Dashboard) -> dict[str, Any]:
    """Which run produced this, and whether it finished.

    `status` and `is_complete` are both present although one implies the other.
    A consumer filtering for usable exports should not have to enumerate which
    of the lifecycle's terminal states count as finished.
    """
    investigation = dashboard.investigation
    return {
        "id": investigation.id,
        "engagement_id": investigation.engagement_id,
        "title": investigation.title,
        "status": investigation.status.value,
        "depth": investigation.depth.value,
        "created_at": investigation.created_at.isoformat(),
        "is_complete": dashboard.is_complete,
    }


def _coverage_section(dashboard: Dashboard) -> dict[str, Any]:
    """What the run did, so its findings can be read in proportion.

    The section that keeps the rest of the document honest. Findings alone
    cannot distinguish a thorough run that found little from a run that barely
    executed, and a consumer aggregating exports would silently mix the two.
    """
    breakdown = dashboard.evidence
    return {
        "evidence_total": breakdown.total,
        "evidence_verified": breakdown.verified,
        "evidence_unverified": breakdown.unverified,
        "evidence_conflicting": breakdown.conflicting,
        "evidence_weak": breakdown.weak,
        "verified_fraction": breakdown.verified_fraction,
        "silent_collectors": list(dashboard.silent_collectors),
        #: True when the document rests on too little to read as a picture.
        #: Carried as a flag because the alternative is every consumer
        #: reimplementing the threshold, and disagreeing about it.
        "is_thin": dashboard.is_thin,
    }


def _identity_section(dashboard: Dashboard) -> dict[str, Any]:
    """Who the investigation was about, and how firmly it knew.

    `candidates` and `is_ambiguous` travel with the confidence for the reason
    §47 gives: everything else in the document describes whoever this resolved
    to, so a confident number over an unresolved identity makes the whole file
    wrong at once (§20).
    """
    identity = dashboard.identity
    return {
        "resolved": identity.is_resolved,
        "confirmed": identity.is_confirmed,
        "confidence": identity.confidence,
        "candidates": identity.candidates,
        "is_ambiguous": identity.is_ambiguous,
    }


def _findings_section(dashboard: Dashboard) -> dict[str, Any]:
    """What competes and what is missing.

    Every conflict is exported, not only the contradictions. §24's central
    distinction is that a subject who moved city and a subject two sources
    disagree about look identical until the engine classifies them, and an
    export carrying only the CONTRADICTION subset would throw that
    classification away — leaving a consumer to rediscover it, or to read an
    ordinary change of employer as a dispute.

    Gaps are likewise exported in full rather than filtered to the
    high-priority ones. §25's whole point is that what an investigation could
    not establish is itself a finding, and a consumer that receives only the
    urgent subset cannot tell a quiet investigation from a shallow one.
    """
    contradictions = dashboard.contradictions
    gaps = dashboard.gaps

    return {
        "conflicts": [
            {
                "attribute": conflict.attribute,
                "kind": conflict.kind.value,
                "severity": conflict.severity.value,
                # The explanation is the engine's reasoning about why these
                # two claims compete — an inference, and marked as one so a
                # consumer never files it beside observed evidence (§16).
                "explanation": conflict.explanation,
                "explanation_kind": "inference",
                "classification_confidence": conflict.classification_confidence,
                "needs_attention": conflict.needs_attention,
                "left": _claim(conflict.left),
                "right": _claim(conflict.right),
                "evidence_ids": list(conflict.evidence_ids),
            }
            for conflict in contradictions.conflicts
        ],
        "contradiction_count": len(contradictions.contradictions),
        "conflicts_needing_attention": len(contradictions.needs_attention),
        "is_consistent": contradictions.is_consistent,
        "gaps": [
            {
                "area": gap.area,
                "kind": gap.kind.value,
                "priority": gap.priority.value,
                "detail": gap.detail,
                "suggestion": gap.suggestion,
                "value": gap.value,
                "confidence": gap.confidence,
                "evidence_ids": list(gap.evidence_ids),
            }
            for gap in gaps.gaps
        ],
        "gaps_high_priority": len(gaps.high_priority),
        "covered_areas": list(gaps.covered_areas),
        "coverage": gaps.coverage,
        "needs_attention": dashboard.needs_attention,
    }


def _critic_section(dashboard: Dashboard, policy: MaskPolicy) -> dict[str, Any]:
    """What the critic found wrong with claims a model made.

    `review` is empty when no review was recorded, which is not the same as one
    that found nothing. A claim is free text and may quote a contact detail, so
    masking withholds it whole.
    """

    def text(value: str) -> str:
        return MASK_MARKER if policy.masks_contact else value

    investigation = dashboard.investigation
    return {
        "review": investigation.critic,
        "critiques": [
            {
                "inference_id": item.inference_id,
                "defect": item.defect,
                "claim": text(item.claim),
                "claim_kind": "inference",
                "reason": text(item.reason),
            }
            for item in investigation.critiques
        ],
    }


def _claim(claim: Claim) -> dict[str, Any]:
    """One side of a conflict, with what dates it and what supports it.

    `valid_from` and `valid_to` are what let a consumer see why the engine
    called something a succession rather than a contradiction. Without them
    the classification is an assertion the reader has to take on trust.
    """
    return {
        "value": claim.value,
        "confidence": claim.confidence,
        "source_key": claim.source_key,
        "valid_from": _point(claim.valid_from),
        "valid_to": _point(claim.valid_to),
        "evidence_ids": list(claim.evidence_ids),
    }


def _point(point: TimePoint | None) -> dict[str, Any] | None:
    """A bound on a claim, keeping how precisely it is known.

    A year inferred from a graduation and an exact timestamp serialise to the
    same ISO string, so `precision` and `basis` travel with every one (§23).
    """
    if point is None:
        return None
    return {
        "when": point.when.isoformat(),
        "basis": point.basis.value,
        "precision": point.precision.value,
    }


def _exposure_section(dashboard: Dashboard) -> dict[str, Any]:
    """How much of the subject is findable, and from how much looking.

    `unexamined` is as load-bearing as the score. §45 scores only the
    dimensions a run reached, so a low score over two dimensions and a low
    score over eight are different findings that serialise to the same number.
    """
    exposure = dashboard.exposure
    return {
        "level": exposure.level.value,
        "score": exposure.score,
        "is_conclusive": exposure.is_conclusive,
        "dimensions": [
            {
                "dimension": item.dimension.value,
                "score": item.score,
                "finding": item.finding,
                "evidence_ids": list(item.evidence_ids),
            }
            for item in exposure.dimensions
        ],
        "unexamined": [item.value for item in exposure.unexamined],
        "implications": _implications(dashboard),
    }


def _implications(dashboard: Dashboard) -> dict[str, Any]:
    """What the exposure means defensively, and on what basis.

    Each implication is marked as an inference. §16 draws the line the whole
    platform rests on — evidence is observed, everything else is reasoned — and
    a JSON consumer has none of the visual cues a terminal reader gets. Without
    the marker, "targeted phishing exposure" reads exactly like something a
    source said, and §46's defensive analysis becomes a claim about the world.
    """
    report = dashboard.implications
    return {
        "kind": "inference",
        "is_conclusive": report.is_conclusive,
        "caveat": report.caveat(),
        "items": [
            {
                "kind": item.kind.value,
                "consequence": item.consequence,
                "guidance": item.guidance,
                "dimensions": [dim.value for dim in item.dimensions],
                "evidence_ids": list(item.evidence_ids),
                "is_supported": item.is_supported,
            }
            for item in report.implications
        ],
    }


def _evidence_entry(item: Evidence, policy: MaskPolicy) -> dict[str, Any]:
    """One observation, with the provenance needed to cite it.

    `raw_value` is dropped under any masking policy rather than starred. §17
    asks for raw source text to be kept minimal, and raw text is where
    incidental personal data that nothing asked for ends up — a scraped page
    carrying a bystander's phone number. The normalised value is what the
    platform reasons over, so the finding survives.
    """
    entry: dict[str, Any] = {
        "id": item.id,
        "collector": item.collector,
        "source_type": item.source_type,
        "source_url": mask_url(item.source_url, policy=policy),
        "data_type": item.data_type.value,
        "normalized_value": mask_value(
            item.normalized_value, policy=policy, data_type=item.data_type.value
        ),
        "confidence": item.confidence.score,
        "confidence_explanation": item.confidence.explanation,
        "source_reliability": item.source_reliability.value,
        "verification_state": item.verification_state.value,
        "collected_at": item.collected_at.isoformat(),
        "observed_at": item.observed_at.isoformat() if item.observed_at else None,
        "content_hash": item.content_hash,
    }

    if not policy.drops_raw:
        entry["raw_value"] = item.raw_value

    return entry


def _graph_section(
    entities: list[Entity], relations: list[Relation], policy: MaskPolicy
) -> dict[str, Any]:
    """The graph as nodes and edges, with every edge's basis intact.

    Exported from the stored entities and relations rather than from the
    runtime `KnowledgeGraph`, so what a consumer reconstructs is what the
    platform persisted. `evidence_ids` on every edge is what makes §22's "why?"
    answerable after the file leaves this machine.
    """
    return {
        "entities": [
            {
                "id": entity.id,
                "entity_type": entity.entity_type,
                "name": entity.name,
                "confidence": entity.confidence.score,
                "evidence_ids": list(entity.evidence_ids),
            }
            for entity in entities
        ],
        "relations": [
            {
                "id": relation.id,
                "source": relation.source,
                "target": relation.target,
                "relation_type": relation.relation_type,
                "confidence": relation.confidence.score,
                "verification_state": relation.verification_state.value,
                "evidence_ids": list(relation.evidence_ids),
                "observed_at": _iso(relation.observed_at),
                "valid_from": _iso(relation.valid_from),
                "valid_to": _iso(relation.valid_to),
            }
            for relation in relations
        ],
    }


def _timeline_section(dashboard: Dashboard) -> dict[str, Any]:
    """When things happened, and how precisely that is known.

    `precision` and `basis` travel with every point. §23 keeps them because an
    exact timestamp and a year inferred from a graduation serialise to the same
    ISO string, and a consumer sorting by date would treat them as equally firm.

    `undated` is carried for the same reason as `unexamined` above: findings
    with no time are absent from `entries`, and an empty timeline over
    forty undated findings should not read as a quiet one.
    """
    timeline = dashboard.timeline
    return {
        "entries": [
            {
                "id": entry.id,
                "label": entry.label,
                "category": entry.category,
                "when": entry.point.when.isoformat(),
                "basis": entry.point.basis.value,
                "precision": entry.point.precision.value,
                "until": entry.until.when.isoformat() if entry.until else None,
                "evidence_ids": list(entry.evidence_ids),
                "source_url": entry.source_url,
            }
            for entry in timeline.entries
        ],
        "undated": list(timeline.undated),
    }


def _iso(value: datetime | None) -> str | None:
    """Serialise an optional timestamp, keeping None as null."""
    return value.isoformat() if value else None
