"""Tests for the JSON export (§49).

An export is read by a program, usually on a different machine, often months
later, and always without the terminal that produced it. Every caveat the CLI
prints is absent by then, so what the document itself carries is the whole of
what the reader gets. That shapes what these tests protect:

**The document must be self-describing.** A consumer has to be able to tell
which schema it received before it parses anything else.

**Absence must be distinguishable from silence.** Empty findings mean one of
two opposite things — nothing conflicts, or nothing ran — and the coverage
section is what separates them once the terminal is gone.

**Provenance must survive.** §22 requires any relation to answer "why?", and a
serialised graph whose edges lost their evidence ids cannot.

**Masking must not lie.** A withheld value must remain visibly present, and the
document must never imply it has been anonymised when it has not.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from osint_profiler.core.models import (
    Confidence,
    CritiqueRecord,
    Entity,
    Evidence,
    EvidenceType,
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Relation,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.reporting import build_dashboard
from osint_profiler.core.reporting.export import (
    DOCUMENT_KIND,
    SCHEMA_VERSION,
    ExportOptions,
    export_investigation,
)
from osint_profiler.core.reporting.masking import MASK_MARKER, MaskPolicy

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def investigation(
    status: InvestigationStatus = InvestigationStatus.COMPLETED,
) -> Investigation:
    return Investigation(
        id="inv-1",
        engagement_id="eng-1",
        title="Case",
        depth=InvestigationDepth.STANDARD,
        status=status,
    )


def evidence(
    identifier: str = "ev-1",
    *,
    collector: str = "github",
    data_type: EvidenceType = EvidenceType.OBSERVATION,
    raw: str = "raw source text",
    normalized: str = "value",
    url: str | None = "https://github.test/someone/profile",
    state: VerificationState = VerificationState.UNVERIFIED,
) -> Evidence:
    return Evidence(
        id=identifier,
        source_type=collector,
        source_url=url,
        collector=collector,
        data_type=data_type,
        raw_value=raw,
        normalized_value=normalized,
        confidence=Confidence(score=0.6, explanation="one source"),
        source_reliability=SourceReliability.MEDIUM,
        verification_state=state,
    )


def entity(
    identifier: str = "e1",
    name: str = "Someone",
    kind: str = "person",
    *,
    evidence_ids: list[str] | None = None,
) -> Entity:
    return Entity(
        id=identifier,
        entity_type=kind,
        name=name,
        confidence=Confidence(score=0.7),
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
    )


def relation(
    *,
    source: str = "e1",
    target: str = "e2",
    kind: str = "worked_at",
    evidence_ids: list[str] | None = None,
) -> Relation:
    return Relation(
        id="r1",
        source=source,
        target=target,
        relation_type=kind,
        confidence=Confidence(score=0.8),
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
    )


def document(
    *,
    status: InvestigationStatus = InvestigationStatus.COMPLETED,
    evidence_items: list[Evidence] | None = None,
    entities: list[Entity] | None = None,
    relations: list[Relation] | None = None,
    known_collectors: list[str] | None = None,
    options: ExportOptions | None = None,
) -> dict:
    items = evidence_items if evidence_items is not None else [evidence()]
    nodes = entities if entities is not None else [entity()]
    edges = relations if relations is not None else []

    dashboard = build_dashboard(
        investigation(status),
        evidence=items,
        entities=nodes,
        relations=edges,
        known_collectors=known_collectors,
    )

    return export_investigation(
        dashboard,
        evidence=items,
        entities=nodes,
        relations=edges,
        options=options,
        now=datetime(2026, 8, 14, 12, 0, tzinfo=UTC),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTheDocumentDescribesItself:
    """A consumer must know what it received before it parses anything."""

    def test_the_schema_version_is_present(self) -> None:
        assert document()["schema_version"] == SCHEMA_VERSION

    def test_the_document_names_its_kind(self) -> None:
        """So a consumer need not match on filename to identify it."""
        assert document()["kind"] == DOCUMENT_KIND

    def test_the_export_is_timestamped(self) -> None:
        assert document()["exported_at"] == "2026-08-14T12:00:00+00:00"

    def test_the_whole_document_is_json_serialisable(self) -> None:
        """Every value must survive `json.dumps` without a custom encoder.

        Enums and datetimes are the usual offenders, and the failure only
        appears at the moment the file is written.
        """
        payload = document(
            relations=[relation()],
            entities=[entity(), entity("e2", "Example Ltd", "organization")],
        )
        assert json.loads(json.dumps(payload)) == payload


class TestTheDocumentAgreesWithTheDashboard:
    """An export that disagrees with the screen leaves an operator with two
    numbers and no way to choose."""

    def test_evidence_totals_match_the_dashboard(self) -> None:
        items = [evidence("ev-1"), evidence("ev-2")]
        dashboard = build_dashboard(
            investigation(), evidence=items, entities=[entity()], relations=[]
        )
        payload = export_investigation(
            dashboard, evidence=items, entities=[entity()], relations=[]
        )

        assert payload["coverage"]["evidence_total"] == dashboard.evidence.total

    def test_the_caveat_is_the_dashboard_caveat(self) -> None:
        dashboard = build_dashboard(
            investigation(),
            evidence=[evidence()],
            entities=[entity()],
            relations=[],
        )
        payload = export_investigation(
            dashboard, evidence=[evidence()], entities=[entity()], relations=[]
        )

        assert payload["caveat"] == dashboard.caveat()

    def test_exposure_matches_the_dashboard(self) -> None:
        dashboard = build_dashboard(
            investigation(),
            evidence=[evidence()],
            entities=[entity()],
            relations=[],
        )
        payload = export_investigation(
            dashboard, evidence=[evidence()], entities=[entity()], relations=[]
        )

        assert payload["exposure"]["score"] == dashboard.exposure.score
        assert payload["exposure"]["level"] == dashboard.exposure.level.value


class TestAbsenceIsDistinguishableFromSilence:
    """Empty findings mean either 'nothing conflicts' or 'nothing ran', and
    once the terminal is gone the document is all that separates them."""

    def test_an_empty_run_reports_that_it_is_thin(self) -> None:
        payload = document(evidence_items=[], entities=[])
        assert payload["coverage"]["is_thin"] is True

    def test_an_empty_run_says_so_in_its_caveat(self) -> None:
        payload = document(evidence_items=[], entities=[])
        assert "collected nothing" in payload["caveat"]

    def test_silent_collectors_are_named(self) -> None:
        """A source that produced nothing is a fact about the run."""
        payload = document(
            evidence_items=[evidence(collector="github")],
            known_collectors=["github", "domain", "web"],
        )

        assert payload["coverage"]["silent_collectors"] == ["domain", "web"]

    def test_unexamined_exposure_dimensions_are_named(self) -> None:
        """A low score over two dimensions and one over eight serialise to the
        same number; only `unexamined` separates them."""
        payload = document()
        assert payload["exposure"]["unexamined"]
        assert payload["exposure"]["is_conclusive"] is False

    def test_an_unfinished_run_is_marked_incomplete(self) -> None:
        payload = document(status=InvestigationStatus.PAUSED)

        assert payload["investigation"]["is_complete"] is False
        assert payload["investigation"]["status"] == "paused"


class TestProvenanceSurvives:
    """§22: a relation must be able to answer 'why?' after the file leaves
    this machine."""

    def test_relations_keep_their_evidence_ids(self) -> None:
        payload = document(
            entities=[entity(), entity("e2", "Example Ltd", "organization")],
            relations=[relation(evidence_ids=["ev-1", "ev-2"])],
        )

        exported = payload["graph"]["relations"][0]
        assert exported["evidence_ids"] == ["ev-1", "ev-2"]

    def test_entities_keep_their_evidence_ids(self) -> None:
        payload = document(entities=[entity(evidence_ids=["ev-1"])])
        assert payload["graph"]["entities"][0]["evidence_ids"] == ["ev-1"]

    def test_evidence_keeps_the_identifiers_findings_cite(self) -> None:
        payload = document(evidence_items=[evidence("ev-7")])
        assert payload["evidence"][0]["id"] == "ev-7"

    def test_every_cited_evidence_id_resolves_within_the_document(self) -> None:
        """The property that makes provenance usable rather than decorative."""
        payload = document(
            entities=[entity(), entity("e2", "Example Ltd", "organization")],
            relations=[relation()],
        )

        known = {item["id"] for item in payload["evidence"]}
        for edge in payload["graph"]["relations"]:
            assert set(edge["evidence_ids"]) <= known

    def test_evidence_keeps_its_source_url_unmasked_by_default(self) -> None:
        payload = document()
        assert (
            payload["evidence"][0]["source_url"]
            == "https://github.test/someone/profile"
        )


class TestInferenceIsMarkedAsInference:
    """§16: a JSON consumer has none of the terminal's visual cues, so what
    was reasoned must say so in the data."""

    def test_implications_are_labelled_as_inference(self) -> None:
        assert document()["exposure"]["implications"]["kind"] == "inference"

    def test_conflict_explanations_are_labelled_as_inference(self) -> None:
        payload = document()
        for conflict in payload["findings"]["conflicts"]:
            assert conflict["explanation_kind"] == "inference"


class TestMaskingDoesNotLie:
    """A withheld value that vanishes reads as a value that was never found —
    the opposite intelligence finding."""

    def test_an_unmasked_export_says_nothing_was_masked(self) -> None:
        payload = document()
        assert payload["masking"]["policy"] == "none"
        assert payload["masking"]["applied"] == []

    def test_the_limitation_is_stated_even_when_nothing_is_masked(self) -> None:
        """The unmasked file is the one that carries everything; a note that
        appeared only on masked exports would make its absence read as safety.
        """
        assert "does not anonymise" in document()["masking"]["limitation"]

    def test_masking_keeps_the_field_present(self) -> None:
        payload = document(
            evidence_items=[
                evidence(data_type=EvidenceType.OBSERVATION, normalized="value")
            ],
            options=ExportOptions(policy=MaskPolicy.STANDARD),
        )

        assert "normalized_value" in payload["evidence"][0]

    def test_raw_source_text_is_dropped_under_masking(self) -> None:
        """§17: raw text is where incidental personal data hides."""
        payload = document(options=ExportOptions(policy=MaskPolicy.STANDARD))
        assert "raw_value" not in payload["evidence"][0]

    def test_raw_source_text_is_present_when_nothing_is_masked(self) -> None:
        payload = document()
        assert payload["evidence"][0]["raw_value"] == "raw source text"

    def test_strict_reduces_source_urls_to_their_host(self) -> None:
        payload = document(options=ExportOptions(policy=MaskPolicy.STRICT))

        url = payload["evidence"][0]["source_url"]
        assert url == f"https://github.test/{MASK_MARKER}"

    def test_standard_leaves_source_urls_intact(self) -> None:
        """A profile URL is often the finding itself."""
        payload = document(options=ExportOptions(policy=MaskPolicy.STANDARD))
        assert (
            payload["evidence"][0]["source_url"]
            == "https://github.test/someone/profile"
        )

    def test_the_applied_list_describes_what_happened(self) -> None:
        payload = document(options=ExportOptions(policy=MaskPolicy.STRICT))
        applied = payload["masking"]["applied"]

        assert any("raw source text" in line for line in applied)
        assert any("URLs" in line for line in applied)


class TestOptionalSections:
    """Sections can be omitted for size, but the omission must be plain."""

    def test_evidence_can_be_omitted(self) -> None:
        payload = document(options=ExportOptions(include_evidence=False))
        assert "evidence" not in payload

    def test_the_graph_can_be_omitted(self) -> None:
        payload = document(options=ExportOptions(include_graph=False))
        assert "graph" not in payload

    def test_the_timeline_can_be_omitted(self) -> None:
        payload = document(options=ExportOptions(include_timeline=False))
        assert "timeline" not in payload

    def test_coverage_survives_every_omission(self) -> None:
        """Whatever else is dropped, the run's own shape must remain — it is
        what stops a trimmed export from reading as a thorough one."""
        payload = document(
            options=ExportOptions(
                include_evidence=False,
                include_graph=False,
                include_timeline=False,
            )
        )

        assert payload["coverage"]["evidence_total"] == 1
        assert payload["masking"]["limitation"]

    def test_everything_is_included_by_default(self) -> None:
        payload = document()

        assert "evidence" in payload
        assert "graph" in payload
        assert "timeline" in payload


class TestIdentityTravelsWithItsStanding:
    """§20: a confident number over a wrong resolution makes every other
    section of the file wrong at once."""

    def test_ambiguity_is_reported_rather_than_averaged(self) -> None:
        payload = document(
            entities=[
                entity("e1", "Someone", "person"),
                entity("e2", "Someone Else", "person"),
            ]
        )

        assert payload["identity"]["candidates"] == 2
        assert payload["identity"]["is_ambiguous"] is True

    def test_an_unresolved_identity_is_marked_unresolved(self) -> None:
        payload = document(entities=[])

        assert payload["identity"]["resolved"] is False
        assert payload["identity"]["confidence"] == 0.0

    def test_confidence_travels_with_whether_the_gate_opened(self) -> None:
        payload = document(status=InvestigationStatus.INSUFFICIENT_SEED)

        assert payload["identity"]["confirmed"] is False
        assert payload["investigation"]["status"] == "insufficient_seed"


class TestTimelineKeepsHowFirmlyDatesAreKnown:
    """§23: an exact timestamp and an inferred year serialise to the same ISO
    string, and a consumer sorting by date would treat them as equally firm."""

    def test_undated_findings_are_carried(self) -> None:
        """An empty timeline over undated findings must not read as quiet."""
        payload = document()
        assert "undated" in payload["timeline"]

    def test_entries_carry_basis_and_precision(self) -> None:
        payload = document(
            evidence_items=[
                evidence(
                    "ev-1",
                    data_type=EvidenceType.PROFILE,
                    normalized="2024-01-01",
                )
            ]
        )

        for entry in payload["timeline"]["entries"]:
            assert "basis" in entry
            assert "precision" in entry


@pytest.mark.parametrize(
    "policy",
    [MaskPolicy.NONE, MaskPolicy.STANDARD, MaskPolicy.STRICT],
)
def test_every_policy_produces_a_serialisable_document(
    policy: MaskPolicy,
) -> None:
    payload = document(
        entities=[entity(), entity("e2", "Example Ltd", "organization")],
        relations=[relation()],
        options=ExportOptions(policy=policy),
    )

    assert json.loads(json.dumps(payload))["masking"]["policy"] == policy.value


class TestTheCriticsReview:
    @pytest.mark.parametrize("policy", list(MaskPolicy))
    def test_it_is_exported_and_its_text_is_withheld_when_masking(
        self, policy: MaskPolicy
    ) -> None:
        target = investigation()
        target.critic = "1 defect(s) in 1 claim(s)"
        target.critiques = [
            CritiqueRecord(
                inference_id="i1",
                claim="Reachable at ada@example.org",
                defect="unsupported",
                reason="no cited evidence for: ada@example.org",
            )
        ]
        dashboard = build_dashboard(target, evidence=[], entities=[], relations=[])

        document = export_investigation(
            dashboard, evidence=[], entities=[], relations=[], options=ExportOptions(policy=policy)
        )

        section = document["critic"]
        assert section["review"] == "1 defect(s) in 1 claim(s)"
        (entry,) = section["critiques"]
        assert (entry["inference_id"], entry["defect"]) == ("i1", "unsupported")
        if policy is MaskPolicy.NONE:
            assert entry["reason"] == "no cited evidence for: ada@example.org"
        else:
            assert entry["claim"] == entry["reason"] == MASK_MARKER
            assert "ada@example.org" not in json.dumps(document)
            assert any("critic" in item for item in document["masking"]["applied"])
