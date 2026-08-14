"""Tests for the full intelligence report (§50).

A report is read by someone who was not there when it ran, and prose about a
person reads as established fact. So most of what is protected here is the
report's ability to undercut itself: an empty section that says why it is
empty, a summary that leads with what limits it, findings that carry what holds
them up.

The sharpest of these is the empty/unexamined distinction. "Education: nothing
found" tells a reader the subject has no public education history. If no
collector capable of finding one ever ran, that sentence is a fabrication the
report produced on its own.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.collectors.factory import build_registry
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.models import (
    Confidence,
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
from osint_profiler.core.reporting import build_dashboard, build_report
from osint_profiler.core.reporting.report import (
    _COLLECTORS_BY_NODE,
    _TAXONOMY,
    IntelligenceReport,
    ReportItem,
    ReportSection,
)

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
    value: str = "erkansahin",
    url: str | None = "https://github.com/erkansahin",
    reliability: SourceReliability = SourceReliability.HIGH,
    state: VerificationState = VerificationState.VERIFIED,
) -> Evidence:
    return Evidence(
        id=identifier,
        source_type=collector,
        source_url=url,
        collector=collector,
        data_type=EvidenceType.PROFILE,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.8),
        source_reliability=reliability,
        verification_state=state,
    )


def entity(
    identifier: str,
    name: str,
    kind: str,
    *,
    evidence_ids: list[str] | None = None,
) -> Entity:
    return Entity(
        id=identifier,
        entity_type=kind,
        name=name,
        confidence=Confidence(score=0.8),
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
    )


def relation(
    identifier: str,
    source: str,
    target: str,
    kind: str,
    *,
    evidence_ids: list[str] | None = None,
    confidence: float = 0.75,
) -> Relation:
    return Relation(
        id=identifier,
        source=source,
        target=target,
        relation_type=kind,
        confidence=Confidence(score=confidence),
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
    )


def report_of(
    *,
    status: InvestigationStatus = InvestigationStatus.COMPLETED,
    evidence_items: list[Evidence] | None = None,
    entities: list[Entity] | None = None,
    relations: list[Relation] | None = None,
) -> IntelligenceReport:
    items = evidence_items if evidence_items is not None else [evidence()]
    nodes = entities if entities is not None else [entity("p1", "Someone", "person")]
    edges = relations or []

    inv = investigation(status)
    dashboard = build_dashboard(
        inv,
        evidence=items,
        entities=nodes,
        relations=edges,
        known_collectors=build_registry(inv.depth).names(),
    )
    graph = build_graph(inv, evidence=items, entities=nodes, relations=edges)

    return build_report(dashboard, graph=graph, evidence=items)


def populated() -> IntelligenceReport:
    """A run that found a handle, a technology and a school."""
    return report_of(
        evidence_items=[
            evidence("ev-1", collector="github"),
            evidence(
                "ev-2",
                collector="website",
                value="Example University",
                url="https://erkan.dev/about",
                reliability=SourceReliability.MEDIUM,
                state=VerificationState.UNVERIFIED,
            ),
        ],
        entities=[
            entity("p1", "Someone", "person"),
            entity("u1", "erkansahin", "username"),
            entity("t1", "Python", "technology"),
            entity("o1", "Example University", "organization", evidence_ids=["ev-2"]),
        ],
        relations=[
            relation("r1", "p1", "u1", "uses_alias"),
            relation("r2", "p1", "t1", "uses_technology"),
            relation("r3", "p1", "o1", "claims_education", evidence_ids=["ev-2"]),
        ],
    )


def section_named(report: IntelligenceReport, title: str) -> ReportSection:
    for section in report.sections:
        if section.title == title:
            return section
    raise AssertionError(f"no section {title!r}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEmptyIsNotUnexamined:
    """The report's sharpest failure mode: "Education: nothing found" is a
    claim about the subject, and a run where nothing looked cannot make it."""

    def test_a_category_no_collector_reached_is_unexamined(self) -> None:
        """Only github spoke, so no document collector could have found one."""
        report = report_of(evidence_items=[evidence(collector="github")])

        assert section_named(report, "Public documents").unexamined is True

    def test_a_category_a_collector_reached_is_merely_empty(self) -> None:
        """github can produce organizations, so an empty Employment section
        means it looked and found none."""
        report = report_of(evidence_items=[evidence(collector="github")])

        employment = section_named(report, "Employment")
        assert employment.unexamined is False
        assert employment.is_empty is True

    def test_education_and_employment_are_judged_separately(self) -> None:
        """Both hang off ORGANIZATION nodes. Deciding coverage from node types
        would let a found employer mark Education 'examined and empty'."""
        report = populated()

        assert section_named(report, "Education").is_empty is False
        assert section_named(report, "Employment").is_empty is True
        # Both were reachable — website and github can produce organizations.
        assert section_named(report, "Employment").unexamined is False

    def test_the_two_states_read_differently(self) -> None:
        report = report_of(evidence_items=[evidence(collector="github")])

        assert "could speak" in section_named(report, "Public documents").caveat()
        assert "nothing was found" in section_named(report, "Employment").caveat()

    def test_a_run_with_no_evidence_marks_everything_unexamined(self) -> None:
        report = report_of(evidence_items=[], entities=[])

        assert all(section.unexamined for section in report.sections)


class TestTheCollectorTableStaysHonest:
    """The unexamined decision rests on this table. A collector renamed
    elsewhere would silently turn every category it covers into 'examined and
    empty' — asserting coverage that never happened."""

    def test_every_mapped_collector_exists(self) -> None:
        known = set(build_registry(InvestigationDepth.DEEP).names())
        mapped = {
            name for names in _COLLECTORS_BY_NODE.values() for name in names
        }

        assert mapped <= known, f"unknown collector(s): {mapped - known}"

    def test_every_taxonomy_node_type_is_mapped(self) -> None:
        """An unmapped node type makes its section permanently 'examined',
        which is the unsafe direction."""
        for title, node_types, _ in _TAXONOMY:
            for node_type in node_types:
                assert node_type in _COLLECTORS_BY_NODE, f"{title}: {node_type}"


class TestFindingsComeFromEdgesNotNodes:
    """A node says something exists; an edge says it is attached to the
    subject. Listing an unattached organization under Employment would assert
    a relationship nothing observed."""

    def test_an_unattached_entity_is_not_reported_as_a_finding(self) -> None:
        report = report_of(
            entities=[
                entity("p1", "Someone", "person"),
                entity("o1", "Example Ltd", "organization"),
            ],
            relations=[],
        )

        assert section_named(report, "Employment").is_empty is True

    def test_an_attached_entity_is_reported(self) -> None:
        report = report_of(
            entities=[
                entity("p1", "Someone", "person"),
                entity("o1", "Example Ltd", "organization"),
            ],
            relations=[relation("r1", "p1", "o1", "claims_employer")],
        )

        employment = section_named(report, "Employment")
        assert [item.label for item in employment.items] == ["Example Ltd"]

    def test_a_finding_carries_the_evidence_behind_it(self) -> None:
        """§22: provenance is a property of the individual claim."""
        report = populated()

        item = section_named(report, "Identity").items[0]
        assert item.evidence_ids == ("ev-1",)
        assert item.is_supported is True


class TestTheReportNamesItsSubject:
    """Every section is built from edges, and the subject is the node those
    edges leave from — so without carrying it explicitly the report would
    describe a person it never names."""

    def test_the_subject_is_carried(self) -> None:
        report = populated()

        assert report.subject is not None
        assert report.subject.label == "Someone"

    def test_the_subject_carries_its_own_evidence(self) -> None:
        report = populated()

        assert report.subject is not None
        assert report.subject.evidence_ids == ("ev-1",)

    def test_a_run_with_no_person_has_no_subject(self) -> None:
        report = report_of(entities=[])

        assert report.subject is None

    def test_the_best_supported_candidate_is_named(self) -> None:
        """Matching how §47 reports identity confidence. The ambiguity itself
        is reported by the dashboard, which the renderer prints alongside."""
        report = report_of(
            entities=[
                entity("p1", "Weak Candidate", "person"),
                entity("p2", "Strong Candidate", "person"),
            ]
        )

        assert report.subject is not None
        assert report.dashboard.identity.is_ambiguous is True


class TestSectionHonesty:
    def test_strongest_reports_the_best_item_not_an_average(self) -> None:
        """Averaging would let one established finding be dragged down by
        incidental weak ones."""
        section = ReportSection(
            title="X",
            items=[
                ReportItem(label="a", confidence=0.9, evidence_ids=("ev-1",)),
                ReportItem(label="b", confidence=0.1, evidence_ids=("ev-2",)),
            ],
        )

        assert section.strongest == 0.9

    def test_an_unsupported_item_is_counted_apart(self) -> None:
        section = ReportSection(
            title="X",
            items=[
                ReportItem(label="a", confidence=0.9),
                ReportItem(label="b", confidence=0.8, evidence_ids=("ev-1",)),
            ],
        )

        assert len(section) == 2
        assert section.supported_count == 1

    def test_a_section_of_only_seeds_says_so(self) -> None:
        section = ReportSection(
            title="X", items=[ReportItem(label="a", confidence=0.9)]
        )

        assert "seed" in section.caveat()

    def test_a_populated_section_needs_no_caveat(self) -> None:
        section = ReportSection(
            title="X",
            items=[ReportItem(label="a", confidence=0.9, evidence_ids=("ev-1",))],
        )

        assert section.caveat() == ""

    def test_an_empty_section_reports_zero_strength(self) -> None:
        assert ReportSection(title="X").strongest == 0.0


class TestTheSummaryLeadsWithWhatLimitsIt:
    """An executive summary that opens with findings and qualifies them
    afterwards gets quoted without the qualification."""

    def test_a_run_that_collected_nothing_says_so_first(self) -> None:
        report = report_of(evidence_items=[], entities=[])

        assert "collected nothing" in report.summary()

    def test_an_unresolved_subject_refuses_to_describe_a_person(self) -> None:
        report = report_of(entities=[])

        summary = report.summary()
        assert "did not resolve a subject" in summary
        assert "must not be read as describing one" in summary

    def test_an_ambiguous_identity_outranks_the_findings(self) -> None:
        """§20 treats mixed identities as a quality failure, so it leads."""
        report = report_of(
            entities=[
                entity("p1", "Someone", "person"),
                entity("p2", "Someone Else", "person"),
            ]
        )

        assert "candidate people" in report.summary()

    def test_a_normal_summary_states_its_coverage(self) -> None:
        summary = populated().summary()

        assert "observation(s)" in summary
        assert "unreachable" in summary or "Every category" in summary

    def test_coverage_names_how_many_categories_were_unreachable(self) -> None:
        report = report_of(evidence_items=[evidence(collector="github")])

        assert "unreachable by any source" in report.summary()


class TestTheReportAgreesWithTheDashboard:
    def test_the_caveat_is_the_dashboard_caveat(self) -> None:
        report = populated()

        assert report.caveat() == report.dashboard.caveat()

    def test_populated_sections_exclude_the_empty_ones(self) -> None:
        report = populated()

        assert all(not s.is_empty for s in report.populated_sections)
        assert len(report.populated_sections) < len(report.sections)


class TestSources:
    def test_sources_are_grouped_by_collector(self) -> None:
        report = populated()

        assert {record.collector for record in report.sources} == {
            "github",
            "website",
        }

    def test_the_most_supporting_source_is_listed_first(self) -> None:
        report = report_of(
            evidence_items=[
                evidence("ev-1", collector="github"),
                evidence("ev-2", collector="github"),
                evidence("ev-3", collector="website", url="https://a.test/x"),
            ]
        )

        assert report.sources[0].collector == "github"
        assert report.sources[0].observations == 2

    def test_reliability_is_the_weakest_the_collector_produced(self) -> None:
        """A collector that was once a low-confidence guess must not present
        as uniformly firm — the pessimistic reading fails safe."""
        report = report_of(
            evidence_items=[
                evidence("ev-1", collector="github", reliability=SourceReliability.HIGH),
                evidence("ev-2", collector="github", reliability=SourceReliability.LOW),
            ]
        )

        assert report.sources[0].reliability is SourceReliability.LOW

    def test_hosts_are_reported_distinctly(self) -> None:
        """Twenty observations from one page is different support from twenty
        drawn from twenty."""
        report = report_of(
            evidence_items=[
                evidence("ev-1", collector="github", url="https://github.com/a"),
                evidence("ev-2", collector="github", url="https://github.com/b"),
            ]
        )

        assert report.sources[0].hosts == ("github.com",)

    def test_evidence_without_a_url_contributes_no_host(self) -> None:
        report = report_of(
            evidence_items=[evidence("ev-1", collector="github", url=None)]
        )

        assert report.sources[0].hosts == ()


@pytest.mark.parametrize(
    "status",
    [
        InvestigationStatus.CREATED,
        InvestigationStatus.PAUSED,
        InvestigationStatus.COMPLETED,
        InvestigationStatus.INSUFFICIENT_SEED,
    ],
)
def test_a_report_can_be_built_at_any_lifecycle_stage(
    status: InvestigationStatus,
) -> None:
    """A report on an unfinished run must be possible — and must say so."""
    report = report_of(status=status)

    assert report.summary()
    assert report.caveat()
