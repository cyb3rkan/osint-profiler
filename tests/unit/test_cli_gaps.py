"""What the gaps command must not let an operator misread.

The output's central risk is that "nothing found" reads as "there is none".
These tests hold the framing that prevents it, and hold the four kinds apart
so a weak claim and an unverified one never collapse into one instruction.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
from rich.console import Console
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.gaps.model import GapPriority, IntelligenceArea
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import (
    Confidence,
    Entity,
    Evidence,
    EvidenceType,
    Relation,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match content, not width."""
    return " ".join(output.split())


@contextmanager
def _captured(module: ModuleType) -> Iterator[Callable[[], str]]:
    """Swap a CLI module's console for one that records what it printed."""
    original = module.console
    recording = Console(record=True, width=100)
    module.console = recording
    try:
        yield lambda: recording.export_text()
    finally:
        module.console = original


def _rebuild(
    investigation_id: str, database: Path
) -> tuple[KnowledgeGraph, list[Evidence]]:
    """Rebuild the stored graph and evidence, as the command itself does."""
    store = SQLiteStore(database)
    investigation = store.investigations.get(investigation_id)
    assert investigation is not None

    evidence = store.evidence.list(investigation_id)
    graph = build_graph(
        investigation,
        evidence=evidence,
        entities=store.entities.list(investigation_id),
        relations=store.relations.list(investigation_id),
    )
    return graph, evidence


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Gap host"])
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", match.group(1), "--title", "Case"],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


def _seed_employment(
    investigation_id: str,
    database: Path,
    *,
    reliability: SourceReliability,
    confidence: float,
    evidence_count: int,
    verification: VerificationState = VerificationState.UNVERIFIED,
) -> None:
    """Store one employment claim with the support the test needs."""
    store = SQLiteStore(database)
    evidence_ids = [f"ev-{index}" for index in range(1, evidence_count + 1)]

    for identifier in evidence_ids:
        store.evidence.save(
            investigation_id,
            Evidence(
                id=identifier,
                source_type="web",
                source_url=f"https://{identifier}.example",
                collector="web",
                data_type=EvidenceType.OBSERVATION,
                raw_value=identifier,
                normalized_value=identifier,
                confidence=Confidence(score=0.8),
                source_reliability=reliability,
            ),
        )

    for entity_id, name, kind in [
        ("e1", "Erkan Şahin", "person"),
        ("e2", "Example Corp", "organization"),
    ]:
        store.entities.save(
            investigation_id,
            Entity(
                id=entity_id,
                entity_type=kind,
                name=name,
                confidence=Confidence(score=0.8),
                evidence_ids=evidence_ids,
            ),
        )

    store.relations.save(
        investigation_id,
        Relation(
            id="r1",
            source="e1",
            target="e2",
            relation_type="claims_employer",
            confidence=Confidence(score=confidence),
            evidence_ids=evidence_ids,
            verification_state=verification,
        ),
    )


class TestFraming:
    """An unknown is about our collection, never about the subject."""

    def test_the_absence_disclaimer_is_always_shown(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        assert "Absence of evidence is not evidence of absence" in flat(result.output)

    def test_an_unknown_says_nothing_found_rather_than_naming_an_absence(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        assert "nothing found" in flat(result.output)

    def test_filtering_the_table_does_not_remove_the_disclaimer(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The guard belongs to the report, not to whichever rows are shown."""
        _seed_employment(
            investigation_id,
            isolated_database,
            reliability=SourceReliability.HIGH,
            confidence=0.85,
            evidence_count=2,
        )

        result = runner.invoke(
            app, ["gaps", "-i", investigation_id, "--kind", "weak"]
        )

        assert "Absence of evidence" in flat(result.output)

    def test_the_disclaimer_is_dropped_when_nothing_is_unknown(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """It would be noise on a report that has no blind spots in it."""
        from osint_profiler.cli import gaps as gaps_cli

        # A catalogue of one area, fully covered: the only shape in which no
        # unknown exists at all.
        _seed_employment(
            investigation_id,
            isolated_database,
            reliability=SourceReliability.HIGH,
            confidence=0.85,
            evidence_count=2,
            verification=VerificationState.VERIFIED,
        )
        only_employment = (
            IntelligenceArea(
                name="employment",
                relations=frozenset({"claims_employer"}),
                priority=GapPriority.MEDIUM,
            ),
        )
        graph, evidence = _rebuild(investigation_id, isolated_database)
        report = GapEngine(areas=only_employment).analyse(graph, evidence=evidence)
        assert report.unknown == []

        with _captured(gaps_cli) as output:
            gaps_cli._print_summary(report, shown=0)

        assert "Absence of evidence" not in flat(output())


class TestKinds:
    def test_an_empty_investigation_reports_unknowns(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        assert "unknown" in flat(result.output)

    def test_a_low_reliability_claim_reads_as_weak(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _seed_employment(
            investigation_id,
            isolated_database,
            reliability=SourceReliability.LOW,
            confidence=0.8,
            evidence_count=1,
        )

        result = runner.invoke(
            app, ["gaps", "-i", investigation_id, "--kind", "weak"]
        )

        output = flat(result.output)
        assert "Example Corp" in output
        assert "low-reliability" in output

    def test_a_single_good_source_reads_as_unverified(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """Not weak: the support is real, it simply stands alone."""
        _seed_employment(
            investigation_id,
            isolated_database,
            reliability=SourceReliability.HIGH,
            confidence=0.65,
            evidence_count=1,
        )

        result = runner.invoke(
            app, ["gaps", "-i", investigation_id, "--kind", "unverified"]
        )

        output = flat(result.output)
        assert "Example Corp" in output
        assert "nothing independent confirms it" in output

    def test_a_corroborated_claim_produces_no_gap_for_its_area(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _seed_employment(
            investigation_id,
            isolated_database,
            reliability=SourceReliability.HIGH,
            confidence=0.85,
            evidence_count=2,
            verification=VerificationState.VERIFIED,
        )

        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        assert "Example Corp" not in flat(result.output)


class TestFilters:
    def test_kind_narrows_the_table(self, investigation_id: str) -> None:
        result = runner.invoke(
            app, ["gaps", "-i", investigation_id, "--kind", "unknown"]
        )

        assert "unknown" in flat(result.output)

    def test_an_unrecognized_kind_fails_with_the_valid_names(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(
            app, ["gaps", "-i", investigation_id, "--kind", "nonsense"]
        )

        output = flat(result.output)
        assert result.exit_code == 1
        assert "Unknown kind" in output
        assert "unverified" in output

    def test_high_only_keeps_what_most_affects_the_picture(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id, "--high-only"])

        output = flat(result.output)
        assert "identity" in output
        assert "publications" not in output

    def test_a_filter_matching_nothing_says_so(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(
            app, ["gaps", "-i", investigation_id, "--kind", "conflicting"]
        )

        assert "No gaps match that filter" in flat(result.output)


class TestSummary:
    def test_each_kind_is_counted(self, investigation_id: str) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        output = flat(result.output)
        for label in ("unknown", "weak", "conflicting", "unverified"):
            assert label in output

    def test_coverage_is_reported_as_a_fraction_of_areas(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        assert "Area coverage" in flat(result.output)

    def test_every_gap_offers_a_next_step(self, investigation_id: str) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        assert "Next step" in flat(result.output)


class TestExitCodes:
    def test_consequential_gaps_exit_non_zero(
        self, investigation_id: str
    ) -> None:
        """So a pipeline can hold a report with holes in its picture."""
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        assert result.exit_code == 2

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["gaps", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)


class TestEngineWiring:
    def test_conflicts_come_from_the_contradiction_engine(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The two commands must never disagree about what conflicts."""
        from osint_profiler.cli.gaps import _analyse

        store = SQLiteStore(isolated_database)
        for index in (1, 2):
            store.evidence.save(
                investigation_id,
                Evidence(
                    id=f"ev-{index}",
                    source_type="web",
                    source_url=f"https://s{index}.example",
                    collector="web",
                    data_type=EvidenceType.OBSERVATION,
                    raw_value=f"o{index}",
                    normalized_value=f"o{index}",
                    confidence=Confidence(score=0.8),
                    source_reliability=SourceReliability.HIGH,
                ),
            )

        for entity_id, name, kind in [
            ("e1", "Erkan Şahin", "person"),
            ("e2", "Elazığ", "location"),
            ("e3", "İstanbul", "location"),
        ]:
            store.entities.save(
                investigation_id,
                Entity(
                    id=entity_id,
                    entity_type=kind,
                    name=name,
                    confidence=Confidence(score=0.8),
                    evidence_ids=["ev-1"],
                ),
            )

        for index, target in enumerate(["e2", "e3"], start=1):
            store.relations.save(
                investigation_id,
                Relation(
                    id=f"r{index}",
                    source="e1",
                    target=target,
                    relation_type="claims_location",
                    confidence=Confidence(score=0.8),
                    evidence_ids=[f"ev-{index}"],
                ),
            )

        report = _analyse(investigation_id)

        assert len(report.conflicting) == 1
        assert report.conflicting[0].area == "location"

    def test_internal_node_ids_never_reach_the_operator(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["gaps", "-i", investigation_id])

        output = flat(result.output)
        assert "::" not in output
        # Node ids are "n-" plus a hex digest. Matched by shape rather than by
        # the prefix alone, which appears in ordinary prose like "known-alias".
        assert not re.search(r"\bn-[0-9a-f]{8,}", output)
