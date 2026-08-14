"""CLI tests for the dashboard (§47).

This is the screen an operator forms their whole impression from, so most of
these check that a reassuring reading is never available on its own: the
caveat prints unconditionally, a thin run says so, an unresolved identity
refuses to let the panels below it be attributed to anyone.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.models import (
    Confidence,
    Entity,
    Evidence,
    EvidenceType,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()


def flat(text: str) -> str:
    """Rich wraps at the terminal width; joins make assertions readable."""
    return " ".join(text.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(
        app, ["engagement", "create", "--name", "Dashboard host"]
    )
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", match.group(1), "--title", "Case"],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


def _add_findings(
    investigation_id: str,
    database: Path,
    *,
    people: list[tuple[str, str]] | None = None,
) -> None:
    """Store enough for the panels to have something to show."""
    store = SQLiteStore(database)

    for index, collector in enumerate(["github", "website"]):
        store.evidence.save(
            investigation_id,
            Evidence(
                id=f"ev-{index}",
                source_type=collector,
                source_url=f"https://{collector}.test/someone",
                collector=collector,
                data_type=EvidenceType.OBSERVATION,
                raw_value="value",
                normalized_value="value",
                confidence=Confidence(score=0.6),
                source_reliability=SourceReliability.MEDIUM,
                verification_state=(
                    VerificationState.VERIFIED
                    if index == 0
                    else VerificationState.UNVERIFIED
                ),
            ),
        )

    subjects = people or [("e1", "Erkan Şahin")]
    for entity_id, name in subjects:
        store.entities.save(
            investigation_id,
            Entity(
                id=entity_id,
                entity_type="person",
                name=name,
                confidence=Confidence(score=0.8),
                evidence_ids=["ev-0"],
            ),
        )

    store.entities.save(
        investigation_id,
        Entity(
            id="e-proj",
            entity_type="project",
            name="github.test/someone/proj",
            confidence=Confidence(score=0.6),
            evidence_ids=["ev-1"],
        ),
    )


class TestDashboard:
    def test_an_unknown_investigation_is_refused(self) -> None:
        result = runner.invoke(app, ["dashboard", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_every_section_is_shown(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        for section in (
            "Identity",
            "Evidence",
            "Knowledge graph",
            "Findings",
            "Exposure",
        ):
            assert section in output

    def test_the_header_carries_the_status_and_depth(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """A dashboard full of zeroes is explained by its state, nothing else."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        assert "OSINT PROFILER" in output
        assert "standard" in output
        assert "created" in output

    def test_the_caveat_is_always_printed(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """Shown only on bad runs, it would teach that its absence means safe."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        assert "not finished" in flat(result.output)

    def test_an_empty_investigation_says_nothing_ran(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        assert "collected nothing" in output
        assert "not because nothing is there" in output

    def test_a_thin_run_is_marked_as_such(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        assert "rests on very little" in flat(result.output)

    def test_an_unresolved_identity_refuses_to_attribute_the_panels(
        self, investigation_id: str
    ) -> None:
        """Findings with no subject are observations in search of one."""
        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        assert "No subject resolved" in output
        assert "in search of one" in output

    def test_an_ambiguous_identity_is_louder_than_a_count(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """§20: a dashboard blending two people is worse than none."""
        _add_findings(
            investigation_id,
            isolated_database,
            people=[("e1", "Erkan Şahin"), ("e2", "Erkan Yılmaz")],
        )

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        assert "2 candidate people" in output
        assert "may belong to more than one" in output

    def test_the_identity_number_is_never_shown_alone(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """0.80 without "not confirmed" beside it would read as settled."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        assert "0.80" in output
        assert "not confirmed" in output

    def test_evidence_is_split_rather_than_totalled(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        assert "Verified" in output
        assert "corroborated by something independent" in output

    def test_silent_sources_are_named(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """A source nobody heard from is not a source that found nothing."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        output = flat(result.output)
        assert "Silent sources" in output
        assert "a fact about the run" in output

    def test_the_exposure_panel_points_at_the_detailed_command(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        assert "exposure --implications" in flat(result.output)

    def test_the_dashboard_names_no_technique(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """§9, checked on the screen an operator actually reads."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["dashboard", "-i", investigation_id])

        lowered = flat(result.output).lower()
        for word in ("phish", "brute", "exploit", "credential", "bypass"):
            assert word not in lowered
