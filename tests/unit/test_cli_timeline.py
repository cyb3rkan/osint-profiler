"""CLI tests for the timeline view.

The output's job beyond listing dates is making clear which of them mean
anything. These tests hold that: a date from a source and a date from when we
looked must not be presented as the same kind of thing.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.models import (
    Confidence,
    Entity,
    Evidence,
    EvidenceType,
    Relation,
    SourceReliability,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match on content, not width."""
    return " ".join(output.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Timeline host"])
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        ["investigation", "create", "--engagement", match.group(1), "--title", "Case"],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


@pytest.fixture
def populated(investigation_id: str, isolated_database: Path) -> str:
    """One observed finding, one collection-only finding, one employment span."""
    store = SQLiteStore(isolated_database)

    store.evidence.save(
        investigation_id,
        Evidence(
            id="ev-1",
            source_type="document",
            source_url="https://uni.example/thesis.pdf",
            collector="document",
            data_type=EvidenceType.DOCUMENT,
            raw_value="thesis.pdf",
            normalized_value="thesis.pdf",
            confidence=Confidence(score=0.8),
            source_reliability=SourceReliability.HIGH,
            observed_at=datetime(2024, 6, 1, tzinfo=UTC),
        ),
    )
    store.evidence.save(
        investigation_id,
        Evidence(
            id="ev-2",
            source_type="github",
            source_url="https://github.com/erkan",
            collector="github",
            data_type=EvidenceType.PROFILE,
            raw_value="github profile",
            normalized_value="github profile",
            confidence=Confidence(score=0.7),
            source_reliability=SourceReliability.MEDIUM,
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
                evidence_ids=["ev-1"],
            ),
        )

    store.relations.save(
        investigation_id,
        Relation(
            id="r1",
            source="e1",
            target="e2",
            relation_type="claims_employer",
            confidence=Confidence(score=0.7),
            evidence_ids=["ev-1"],
            valid_from=datetime(2019, 1, 1, tzinfo=UTC),
            valid_to=datetime(2022, 6, 1, tzinfo=UTC),
        ),
    )

    return investigation_id


class TestTimelineOutput:
    def test_shows_entries_in_order(self, populated: str) -> None:
        result = runner.invoke(app, ["timeline", "-i", populated])

        assert result.exit_code == 0
        output = flat(result.output)
        assert output.index("2019") < output.index("2024")

    def test_shows_an_employment_span(self, populated: str) -> None:
        result = runner.invoke(app, ["timeline", "-i", populated])

        assert "Example Corp" in flat(result.output)
        assert "2022-06" in flat(result.output)

    def test_distinguishes_observed_dates_from_collection_dates(
        self, populated: str
    ) -> None:
        """The distinction the whole module exists to preserve."""
        result = runner.invoke(app, ["timeline", "-i", populated])

        output = flat(result.output)
        assert "observed" in output
        assert "collected" in output

    def test_warns_that_collection_dates_are_not_history(
        self, populated: str
    ) -> None:
        result = runner.invoke(app, ["timeline", "-i", populated])

        assert "not when anything was true" in flat(result.output)

    def test_reliable_only_hides_collection_dated_entries(
        self, populated: str
    ) -> None:
        full = runner.invoke(app, ["timeline", "-i", populated])
        filtered = runner.invoke(app, ["timeline", "-i", populated, "--reliable-only"])

        assert "github profile" in flat(full.output)
        assert "github profile" not in flat(filtered.output)

    def test_a_year_filter_narrows_the_view(self, populated: str) -> None:
        result = runner.invoke(app, ["timeline", "-i", populated, "--year", "2024"])

        output = flat(result.output)
        assert "thesis.pdf" in output
        assert "Example Corp" not in output

    def test_reports_how_many_entries_are_reliable(self, populated: str) -> None:
        result = runner.invoke(app, ["timeline", "-i", populated])

        assert "dated from a source rather than from collection" in flat(result.output)

    def test_an_empty_investigation_says_so(self, investigation_id: str) -> None:
        result = runner.invoke(app, ["timeline", "-i", investigation_id])

        assert result.exit_code == 0
        assert "Nothing dated to show" in flat(result.output)

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["timeline", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_a_year_with_nothing_in_it_says_so(self, populated: str) -> None:
        result = runner.invoke(app, ["timeline", "-i", populated, "--year", "1999"])

        assert result.exit_code == 0
        assert "Nothing dated to show" in flat(result.output)
