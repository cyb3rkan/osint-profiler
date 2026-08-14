"""CLI tests for the exposure command (§45).

These are mostly about the framing rather than the numbers. A score printed
without its coverage, or without the sentence saying what it is not, is the
one output in this platform that could be mistaken for a target assessment.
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
        app, ["engagement", "create", "--name", "Exposure host"]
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


def _add_findings(investigation_id: str, database: Path) -> None:
    """Store a person and some work, so there is something to score."""
    store = SQLiteStore(database)
    store.evidence.save(
        investigation_id,
        Evidence(
            id="ev-1",
            source_type="github",
            source_url="https://github.test/someone",
            collector="github",
            data_type=EvidenceType.OBSERVATION,
            raw_value="display_name: Erkan Şahin",
            normalized_value="display_name: Erkan Şahin",
            confidence=Confidence(score=0.3),
            source_reliability=SourceReliability.LOW,
        ),
    )
    for entity_id, name, kind in [
        ("e1", "Erkan Şahin", "person"),
        ("e2", "github.test/someone/a-project", "project"),
    ]:
        store.entities.save(
            investigation_id,
            Entity(
                id=entity_id,
                entity_type=kind,
                name=name,
                confidence=Confidence(score=0.3),
                evidence_ids=["ev-1"],
            ),
        )


class TestExposure:
    def test_an_unknown_investigation_is_refused(self) -> None:
        result = runner.invoke(app, ["exposure", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_an_empty_investigation_says_it_collected_too_little(
        self, investigation_id: str
    ) -> None:
        """Not a zero score — a zero would read as "nothing is public"."""
        result = runner.invoke(app, ["exposure", "-i", investigation_id])

        assert "collected too little" in flat(result.output)

    def test_findings_are_reported_with_what_backs_them(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["exposure", "-i", investigation_id, "--evidence"]
        )

        output = flat(result.output)
        assert "identity" in output
        assert "record(s)" in output

    def test_the_caveat_is_always_printed(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The sentence separating self-assessment from target assessment."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["exposure", "-i", investigation_id])

        assert "not how vulnerable anyone is" in flat(result.output)

    def test_the_caveat_is_printed_even_when_nothing_scored(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["exposure", "-i", investigation_id])

        assert "not how vulnerable anyone is" in flat(result.output)

    def test_unexamined_dimensions_are_named_as_a_fact_about_the_run(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["exposure", "-i", investigation_id])

        output = flat(result.output)
        assert "Not examined" in output
        assert "a fact about the run, not about what is public" in output

    def test_a_thin_score_is_marked_as_incomplete(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["exposure", "-i", investigation_id])

        assert "Too little was examined" in flat(result.output)

    def test_the_score_is_shown_with_how_many_dimensions_it_rests_on(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """A bare number invites being read as a verdict."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["exposure", "-i", investigation_id])

        assert "dimension(s)" in flat(result.output)


class TestImplications:
    """§46 — what the findings mean for the subject."""

    def test_implications_are_not_shown_unless_asked_for(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """An operator checking a score does not want a page of advice."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["exposure", "-i", investigation_id])

        assert "What this means" not in flat(result.output)

    def test_the_flag_explains_what_was_found(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["exposure", "-i", investigation_id, "--implications"]
        )

        output = flat(result.output)
        assert "What this means" in output
        assert "attribution" in output

    def test_guidance_is_printed_beside_every_consequence(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """A consequence with no remedy is a warning, not an assessment."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["exposure", "-i", investigation_id, "--implications"]
        )

        output = flat(result.output)
        assert "your real name is readable" in output
        assert "Decide deliberately" in output

    def test_implications_cite_what_they_came_from(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["exposure", "-i", investigation_id, "--implications"]
        )

        output = flat(result.output)
        assert "from identity" in output
        assert "record(s)" in output

    def test_the_implication_caveat_is_printed(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The sentence separating consequences from threats."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["exposure", "-i", investigation_id, "--implications"]
        )

        assert "not predictions about what will happen" in flat(result.output)

    def test_an_empty_investigation_states_nothing_rather_than_guessing(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(
            app, ["exposure", "-i", investigation_id, "--implications"]
        )

        assert "carries an implication worth stating" in flat(result.output)

    def test_the_output_names_no_technique(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The guard that matters most, checked on real rendered output."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["exposure", "-i", investigation_id, "--implications"]
        )

        lowered = flat(result.output).lower()
        for word in ("phish", "brute", "exploit", "credential", "bypass"):
            assert word not in lowered
