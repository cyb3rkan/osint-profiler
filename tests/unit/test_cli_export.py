"""CLI tests for the JSON export (§49).

This is the command where §6's local-first guarantee ends: everything before it
renders to a terminal, this writes a file that travels. So these tests care
less about formatting than about the two ways an export can mislead — producing
something a consumer cannot parse, and letting data leave more quietly than the
operator realised.

The stdout/stderr split is load-bearing rather than cosmetic. `export -i INV >
file.json` must yield a file `jq` accepts, which means every notice belongs on
stderr; and the notices must still print, because an operator who sees nothing
concludes nothing left the machine.
"""

from __future__ import annotations

import json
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
    Relation,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.reporting.export import DOCUMENT_KIND, SCHEMA_VERSION
from osint_profiler.core.storage.sqlite import SQLiteStore

# stdout and stderr are kept apart: the whole point of the default invocation
# is that the JSON on stdout is clean enough to redirect.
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
        app, ["engagement", "create", "--name", "Export host"]
    )
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        [
            "investigation",
            "create",
            "--engagement",
            match.group(1),
            "--title",
            "Case",
        ],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


def _add_findings(investigation_id: str, database: Path) -> None:
    """Store enough that every section of the document has something in it."""
    store = SQLiteStore(database)

    store.evidence.save(
        investigation_id,
        Evidence(
            id="ev-0",
            source_type="github",
            source_url="https://github.test/someone/profile",
            collector="github",
            data_type=EvidenceType.PROFILE,
            raw_value="raw page text",
            normalized_value="someone",
            confidence=Confidence(score=0.7),
            source_reliability=SourceReliability.HIGH,
            verification_state=VerificationState.VERIFIED,
        ),
    )
    store.evidence.save(
        investigation_id,
        Evidence(
            id="ev-1",
            source_type="website",
            source_url="https://example.test/contact",
            collector="website",
            data_type=EvidenceType.OBSERVATION,
            raw_value="contact page",
            normalized_value="Example Ltd",
            confidence=Confidence(score=0.6),
            source_reliability=SourceReliability.MEDIUM,
            verification_state=VerificationState.UNVERIFIED,
        ),
    )

    store.entities.save(
        investigation_id,
        Entity(
            id="e1",
            entity_type="person",
            name="Erkan Şahin",
            confidence=Confidence(score=0.8),
            evidence_ids=["ev-0"],
        ),
    )
    store.entities.save(
        investigation_id,
        Entity(
            id="e2",
            entity_type="organization",
            name="Example Ltd",
            confidence=Confidence(score=0.6),
            evidence_ids=["ev-1"],
        ),
    )
    store.relations.save(
        investigation_id,
        Relation(
            id="r1",
            source="e1",
            target="e2",
            relation_type="worked_at",
            confidence=Confidence(score=0.7),
            evidence_ids=["ev-1"],
        ),
    )


def _export(*args: str) -> tuple[int, dict, str]:
    """Run the command and parse stdout as the document it claims to be."""
    result = runner.invoke(app, ["export", *args])
    payload = json.loads(result.stdout) if result.stdout.strip() else {}
    return result.exit_code, payload, result.output


class TestTheDefaultInvocation:
    """`export -i INV > file.json` must produce a file `jq` accepts."""

    def test_stdout_is_parseable_json(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        code, payload, _ = _export("-i", investigation_id)

        assert code == 0
        assert payload["schema_version"] == SCHEMA_VERSION
        assert payload["kind"] == DOCUMENT_KIND

    def test_nothing_is_written_to_disk_by_default(
        self, investigation_id: str, isolated_database: Path, tmp_path: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)
        before = set(tmp_path.iterdir())

        _export("-i", investigation_id)

        assert set(tmp_path.iterdir()) == before

    def test_the_document_carries_the_stored_findings(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        _, payload, _ = _export("-i", investigation_id)

        assert payload["coverage"]["evidence_total"] == 2
        assert {item["id"] for item in payload["evidence"]} == {"ev-0", "ev-1"}
        assert payload["graph"]["relations"][0]["relation_type"] == "worked_at"

    def test_an_unknown_investigation_is_refused(self) -> None:
        result = runner.invoke(app, ["export", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_compact_output_is_still_valid_json(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        code, payload, _ = _export("-i", investigation_id, "--compact")

        assert code == 0
        assert payload["schema_version"] == SCHEMA_VERSION


class TestWritingToAFile:
    def test_the_document_is_written(
        self, investigation_id: str, isolated_database: Path, tmp_path: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)
        target = tmp_path / "out.json"

        result = runner.invoke(
            app, ["export", "-i", investigation_id, "-o", str(target)]
        )

        assert result.exit_code == 0
        assert json.loads(target.read_text(encoding="utf-8"))["kind"] == (
            DOCUMENT_KIND
        )

    def test_an_existing_file_is_not_replaced(
        self, investigation_id: str, isolated_database: Path, tmp_path: Path
    ) -> None:
        """An export is often the artefact of a run that cost real money."""
        _add_findings(investigation_id, isolated_database)
        target = tmp_path / "out.json"
        target.write_text("keep me", encoding="utf-8")

        result = runner.invoke(
            app, ["export", "-i", investigation_id, "-o", str(target)]
        )

        assert result.exit_code == 1
        assert target.read_text(encoding="utf-8") == "keep me"
        assert "already exists" in flat(result.output)

    def test_force_replaces_an_existing_file(
        self, investigation_id: str, isolated_database: Path, tmp_path: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)
        target = tmp_path / "out.json"
        target.write_text("replace me", encoding="utf-8")

        result = runner.invoke(
            app,
            ["export", "-i", investigation_id, "-o", str(target), "--force"],
        )

        assert result.exit_code == 0
        assert json.loads(target.read_text(encoding="utf-8"))["kind"] == (
            DOCUMENT_KIND
        )

    def test_non_ascii_names_survive_the_round_trip(
        self, investigation_id: str, isolated_database: Path, tmp_path: Path
    ) -> None:
        """Names are the subject's own; mangling them corrupts the finding."""
        _add_findings(investigation_id, isolated_database)
        target = tmp_path / "out.json"

        runner.invoke(app, ["export", "-i", investigation_id, "-o", str(target)])

        payload = json.loads(target.read_text(encoding="utf-8"))
        names = {item["name"] for item in payload["graph"]["entities"]}
        assert "Erkan Şahin" in names


class TestTheOperatorIsToldWhatLeft:
    """A notice that appears only when something was withheld would make its
    absence read as safety — and the unmasked file is the one that carries
    everything."""

    def test_an_unmasked_export_says_nothing_was_masked(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["export", "-i", investigation_id])

        assert "Nothing was masked" in flat(result.output)

    def test_the_limitation_prints_on_every_export(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["export", "-i", investigation_id, "--mask", "strict"]
        )

        assert "does not anonymise" in flat(result.output)

    def test_a_thin_run_is_flagged(
        self, investigation_id: str
    ) -> None:
        """No findings stored: low counts must not read as a clean result."""
        result = runner.invoke(app, ["export", "-i", investigation_id])

        assert "rests on very little" in flat(result.output)

    def test_writing_a_file_reports_where_it_went(
        self, investigation_id: str, isolated_database: Path, tmp_path: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)
        target = tmp_path / "out.json"

        result = runner.invoke(
            app, ["export", "-i", investigation_id, "-o", str(target)]
        )

        assert "Wrote" in flat(result.output)


class TestMasking:
    def test_strict_masking_reduces_source_urls(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        _, payload, _ = _export("-i", investigation_id, "--mask", "strict")

        for item in payload["evidence"]:
            assert "/profile" not in (item["source_url"] or "")

    def test_masking_drops_raw_source_text(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        _, payload, _ = _export("-i", investigation_id, "--mask", "standard")

        assert all("raw_value" not in item for item in payload["evidence"])

    def test_an_unmasked_export_keeps_raw_source_text(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        _, payload, _ = _export("-i", investigation_id)

        assert any("raw_value" in item for item in payload["evidence"])

    def test_an_unknown_policy_is_refused(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """Better to fail than to fall back to no masking silently."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["export", "-i", investigation_id, "--mask", "everything"]
        )

        assert result.exit_code != 0


class TestOptionalSections:
    def test_evidence_can_be_omitted(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        _, payload, _ = _export("-i", investigation_id, "--no-evidence")

        assert "evidence" not in payload
        # What the run did must survive whatever was dropped.
        assert payload["coverage"]["evidence_total"] == 2

    def test_the_graph_can_be_omitted(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        _, payload, _ = _export("-i", investigation_id, "--no-graph")

        assert "graph" not in payload

    def test_the_timeline_can_be_omitted(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        _, payload, _ = _export("-i", investigation_id, "--no-timeline")

        assert "timeline" not in payload
