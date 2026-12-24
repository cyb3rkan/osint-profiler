"""CLI tests for the full intelligence report (§50).

The report is read by someone who was not in the room, so what these check is
that the document never lets a reassuring reading stand on its own: the caveat
prints, empty sections print rather than being tidied away, inference is
labelled, and an unresolved identity refuses to let the sections below it be
read as a profile of anyone.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.models import (
    Confidence,
    CritiqueRecord,
    Entity,
    Evidence,
    EvidenceType,
    Relation,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()

#: The caveat's wording tracks the run's state — a finished investigation says
#: confidence is corroboration, an empty one says nothing ran. `_add_findings`
#: stores evidence but leaves the lifecycle at CREATED, so this is the variant
#: that applies. Naming the expected sentence rather than accepting any of the
#: four keeps the test from passing on the wrong caveat.
_CAVEAT_FRAGMENT = "has not finished"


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
        app, ["engagement", "create", "--name", "Report host"]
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


def _add_findings(
    investigation_id: str,
    database: Path,
    *,
    people: list[tuple[str, str]] | None = None,
) -> None:
    """Store a handle, a technology and a school, from two collectors."""
    store = SQLiteStore(database)

    for identifier, collector, url, value, reliability in (
        (
            "ev-1",
            "github",
            "https://github.com/erkansahin",
            "erkansahin",
            SourceReliability.HIGH,
        ),
        (
            "ev-2",
            "website",
            "https://erkan.dev/about",
            "Example University",
            SourceReliability.MEDIUM,
        ),
    ):
        store.evidence.save(
            investigation_id,
            Evidence(
                id=identifier,
                source_type=collector,
                source_url=url,
                collector=collector,
                data_type=EvidenceType.PROFILE,
                raw_value=value,
                normalized_value=value,
                confidence=Confidence(score=0.8),
                source_reliability=reliability,
                verification_state=VerificationState.VERIFIED,
            ),
        )

    subjects = people or [("p1", "Erkan Şahin")]
    for entity_id, name in subjects:
        store.entities.save(
            investigation_id,
            Entity(
                id=entity_id,
                entity_type="person",
                name=name,
                confidence=Confidence(score=0.8),
                evidence_ids=["ev-1"],
            ),
        )

    for entity_id, kind, name, evidence_id in (
        ("u1", "username", "erkansahin", "ev-1"),
        ("t1", "technology", "Python", "ev-1"),
        ("o1", "organization", "Example University", "ev-2"),
    ):
        store.entities.save(
            investigation_id,
            Entity(
                id=entity_id,
                entity_type=kind,
                name=name,
                confidence=Confidence(score=0.8),
                evidence_ids=[evidence_id],
            ),
        )

    for rel_id, target, kind, evidence_id in (
        ("r1", "u1", "uses_alias", "ev-1"),
        ("r2", "t1", "uses_technology", "ev-1"),
        ("r3", "o1", "claims_education", "ev-2"),
    ):
        store.relations.save(
            investigation_id,
            Relation(
                id=rel_id,
                source=subjects[0][0],
                target=target,
                relation_type=kind,
                confidence=Confidence(score=0.75),
                evidence_ids=[evidence_id],
            ),
        )


class TestTheReportPrints:
    def test_an_unknown_investigation_is_refused(self) -> None:
        result = runner.invoke(app, ["report", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_every_section_is_present(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["report", "-i", investigation_id])

        output = flat(result.output)
        for heading in (
            "Executive summary",
            "Identity resolution",
            "Digital presence",
            "Education",
            "Employment",
            "Technical footprint",
            "Domains",
            "Public documents",
            "Visual intelligence",
            "Timeline",
            "Contradictions",
            "Intelligence gaps",
            "Exposure",
            "Recommendations",
            "Source provenance",
        ):
            assert heading in output, heading

    def test_findings_are_named(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["report", "-i", investigation_id])

        output = flat(result.output)
        assert "erkansahin" in output
        assert "Example University" in output

    def test_the_subject_is_named(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """A report that quantifies its certainty without saying who it is
        certain about invites the reader to supply their own answer."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["report", "-i", investigation_id])

        assert "Erkan Şahin" in flat(result.output)


class TestEmptySectionsAreNotTidiedAway:
    """An omitted heading reads as a category that was checked and found bare."""

    def test_an_empty_section_still_prints(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["report", "-i", investigation_id])

        # Nothing establishes an employer, but the heading is there.
        assert "Employment" in flat(result.output)

    def test_the_two_kinds_of_empty_read_differently(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        output = flat(runner.invoke(app, ["report", "-i", investigation_id]).output)

        assert "nothing was found" in output
        assert "could speak to this" in output

    def test_a_run_with_nothing_stored_still_produces_a_report(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["report", "-i", investigation_id])

        assert result.exit_code == 0
        assert "collected nothing" in flat(result.output)


class TestTheReaderIsNeverLeftWithAVerdict:
    def test_the_caveat_prints(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The document never ends without the sentence that governs it."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["report", "-i", investigation_id])

        assert _CAVEAT_FRAGMENT in flat(result.output)

    def test_recommendations_are_labelled_as_inference(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The section a reader acts on is the one that is pure reasoning."""
        _add_findings(investigation_id, isolated_database)

        result = runner.invoke(app, ["report", "-i", investigation_id])

        assert "inferences, not observations" in flat(result.output)

    def test_an_unresolved_subject_refuses_to_be_read_as_a_profile(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        store = SQLiteStore(isolated_database)
        store.evidence.save(
            investigation_id,
            Evidence(
                id="ev-1",
                source_type="github",
                source_url="https://github.com/x",
                collector="github",
                data_type=EvidenceType.OBSERVATION,
                raw_value="x",
                normalized_value="x",
                confidence=Confidence(score=0.5),
                source_reliability=SourceReliability.MEDIUM,
                verification_state=VerificationState.UNVERIFIED,
            ),
        )

        output = flat(runner.invoke(app, ["report", "-i", investigation_id]).output)

        assert "No subject was resolved" in output

    def test_an_ambiguous_identity_is_stated_loudly(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(
            investigation_id,
            isolated_database,
            people=[("p1", "Erkan Şahin"), ("p2", "Someone Else")],
        )

        output = flat(runner.invoke(app, ["report", "-i", investigation_id]).output)

        assert "candidate people" in output

    def test_unexamined_exposure_dimensions_are_named(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        output = flat(runner.invoke(app, ["report", "-i", investigation_id]).output)

        assert "unknown, not zero" in output


class TestSourceProvenance:
    def test_sources_are_listed_with_their_reliability(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        output = flat(runner.invoke(app, ["report", "-i", investigation_id]).output)

        assert "github" in output
        assert "high" in output

    def test_the_source_list_can_be_suppressed(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_findings(investigation_id, isolated_database)

        output = flat(
            runner.invoke(
                app, ["report", "-i", investigation_id, "--no-sources"]
            ).output
        )

        assert "Source provenance" not in output
        # The caveat is not part of the source list and must survive it.
        assert _CAVEAT_FRAGMENT in output


class TestTheCriticsReview:
    """What a model concluded is not in the report, but what was wrong with it
    is, with the reason."""

    @staticmethod
    def _review(investigation_id: str, database: Path, *critiques: CritiqueRecord) -> str:
        store = SQLiteStore(database)
        found = store.get_investigation(investigation_id)
        assert found is not None
        found.critiques = list(critiques)
        found.critic = "1 defect(s) in 2 claim(s)"
        store.save_investigation(found)
        return flat(runner.invoke(app, ["report", "-i", investigation_id]).output)

    def test_a_faulted_claim_is_printed_with_the_reason(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        output = self._review(
            investigation_id,
            isolated_database,
            CritiqueRecord(
                inference_id="i1",
                claim="An engineer [red]with\x1b projects",
                defect="unsupported",
                reason="no cited evidence for: projects",
            ),
        )

        assert "Critic review" in output
        assert "An engineer [red]with projects" in output
        assert "[unsupported] no cited evidence for: projects" in output
        assert "1 defect(s) in 2 claim(s)" in output

    def test_a_clean_review_and_no_review_read_differently(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        before = flat(runner.invoke(app, ["report", "-i", investigation_id]).output)
        after = self._review(investigation_id, isolated_database)

        assert "No critic review is stored" in before
        assert "No critic review is stored" not in after
        assert "No claim was faulted" in after
