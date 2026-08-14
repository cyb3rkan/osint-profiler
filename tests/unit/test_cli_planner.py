"""What the next-actions plan must show an operator.

The blocked half is the part that changes behaviour. A plan listing only what
the investigation can currently do reads as complete, and the operator never
learns that one more seed would open the lines of enquiry that matter most.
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
    Relation,
    SourceReliability,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match content, not width."""
    return " ".join(output.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Planner host"])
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
def seeded(investigation_id: str) -> str:
    """An investigation with a name and a handle to work from."""
    for seed_type, value in [("full_name", "Erkan Şahin"), ("username", "erkanx")]:
        runner.invoke(
            app,
            ["seed", "add", "-i", investigation_id, "-t", seed_type, "-v", value],
        )
    return investigation_id


def _add_conflict(investigation_id: str, database: Path) -> None:
    """Store two undated, competing location claims."""
    store = SQLiteStore(database)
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


class TestNextActions:
    def test_a_seeded_investigation_has_work_to_do(self, seeded: str) -> None:
        result = runner.invoke(app, ["plan", "next", "-i", seeded])

        assert "Do these next" in flat(result.output)

    def test_identity_work_leads_the_plan(self, seeded: str) -> None:
        """Everything else is worthless attached to the wrong person."""
        result = runner.invoke(app, ["plan", "next", "-i", seeded, "-n", "1"])

        output = flat(result.output)
        assert "handle" in output or "identity" in output

    def test_a_conflict_is_surfaced_as_work_to_resolve(
        self, seeded: str, isolated_database: Path
    ) -> None:
        _add_conflict(seeded, isolated_database)

        result = runner.invoke(app, ["plan", "next", "-i", seeded, "--all"])

        assert "resolve" in flat(result.output)

    def test_the_list_is_capped_by_default(self, seeded: str) -> None:
        capped = runner.invoke(app, ["plan", "next", "-i", seeded, "-n", "2"])
        every = runner.invoke(app, ["plan", "next", "-i", seeded, "--all"])

        assert len(capped.output) < len(every.output)

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["plan", "next", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_objectives_do_not_promise_results(self, seeded: str) -> None:
        """A plan of promises reads its failures as the subject hiding."""
        result = runner.invoke(app, ["plan", "next", "-i", seeded, "--all"])

        assert "search for public" in flat(result.output)


class TestBlocked:
    def test_an_investigation_with_no_name_is_stuck(
        self, investigation_id: str
    ) -> None:
        """No subject means no query; that is worth saying, not hiding."""
        result = runner.invoke(app, ["plan", "next", "-i", investigation_id])

        output = flat(result.output)
        assert result.exit_code == 2
        assert "nothing to start it with" in output

    def test_blocked_actions_are_shown_with_their_remedy(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["plan", "next", "-i", investigation_id])

        output = flat(result.output)
        assert "Worth doing, but blocked" in output
        assert "Remedy" in output

    def test_blockers_read_as_prose_not_storage_keys(
        self, investigation_id: str
    ) -> None:
        result = runner.invoke(app, ["plan", "next", "-i", investigation_id])

        assert "no_starting_point" not in flat(result.output)

    def test_blockers_are_counted(self, investigation_id: str) -> None:
        result = runner.invoke(app, ["plan", "next", "-i", investigation_id])

        assert "Blocked:" in flat(result.output)

    def test_a_workable_investigation_exits_zero(self, seeded: str) -> None:
        result = runner.invoke(app, ["plan", "next", "-i", seeded])

        assert result.exit_code == 0


class TestExplain:
    def test_the_arithmetic_behind_one_area_is_available(
        self, seeded: str
    ) -> None:
        result = runner.invoke(
            app, ["plan", "next", "-i", seeded, "--explain", "identity"]
        )

        output = flat(result.output)
        assert "value" in output
        assert "feasibility" in output

    def test_explain_lists_the_work_it_would_run(self, seeded: str) -> None:
        result = runner.invoke(
            app, ["plan", "next", "-i", seeded, "--explain", "identity"]
        )

        assert "Would run" in flat(result.output)

    def test_an_unknown_area_lists_the_known_ones(self, seeded: str) -> None:
        result = runner.invoke(
            app, ["plan", "next", "-i", seeded, "--explain", "nonsense"]
        )

        output = flat(result.output)
        assert result.exit_code == 1
        assert "Known areas" in output

    def test_an_area_can_be_named_with_a_space(self, seeded: str) -> None:
        """The operator reads 'technical footprint'; storage says otherwise."""
        result = runner.invoke(
            app, ["plan", "next", "-i", seeded, "--explain", "technical footprint"]
        )

        assert result.exit_code == 0

    def test_every_action_in_an_area_is_explained(self, seeded: str) -> None:
        """A gap to search and known nodes to work from are both identity
        work; showing only the first would quietly hide the rest."""
        result = runner.invoke(
            app, ["plan", "next", "-i", seeded, "--explain", "identity"]
        )

        output = flat(result.output)
        assert "search for public identity evidence" in output
        assert "work outward from" in output
        assert "actions serve this area" in output


class TestEngineWiring:
    def test_the_plan_comes_from_the_gaps_and_the_graph(
        self, seeded: str
    ) -> None:
        from osint_profiler.cli.planner import _build

        plan = _build(seeded)

        kinds = {item.action.kind.value for item in plan.actions}
        assert "discover" in kinds
        assert "expand" in kinds

    def test_the_subject_comes_from_the_seed_not_the_title(
        self, seeded: str
    ) -> None:
        from osint_profiler.cli.planner import _build

        plan = _build(seeded)

        targets = " ".join(
            lead.target for item in plan.actions for lead in item.action.leads
        )
        assert "Case" not in targets

    def test_internal_node_ids_never_reach_the_operator(
        self, seeded: str
    ) -> None:
        result = runner.invoke(app, ["plan", "next", "-i", seeded, "--all"])

        output = flat(result.output)
        assert "::" not in output
        assert not re.search(r"\bn-[0-9a-f]{8,}", output)
