"""What the investigate command must show an operator.

The output's central risk is that a truncated run reads as a finished one.
Both produce some evidence, some entities, a graph — and only one of them is a
complete picture. An operator who misreads the first will treat its gaps as
facts about the subject.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match content, not width."""
    return " ".join(output.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture(autouse=True)
def no_search_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a real key make these tests reach the network."""
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)


def _investigation(depth: str = "standard") -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Run host"])
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        [
            "investigation", "create",
            "--engagement", match.group(1),
            "--title", "Case",
            "--depth", depth,
        ],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


def _seed(investigation_id: str, *pairs: tuple[str, str]) -> str:
    for seed_type, value in pairs:
        result = runner.invoke(
            app, ["seed", "add", "-i", investigation_id, "-t", seed_type, "-v", value]
        )
        assert result.exit_code == 0, result.output
    return investigation_id


@pytest.fixture
def strong() -> str:
    """An investigation whose seeds will open the intelligence gate."""
    return _seed(
        _investigation(),
        ("full_name", "Erkan Şahin"),
        ("username", "erkanx99"),
        ("domain", "erkan.example"),
    )


@pytest.fixture
def weak() -> str:
    """An investigation whose seeds describe a group, not a person."""
    return _seed(_investigation(), ("city", "İstanbul"))


class TestRunning:
    def test_a_strong_investigation_runs_to_completion(self, strong: str) -> None:
        result = runner.invoke(app, ["investigate", "-i", strong])

        assert result.exit_code == 0
        assert "completed" in flat(result.output)

    def test_the_run_reports_every_phase(self, strong: str) -> None:
        result = runner.invoke(app, ["investigate", "-i", strong])

        output = flat(result.output)
        for phase in ("seed_resolution", "discovery", "correlation", "analysis"):
            assert phase in output

    def test_the_investigation_is_saved_in_its_final_state(
        self, strong: str
    ) -> None:
        runner.invoke(app, ["investigate", "-i", strong])

        status = runner.invoke(app, ["investigation", "status", strong])

        assert "completed" in flat(status.output)

    def test_a_run_can_stop_at_a_named_phase(self, strong: str) -> None:
        result = runner.invoke(
            app, ["investigate", "-i", strong, "--until", "correlation"]
        )

        output = flat(result.output)
        assert result.exit_code == 0
        assert "stopped where you asked" in output
        assert "expansion" not in output

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["investigate", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)


class TestTruncation:
    """A truncated run must not read as a finished one."""

    def test_weak_seeds_stop_the_run_with_a_warning(self, weak: str) -> None:
        result = runner.invoke(app, ["investigate", "-i", weak])

        output = flat(result.output)
        assert result.exit_code == 2
        assert "seeds too weak" in output

    def test_truncation_says_the_gaps_are_ours_not_the_subjects(
        self, weak: str
    ) -> None:
        """The misreading this line exists to prevent."""
        result = runner.invoke(app, ["investigate", "-i", weak])

        output = flat(result.output)
        assert "stopped short" in output
        assert "not facts about the subject" in output

    def test_a_completed_run_carries_no_truncation_warning(
        self, strong: str
    ) -> None:
        result = runner.invoke(app, ["investigate", "-i", strong])

        assert "stopped short" not in flat(result.output)

    def test_a_gate_closed_run_lands_in_insufficient_seed(self, weak: str) -> None:
        runner.invoke(app, ["investigate", "-i", weak])

        status = runner.invoke(app, ["investigation", "status", weak])

        assert "insufficient_seed" in flat(status.output)


class TestRoster:
    def test_the_run_names_what_its_depth_never_asked(self, strong: str) -> None:
        """A source never asked and one that found nothing are the same shape
        in a report; naming the first keeps them apart."""
        result = runner.invoke(app, ["investigate", "-i", strong])

        output = flat(result.output)
        assert "not run" in output
        assert "document" in output

    def test_the_not_run_note_survives_a_chatty_phase(self) -> None:
        """It is the only line separating "we did not look" from "nothing was
        there", so a phase with several notes must not push it off the end.

        Regression: the detail column keeps three lines, and adding one
        collector was once enough to truncate this note away silently.
        """
        from osint_profiler.cli.investigate import _MAX_DETAIL_LINES, _detail_lines
        from osint_profiler.core.orchestrator.model import Phase, PhaseResult

        phase = PhaseResult(phase=Phase.DISCOVERY)
        phase.notes.extend(
            [
                "website: no seeds this collector can work from",
                "visual: no seeds this collector can work from",
                "github: no seeds this collector can work from",
                "3 of 6 collectors produced results",
                "not run: document",
            ]
        )

        lines = _detail_lines(phase)

        assert len(lines) <= _MAX_DETAIL_LINES
        assert any(line.startswith("not run:") for line in lines)

    def test_a_faulted_claim_is_printed_with_the_reason(
        self, strong: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from osint_profiler.cli import investigate
        from osint_profiler.core.models import CritiqueRecord, Investigation
        from osint_profiler.core.orchestrator.model import Phase, PhaseResult, RunResult

        async def run(store: object, found: Investigation, **_: object) -> RunResult:
            found.critiques = [
                CritiqueRecord(
                    inference_id="i",
                    claim="Builds [tools]",
                    defect="unsupported",
                    reason="no cited evidence for: tools",
                )
            ]
            phase = PhaseResult(phase=Phase.ANALYSIS, notes=["[unsupported] a note"])
            return RunResult(investigation_id=found.id, phases=[phase])

        monkeypatch.setattr(investigate, "_run", run)

        output = flat(runner.invoke(app, ["investigate", "-i", strong]).output)

        assert "[unsupported] a note" in output
        assert "Builds [tools] [unsupported] no cited evidence for: tools" in output

    def test_a_skip_reason_still_leads_the_detail_column(self) -> None:
        """Why a phase could not run at all outranks everything else in it."""
        from osint_profiler.cli.investigate import _detail_lines
        from osint_profiler.core.orchestrator.model import Phase, PhaseResult

        phase = PhaseResult(
            phase=Phase.DISCOVERY, skipped_reason="the intelligence gate stayed closed"
        )
        phase.notes.extend(["not run: document", "some other note"])

        lines = _detail_lines(phase)

        assert lines[0] == "the intelligence gate stayed closed"
        assert any(line.startswith("not run:") for line in lines)

    def test_an_unknown_collector_is_refused_rather_than_ignored(
        self, strong: str
    ) -> None:
        """A typo that silently ran nothing looks like a source with nothing."""
        result = runner.invoke(
            app, ["investigate", "-i", strong, "-c", "nonsense"]
        )

        output = flat(result.output)
        assert result.exit_code == 1
        assert "Unknown collector" in output
        assert "Known:" in output

    def test_a_named_collector_narrows_the_run(self, strong: str) -> None:
        result = runner.invoke(
            app, ["investigate", "-i", strong, "-c", "username", "--dry-run"]
        )

        assert "Collectors: username" in flat(result.output)

    def test_narrowing_names_everything_it_dropped(self, strong: str) -> None:
        """Reporting only the depth's own skips would quietly omit exactly the
        collectors the operator's flag removed."""
        result = runner.invoke(
            app, ["investigate", "-i", strong, "-c", "username", "--dry-run"]
        )

        output = flat(result.output)
        assert "this run does not include" in output
        for dropped in ("website", "github", "domain", "document"):
            assert dropped in output

    def test_an_unnarrowed_run_attributes_skips_to_the_depth(
        self, strong: str
    ) -> None:
        result = runner.invoke(app, ["investigate", "-i", strong, "--dry-run"])

        assert "standard does not run" in flat(result.output)


class TestDryRun:
    def test_a_dry_run_shows_the_plan(self, strong: str) -> None:
        result = runner.invoke(app, ["investigate", "-i", strong, "--dry-run"])

        output = flat(result.output)
        assert "seed_resolution" in output
        assert "analysis" in output

    def test_a_dry_run_shows_the_ceilings(self, strong: str) -> None:
        result = runner.invoke(app, ["investigate", "-i", strong, "--dry-run"])

        assert "searches" in flat(result.output)

    def test_a_dry_run_says_it_collected_nothing(self, strong: str) -> None:
        result = runner.invoke(app, ["investigate", "-i", strong, "--dry-run"])

        assert "reports the plan, not a run" in flat(result.output)

    def test_a_dry_run_honours_the_cost_ceiling(self, strong: str) -> None:
        """The plan must describe the run the operator asked for."""
        result = runner.invoke(
            app, ["investigate", "-i", strong, "--dry-run", "--max-cost", "1.25"]
        )

        assert "$1.25" in flat(result.output)

    def test_a_dry_run_does_not_move_the_investigation(self, strong: str) -> None:
        runner.invoke(app, ["investigate", "-i", strong, "--dry-run"])

        status = runner.invoke(app, ["investigation", "status", strong])

        assert "created" in flat(status.output)


class TestBudget:
    def test_a_cost_ceiling_is_accepted(self, strong: str) -> None:
        result = runner.invoke(
            app, ["investigate", "-i", strong, "--max-cost", "0.50"]
        )

        assert result.exit_code == 0

    def test_a_zero_ceiling_still_runs_the_free_phases(self, strong: str) -> None:
        """Local analysis over work already paid for costs nothing."""
        result = runner.invoke(
            app, ["investigate", "-i", strong, "--max-cost", "0"]
        )

        assert "seed_resolution" in flat(result.output)


class TestEngagementBinding:
    def test_a_run_needs_its_engagement(
        self, strong: str, isolated_database: Path
    ) -> None:
        """The engagement carries the authorization; without it nothing runs.

        Exercised directly rather than through the CLI: the schema cascades
        an engagement's deletion to its investigations, so a missing
        engagement is unreachable from the command line. The guard exists for
        a store reached some other way, and it should still hold there.
        """
        import asyncio

        import typer

        from osint_profiler.cli.investigate import _run
        from osint_profiler.core.storage.sqlite import SQLiteStore

        store = SQLiteStore(isolated_database)
        investigation = store.investigations.get(strong)
        assert investigation is not None

        investigation.engagement_id = "eng-that-never-existed"

        with pytest.raises(typer.Exit) as caught:
            asyncio.run(_run(store, investigation, until=None, max_cost=None))

        assert caught.value.exit_code == 1
