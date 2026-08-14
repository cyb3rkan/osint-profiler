"""The whole console workflow, in the order an operator performs it (§54).

Every command group has unit tests, and each one builds its own fixtures and
throws them away. That leaves the sequence untested: whether the id printed by
`engagement create` is accepted by `investigation create`, whether an
investigation that has been run is still readable by `report`, whether
`privacy delete` actually removes what the earlier commands wrote.

Those seams are where a console tool breaks, and they break in a way no unit
test sees — each command passes alone while the workflow does not work.

So these tests share one database across a whole session and drive the CLI in
order, the way §55's release gate requires the console to be usable before any
web work begins. They assert on what an operator sees and on exit codes, never
on internals: an acceptance test that reaches into the store would stop being
an acceptance test.

Offline by design. `tests/conftest.py` blocks name resolution suite-wide, so a
run here reaches no network and every collector fails politely. That is not a
limitation of the test — it is the most common real condition (no API keys
configured) and the one where the platform most needs to stay honest about
what it did not do.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app

pytestmark = pytest.mark.acceptance

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's wrapping so assertions match content, not width."""
    return " ".join(output.split())


def run(*args: str, expect: int | None = 0) -> str:
    """Invoke the CLI and return its output, asserting the exit code.

    `expect=None` accepts any code, for the commands whose exit status is
    itself part of what a test is examining.
    """
    result = runner.invoke(app, list(args))
    if expect is not None:
        assert result.exit_code == expect, (
            f"`{' '.join(args)}` exited {result.exit_code}\n{result.output}"
        )
    return result.output


def run_json(*args: str) -> dict:
    """Invoke a command that emits JSON, and parse it.

    Reads `.stdout` rather than `.output`: `export` writes through raw
    `sys.stdout` on purpose (Rich wraps lines and interprets brackets, and
    JSON is full of both), and Typer's `.output` does not capture that.
    """
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, f"`{' '.join(args)}` failed\n{result.output}"
    return json.loads(result.stdout)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """One database for a whole workflow, as an operator would have."""
    database = tmp_path / "acceptance.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    yield database


@pytest.fixture
def case(workspace: Path) -> tuple[str, str]:
    """An engagement and investigation created through the CLI itself.

    Built by parsing the ids out of the commands' own output rather than by
    writing to the store, because "the id this command prints is the id the
    next command accepts" is one of the things under test.
    """
    created = run("engagement", "create", "--name", "Acceptance")
    engagement = re.search(r"Created engagement\s+(\S+)", created)
    assert engagement, created

    opened = run(
        "investigation", "create",
        "--engagement", engagement.group(1),
        "--title", "Case",
    )
    investigation = re.search(r"Created investigation\s+(\S+)", opened)
    assert investigation, opened

    return engagement.group(1), investigation.group(1)


@pytest.fixture
def seeded(case: tuple[str, str]) -> str:
    """An investigation whose seeds will open the intelligence gate."""
    _, investigation = case
    for seed_type, value in (
        ("full_name", "Erkan Şahin"),
        ("username", "erkanx99"),
        ("domain", "erkan.example"),
    ):
        run("seed", "add", "-i", investigation, "-t", seed_type, "-v", value)
    return investigation


@pytest.fixture
def investigated(seeded: str) -> str:
    """A seeded investigation that has been run once."""
    run("investigate", "-i", seeded)
    return seeded


@pytest.fixture
def run_output(seeded: str) -> str:
    """The output of the *first* investigate on a fresh investigation.

    Separate from `investigated` because a second `investigate` short-circuits
    with "run from state completed" and prints no phase table — so a test that
    re-ran the command to read its output would be asserting against the
    resume notice instead of against the run.
    """
    return run("investigate", "-i", seeded)


class TestTheSetupSequence:
    """Each command must accept what the previous one printed."""

    def test_an_engagement_id_is_accepted_by_investigation_create(
        self, case: tuple[str, str]
    ) -> None:
        engagement, investigation = case

        assert engagement and investigation
        assert engagement != investigation

    def test_the_investigation_is_listed_afterwards(
        self, case: tuple[str, str]
    ) -> None:
        _, investigation = case

        assert investigation[:8] in flat(run("investigation", "list"))

    def test_seeds_survive_into_the_next_command(self, seeded: str) -> None:
        assert "erkanx99" in flat(run("seed", "list", "-i", seeded))

    def test_the_gate_reads_the_seeds_that_were_added(self, seeded: str) -> None:
        assert "erkanx99" in flat(run("gate", "check", "-i", seeded, expect=None))


class TestSeedScoringReadsAsASentence:
    """The explanation is the half an operator acts on, so it has to parse.

    Found during this phase: the fragments were mixed adjectives and verb
    phrases behind one "is", so a handle with digits rendered as "handle
    'erkanx99' is contains digits".
    """

    def test_a_handle_with_digits_explains_itself_grammatically(
        self, seeded: str
    ) -> None:
        output = flat(run("gate", "check", "-i", seeded, expect=None))

        assert "is contains" not in output
        assert "contains digits" in output


class TestARunProducesSomethingReadable:
    def test_the_run_completes(self, seeded: str) -> None:
        assert "completed" in flat(run("investigate", "-i", seeded))

    def test_the_run_reports_what_it_collected(self, run_output: str) -> None:
        """Counts, not a bare success: a run that found nothing and a run that
        found something must not print the same line."""
        assert re.search(r"\d+ evidence", flat(run_output))

    def test_the_graph_note_is_printed(self, run_output: str) -> None:
        """The run has to say what it built, even when that is nothing.

        The wording of the counts is pinned in a unit test instead: these runs
        are offline, so every count is zero and no singular form ever appears
        here to assert against.
        """
        assert re.search(r"graph holds .{0,60}", flat(run_output))

    def test_rerunning_a_finished_investigation_is_not_an_error(
        self, investigated: str
    ) -> None:
        """An operator who repeats the command gets an explanation, not a
        second run and not a failure."""
        assert "completed" in flat(run("investigate", "-i", investigated))


class TestEveryReadCommandRunsAfterAnInvestigation:
    """The sequence the run's own closing message tells an operator to follow.

    A command that works on a hand-built fixture and fails on a real run is
    the exact defect an acceptance test exists to catch.
    """

    @pytest.mark.parametrize(
        "command",
        [
            "contradictions",
            "timeline",
            "exposure",
            "dashboard",
            "tree",
            "report",
        ],
    )
    def test_the_command_succeeds(self, investigated: str, command: str) -> None:
        run(command, "-i", investigated)

    @pytest.mark.parametrize(
        "command",
        [
            ("graph", "summary"),
            ("graph", "audit"),
            ("plan", "next"),
        ],
    )
    def test_the_subcommand_succeeds(
        self, investigated: str, command: tuple[str, str]
    ) -> None:
        """Command groups, which take their investigation on the subcommand."""
        run(*command, "-i", investigated)

    def test_gaps_reports_and_exits_two_on_a_fresh_run(
        self, investigated: str
    ) -> None:
        """Documented behaviour, not a failure: exit 2 lets a pipeline refuse
        a report with consequential holes, and a just-collected investigation
        almost always has them. Pinned because a script gating on this would
        otherwise break silently if the code changed."""
        result = runner.invoke(app, ["gaps", "-i", investigated])

        assert result.exit_code == 2
        assert "gap(s) shown" in flat(result.output)

    def test_the_gaps_exit_code_is_documented_in_help(self) -> None:
        """An operator writing that pipeline has to be able to find it."""
        assert "Exits 2" in flat(run("gaps", "--help"))


class TestTheRunStaysHonestWithNoNetwork:
    """The most common real condition: no keys, no reachable sources.

    §16 and §52's shared requirement — the platform must not let a run that
    could not look report as a run that looked and found nothing.
    """

    def test_a_run_without_sources_still_completes(self, seeded: str) -> None:
        assert "completed" in flat(run("investigate", "-i", seeded))

    def test_an_unreachable_collector_does_not_end_the_run(
        self, investigated: str
    ) -> None:
        assert "completed" in flat(run("investigate", "-i", investigated))

    def test_missing_analysts_are_named_rather_than_silent(
        self, run_output: str
    ) -> None:
        """"no analyst configured" and "found nothing" are different results,
        and with no key configured this run is the first one."""
        assert "analyst(s) unavailable" in flat(run_output)

    def test_the_report_does_not_claim_the_subject_is_clean(
        self, investigated: str
    ) -> None:
        """An investigation that reached nothing must not read as an all-clear.
        This is the failure that turns a broken run into a false assurance."""
        output = flat(run("report", "-i", investigated)).lower()

        for phrase in ("no exposure found", "nothing was found about"):
            assert phrase not in output


class TestExport:
    def test_the_export_is_valid_json_on_stdout(self, investigated: str) -> None:
        """Pipeable. An operator redirecting this into a file must get JSON and
        nothing else, which is why notices go to stderr."""
        document = run_json("export", "-i", investigated)

        assert document["kind"] == "osint-profiler.investigation"
        assert document["schema_version"]

    def test_the_export_carries_its_masking_policy(
        self, investigated: str
    ) -> None:
        """A consumer has to know whether it is holding masked data."""
        assert "masking" in run_json("export", "-i", investigated)

    def test_a_masked_export_is_still_valid_json(self, investigated: str) -> None:
        document = run_json("export", "-i", investigated, "--mask", "strict")

        assert document["kind"] == "osint-profiler.investigation"

    def test_the_export_marks_inference_apart_from_evidence(
        self, investigated: str
    ) -> None:
        """§16 in the machine-readable output: a consumer must be able to tell
        what was observed from what was reasoned, without re-deriving it."""
        document = run_json("export", "-i", investigated)

        assert "evidence" in document
        assert "caveat" in document

    def test_writing_to_a_file_refuses_to_overwrite(
        self, investigated: str, tmp_path: Path
    ) -> None:
        """Destructive-by-surprise is the thing to avoid: an operator who
        exports twice must not silently lose the first one."""
        target = tmp_path / "out.json"
        run("export", "-i", investigated, "-o", str(target))

        second = runner.invoke(
            app, ["export", "-i", investigated, "-o", str(target)]
        )

        assert second.exit_code != 0
        assert "--force" in flat(second.output)


class TestPrivacyClosesTheWorkflow:
    """The last thing an operator does with a case, and the one that has to be
    true: what the earlier commands wrote must actually go away."""

    def test_disclosures_names_the_developer_promise(
        self, investigated: str
    ) -> None:
        assert "sends nothing to its developers" in flat(run("privacy", "disclosures"))

    def test_deleting_removes_the_investigation(self, investigated: str) -> None:
        run("privacy", "delete", "-i", investigated, "--yes")

        assert investigated[:8] not in flat(run("investigation", "list"))

    def test_reading_a_deleted_investigation_fails_cleanly(
        self, investigated: str
    ) -> None:
        """Not a traceback: the operator asked for something that is gone, and
        that is an ordinary answer rather than a crash."""
        run("privacy", "delete", "-i", investigated, "--yes")

        result = runner.invoke(app, ["report", "-i", investigated])

        assert result.exit_code != 0
        assert "Traceback" not in result.output

    def test_a_purge_removes_the_bytes_too(
        self, investigated: str, workspace: Path
    ) -> None:
        run("privacy", "delete", "-i", investigated, "--yes", "--purge")

        assert b"erkanx99" not in workspace.read_bytes()


class TestTheOperatorCanFindTheirWay:
    """A console-first tool is only usable if its own help is."""

    def test_the_top_level_help_lists_the_workflow_commands(self) -> None:
        output = flat(run("--help"))

        for command in ("engagement", "investigation", "seed", "investigate", "report"):
            assert command in output

    def test_status_runs_before_anything_is_configured(
        self, workspace: Path
    ) -> None:
        """The first command a new operator runs, on an empty database."""
        assert "Privacy mode" in flat(run("status"))

    def test_a_missing_investigation_is_reported_not_crashed(
        self, workspace: Path
    ) -> None:
        result = runner.invoke(app, ["report", "-i", "does-not-exist"])

        assert result.exit_code != 0
        assert "Traceback" not in result.output


class TestAnUnusableDatabaseIsExplained:
    """Found at the §55 gate: every command that opened the store printed a
    Python traceback when the file was not a database.

    Two problems with that. It tells an operator nothing they can act on —
    the actual cause is one line buried in twenty of stack — and it prints
    absolute source paths onto a terminal that may be shared or logged.
    """

    @pytest.fixture
    def corrupt(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        database = tmp_path / "corrupt.db"
        database.write_bytes(b"this is not a sqlite file at all")
        monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
        return database

    @pytest.mark.parametrize(
        "command",
        [
            ("investigation", "list"),
            ("engagement", "list"),
        ],
    )
    def test_the_command_exits_rather_than_crashing(
        self, corrupt: Path, command: tuple[str, str]
    ) -> None:
        """Asserted on the escaping exception rather than on the absence of
        the word "Traceback" in the output.

        CliRunner captures an unhandled exception instead of rendering it, so
        `.output` is empty in the broken case — and a test looking for
        "Traceback" not being present passes against exactly the defect it was
        written to catch.

        A deliberate `typer.Exit` also arrives here, as `SystemExit`. That is
        the outcome we want, so the distinction under test is a controlled
        exit versus any other exception reaching the top.
        """
        result = runner.invoke(app, list(command))

        assert isinstance(result.exception, SystemExit), result.exception
        assert result.exit_code == 1
        assert "Cannot open the database" in flat(result.output)

    def test_the_message_names_the_file_and_what_to_do(
        self, corrupt: Path
    ) -> None:
        """The path is the operator's own configuration, and it is the first
        thing they need; the source tree's layout is not."""
        result = runner.invoke(app, ["investigation", "list"])
        output = flat(result.output)

        assert "Cannot open the database" in output
        assert "OSINT_DATABASE_URL" in output

    def test_no_source_paths_are_printed(self, corrupt: Path) -> None:
        """A rendered traceback names the installation's own directories,
        which is not the operator's information to leak onto a terminal that
        may be shared or logged."""
        result = runner.invoke(app, ["investigation", "list"])

        assert "Cannot open the database" in flat(result.output)
        assert "osint_profiler\\cli" not in result.output
        assert "osint_profiler/cli" not in result.output

    def test_a_healthy_database_is_unaffected(self, workspace: Path) -> None:
        """The guard must not swallow the ordinary case."""
        assert "No investigations found" in flat(run("investigation", "list"))
