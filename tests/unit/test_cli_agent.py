"""`investigate --agent`: a model chooses the steps, the operator chooses whom.

The mock provider plays the model and GitHub is stubbed, so what was fetched is
checked against the stub rather than against what the output says.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import respx
from click.testing import Result
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.investigation import agent_session
from osint_profiler.core.investigation.agent_record import LeadStatus
from osint_profiler.core.models import InvestigationStatus
from osint_profiler.core.providers.ai.base import AIResponseError, TokenUsage
from osint_profiler.core.providers.ai.conversation import (
    ConverseRequest,
    ConverseResponse,
    StopReason,
    ToolCall,
)
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.storage.sqlite import SQLiteStore
from tests.unit._agent_run import Overreaching, fetched, serve, stubbed_github
from tests.unit.test_cli_investigate import _investigation, _seed, flat

runner = CliRunner()

STRONG = (("full_name", "Erkan Şahin"), ("username", "erkanx99"), ("domain", "erkan.example"))


@pytest.fixture(autouse=True)
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "agent.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{path}")
    for name in ("OSINT_PRIVACY_MODE", "OSINT_AI_PROVIDER", "OSINT_MAX_COST"):
        monkeypatch.delenv(name, raising=False)
    return path


@pytest.fixture(autouse=True)
def github(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    with stubbed_github(monkeypatch) as router:
        yield router


@pytest.fixture
def strong() -> str:
    return _seed(_investigation(), *STRONG)


def agent(*args: str) -> Result:
    return runner.invoke(app, ["investigate", "--agent", *args])


def start(investigation: str, *args: str) -> Result:
    return agent("-i", investigation, "--provider", "mock", *args)


def leads(database: Path, investigation: str) -> dict[str, str]:
    """Lead ids by target."""
    session = SQLiteStore(database).agent_sessions.get(investigation)
    assert session is not None
    return {lead.target: lead.id for lead in session.leads}


def scripted(monkeypatch: pytest.MonkeyPatch, *turns: ConverseResponse) -> MockAIProvider:
    provider = MockAIProvider(script=list(turns))
    monkeypatch.setattr(agent_session, "build_provider", lambda name: provider)
    return provider


def calling(*calls: tuple[str, dict[str, object]], cost: float = 0.25) -> ConverseResponse:
    return ConverseResponse(
        text="Thinking aloud.",
        tool_calls=tuple(ToolCall(f"c{n}", name, args) for n, (name, args) in enumerate(calls)),
        stop_reason=StopReason.TOOL_USE,
        usage=TokenUsage(100, 20),
        cost=cost,
    )


CONCLUDE = ("conclude", {"summary": "Nothing.", "findings": []})


class TestARun:
    def test_it_prints_trace_findings_stop_reason_and_cost(
        self, strong: str, database: Path
    ) -> None:
        result = start(strong)
        output = flat(result.output)

        assert result.exit_code == 0, result.output
        assert "Round 1" in output
        assert "github" in output
        assert re.search(r"[1-9]\d* new evidence", output)
        investigation = SQLiteStore(database).investigations.get(strong)
        assert investigation is not None
        (inference,) = investigation.inferences
        assert inference.claim in output
        assert inference.evidence_ids[0] in output
        assert "Critic" in output
        assert "concluded" in output
        assert "Total cost $0.0000" in output
        assert "no model was asked" in output

    def test_open_leads_pause_the_run_and_are_listed(
        self, strong: str, database: Path, github: respx.MockRouter
    ) -> None:
        output = flat(start(strong).output)

        assert "paused" in output
        for target, lead_id in leads(database, strong).items():
            assert target in output
            assert lead_id in output
        assert "@bobsmith" in output, "the evidence that proposed it"
        assert fetched(github) == {"erkanx99"}
        assert f"investigate --agent --resume {strong} --approve" in output

    def test_a_run_with_no_leads_completes(
        self, github: respx.MockRouter, strong: str
    ) -> None:
        serve(github, "erkanx99", "Security engineer")

        result = start(strong)

        assert result.exit_code == 0
        assert "ended in completed" in flat(result.output)

    def test_costs_and_reasons_come_from_the_run(
        self, monkeypatch: pytest.MonkeyPatch, strong: str
    ) -> None:
        look = ("github", {"username": "erkanx99", "reason": "the supplied handle"})
        scripted(monkeypatch, calling(look), calling(CONCLUDE))

        output = flat(start(strong).output)

        assert "the supplied handle" in output
        assert "Thinking aloud." in output
        assert "$0.2500" in output
        assert "Total cost $0.5000" in output

    def test_the_critics_review_is_part_of_the_total(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        class Concluding(MockAIProvider):
            async def converse(self, request: ConverseRequest) -> ConverseResponse:
                ids = re.findall(r'"id": "([0-9a-f-]{36})"', str(request.turns))
                look = ("github", {"username": "erkanx99", "reason": "r"})
                found = {
                    "finding": "An account exists",
                    "evidence_ids": ids[:1],
                    "confidence": 0.5,
                    "type": "observation",
                    "reasoning_summary": "it was read",
                    "contradictions": [],
                }
                end = ("conclude", {"summary": "s", "findings": [found]})
                return calling(end if ids else look)

        provider = Concluding(cost_per_call=0.5)
        monkeypatch.setattr(agent_session, "build_provider", lambda name: provider)

        output = flat(start(strong).output)

        assert "Total cost $1.0000" in output, "two turns at $0.25 and the review"
        session = SQLiteStore(database).agent_sessions.get(strong)
        assert session is not None
        assert session.runs[0].tokens == 2 * 120 + 150

    def test_an_unsupported_claim_is_shown_with_the_part_that_lacks_support(
        self, monkeypatch: pytest.MonkeyPatch, strong: str
    ) -> None:
        monkeypatch.setattr(agent_session, "build_provider", lambda name: Overreaching())
        reason = f"no cited evidence for: {Overreaching.PART}"

        assert reason in flat(start(strong).output)
        for command in ("report", "export"):
            assert reason in flat(runner.invoke(app, [command, "-i", strong]).output), command

    def test_markup_and_control_characters_from_a_source_are_printed_as_text(
        self, monkeypatch: pytest.MonkeyPatch, strong: str
    ) -> None:
        lead = {
            "kind": "username",
            "target": "[bold]evil[/bold]",
            "reason": "\x1b[2Jcleared [/nope]",
            "evidence_ids": [],
        }
        scripted(monkeypatch, calling(("propose_lead", lead), CONCLUDE))

        result = start(strong)

        assert result.exit_code == 0, result.output
        assert "[bold]evil[/bold]" in result.output
        assert "\x1b" not in result.output


class TestAModelThatNeverReports:
    PROSE = ConverseResponse(text='{"summary": "UNCHECKED", "findings": []}')

    def test_it_is_not_called_a_conclusion_and_can_be_resumed(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        scripted(monkeypatch, self.PROSE, self.PROSE)

        result = start(strong)
        output = flat(result.output)

        assert result.exit_code == 2
        assert "the model reported nothing" in output
        assert "nothing was reported" in output
        assert "ended in paused" in output
        assert "concluded" not in output
        assert "summary" not in output
        assert "UNCHECKED" not in output
        assert f"--agent --resume {strong}" in output
        store = SQLiteStore(database)
        session = store.agent_sessions.get(strong)
        assert session is not None
        assert session.runs[0].stop == "no_conclusion"
        assert "UNCHECKED" not in session.model_dump_json()

        scripted(monkeypatch, calling(CONCLUDE))
        again = agent("--resume", strong)

        assert again.exit_code == 0, again.output
        assert "the model concluded" in flat(again.output)


class TestApproval:
    def test_only_the_approved_subject_is_fetched_on_resuming(
        self, strong: str, database: Path, github: respx.MockRouter
    ) -> None:
        start(strong)
        ids = leads(database, strong)

        result = agent("--resume", strong, "--approve", ids["bobsmith"])

        assert result.exit_code == 0, result.output
        assert fetched(github) == {"erkanx99", "bobsmith"}
        assert "paused" in flat(result.output)
        session = SQLiteStore(database).agent_sessions.get(strong)
        assert session is not None
        assert [lead.target for lead in session.pending] == ["carol"]
        assert len(session.runs) == 2

    def test_an_approved_account_is_neither_a_seed_nor_reliable(
        self, strong: str, database: Path
    ) -> None:
        start(strong)
        agent("--resume", strong, "--approve", leads(database, strong)["bobsmith"])

        investigation = SQLiteStore(database).investigations.get(strong)
        assert investigation is not None
        assert {s.value for s in investigation.seeds} == {v for _, v in STRONG}
        about = [e for e in investigation.evidence if "bobsmith" in (e.source_url or "")]
        assert about
        assert {e.source_reliability.value for e in about} == {"low"}

    def test_a_lead_left_undecided_keeps_the_case_open(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        """The resumed model has nothing new to propose. Completing then would
        end the case, and the undecided lead with it."""
        start(strong)
        ids = leads(database, strong)
        scripted(monkeypatch, calling(CONCLUDE))

        agent("--resume", strong, "--approve", ids["bobsmith"])
        store = SQLiteStore(database)
        investigation = store.investigations.get(strong)
        assert investigation is not None
        assert investigation.status is InvestigationStatus.PAUSED

        scripted(monkeypatch, calling(CONCLUDE))
        agent("--resume", strong, "--reject", ids["carol"])
        investigation = store.investigations.get(strong)
        assert investigation is not None
        assert investigation.status is InvestigationStatus.COMPLETED

    def test_a_rejected_lead_stays_rejected_when_found_again(
        self, strong: str, database: Path, github: respx.MockRouter
    ) -> None:
        start(strong)
        ids = leads(database, strong)

        agent("--resume", strong, "--approve", ids["bobsmith"], "--reject", ids["carol"])

        session = SQLiteStore(database).agent_sessions.get(strong)
        assert session is not None
        assert {lead.target: lead.status for lead in session.leads} == {
            "bobsmith": LeadStatus.APPROVED,
            "carol": LeadStatus.REJECTED,
        }
        assert "carol" not in fetched(github)

    def test_leads_already_decided_on_do_not_hold_the_case_open(
        self, strong: str, database: Path
    ) -> None:
        """The model proposes them again, because the page still names them. The
        operator has answered, and a pause with nothing to answer never ends."""
        start(strong)
        ids = leads(database, strong)

        result = agent("--resume", strong, "--approve", ids["bobsmith"], "--reject", ids["carol"])

        assert "ended in completed" in flat(result.output)
        assert "await the operator" not in flat(result.output)

    def test_the_number_of_open_leads_counts_only_the_undecided(
        self, strong: str, database: Path
    ) -> None:
        start(strong)

        result = agent("--resume", strong, "--reject", leads(database, strong)["carol"])

        assert "1 lead(s) await the operator" in flat(result.output)

    def test_an_unknown_lead_runs_nothing_and_names_the_open_ones(
        self, strong: str, database: Path, github: respx.MockRouter
    ) -> None:
        start(strong)
        before = github.calls.call_count

        result = agent("--resume", strong, "--approve", "nope")

        assert result.exit_code == 1
        assert leads(database, strong)["bobsmith"] in result.output
        assert github.calls.call_count == before

    def test_a_lead_no_tool_can_read_cannot_be_approved(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        """Approving it would promise a lookup that cannot happen."""
        lead = {"kind": "domain", "target": "else.example", "reason": "r", "evidence_ids": []}
        scripted(monkeypatch, calling(("propose_lead", lead), CONCLUDE))
        start(strong)

        result = agent("--resume", strong, "--approve", leads(database, strong)["else.example"])

        assert result.exit_code == 1
        assert "cannot be looked up" in flat(result.output)

    def test_resuming_what_was_never_paused_is_refused(
        self, strong: str, github: respx.MockRouter
    ) -> None:
        result = agent("--resume", strong)

        assert result.exit_code == 1
        assert not github.calls


    def test_a_run_that_ended_for_another_reason_is_not_resumed(self, database: Path) -> None:
        """It has a record, but it stopped on the gate and not on a question."""
        weak = _seed(_investigation(), ("city", "İstanbul"))
        start(weak)

        result = agent("--resume", weak)

        assert result.exit_code == 1
        assert "no paused agent run" in flat(result.output)
        session = SQLiteStore(database).agent_sessions.get(weak)
        assert session is not None
        assert len(session.runs) == 1


class TestRefusals:
    @pytest.mark.parametrize("provider", ["anthropic", "groq"])
    def test_a_cloud_provider_is_refused_in_strict_local(
        self,
        monkeypatch: pytest.MonkeyPatch,
        strong: str,
        database: Path,
        github: respx.MockRouter,
        provider: str,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.setenv("GROQ_API_KEY", "k")
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "strict_local")

        result = agent("-i", strong, "--provider", provider)

        assert result.exit_code == 1
        assert "strict_local" in result.output
        assert not github.calls
        store = SQLiteStore(database)
        investigation = store.investigations.get(strong)
        assert investigation is not None
        assert investigation.status is InvestigationStatus.CREATED
        assert store.agent_sessions.get(strong) is None

    @pytest.mark.parametrize("provider", ["anthropic", "groq"])
    def test_a_missing_key_is_named(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, provider: str
    ) -> None:
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")

        result = agent("-i", strong, "--provider", provider)

        assert result.exit_code == 1
        assert f"{provider.upper()}_API_KEY" in result.output

    def test_the_configured_provider_is_the_default(
        self, monkeypatch: pytest.MonkeyPatch, strong: str
    ) -> None:
        assert "--provider" in flat(agent("-i", strong).output)

        monkeypatch.setenv("OSINT_AI_PROVIDER", "mock")
        assert agent("-i", strong).exit_code == 0

    def test_a_depth_with_no_ai_allowance_is_refused_before_it_runs(self, database: Path) -> None:
        """Run anyway, it would leave the case budget_exhausted, which is final."""
        quick = _seed(_investigation("quick"), *STRONG)

        assert start(quick).exit_code == 1
        investigation = SQLiteStore(database).investigations.get(quick)
        assert investigation is not None
        assert investigation.status is InvestigationStatus.CREATED

        assert start(quick, "--depth", "standard").exit_code == 0

    def test_weak_seeds_ask_the_model_nothing(self, github: respx.MockRouter) -> None:
        weak = _seed(_investigation(), ("city", "İstanbul"))

        result = start(weak)

        assert result.exit_code == 2
        assert "seeds too weak" in flat(result.output)
        assert not github.calls

    def test_a_finished_case_cannot_be_run_again(
        self, monkeypatch: pytest.MonkeyPatch, strong: str
    ) -> None:
        scripted(monkeypatch, calling(CONCLUDE), calling(CONCLUDE))
        start(strong)

        result = start(strong)

        assert result.exit_code == 1
        assert "completed" in result.output

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = start("nope")

        assert result.exit_code == 1
        assert "No investigation" in result.output

    @pytest.mark.parametrize(
        "args",
        [
            ["investigate"],
            ["investigate", "-i", "x", "--provider", "mock"],
            ["investigate", "-i", "x", "--approve", "y"],
            ["investigate", "--resume", "x"],
            ["investigate", "--agent"],
            ["investigate", "--agent", "-i", "x", "--approve", "y"],
            ["investigate", "--agent", "-i", "x", "--resume", "y"],
            ["investigate", "--agent", "-i", "x", "--dry-run"],
            ["investigate", "--agent", "-i", "x", "--until", "discovery"],
            ["investigate", "--agent", "-i", "x", "-c", "github"],
            ["investigate", "--agent", "-i", "x", "--provider", "ollama"],
        ],
    )
    def test_options_that_would_be_ignored_are_refused(self, args: list[str]) -> None:
        assert runner.invoke(app, args).exit_code == 2


class TestTheCeilingAcrossResumes:
    """One ceiling covers a run and everything that resumes it. Each run costs $0.25."""

    @pytest.fixture(autouse=True)
    def model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        proposals = [
            ("propose_lead", {"kind": "username", "target": t, "reason": "r", "evidence_ids": []})
            for t in ("bobsmith", "carol")
        ]
        monkeypatch.setattr(
            agent_session,
            "build_provider",
            lambda name: MockAIProvider(script=[calling(*proposals, CONCLUDE)]),
        )

    @staticmethod
    def runs(database: Path, investigation: str) -> list[tuple[float, float]]:
        """What each run cost, and the ceiling it ran under."""
        session = SQLiteStore(database).agent_sessions.get(investigation)
        assert session is not None
        return [(run.cost, run.max_cost) for run in session.runs]

    def test_earlier_runs_count_and_a_spent_ceiling_stops_the_next(
        self, strong: str, database: Path, github: respx.MockRouter
    ) -> None:
        start(strong, "--max-cost", "0.5")
        ids = leads(database, strong)
        second = agent("--resume", strong, "--approve", ids["bobsmith"])
        before = github.calls.call_count

        third = agent("--resume", strong, "--approve", ids["carol"])

        assert "earlier runs spent $0.2500 of this ceiling" in flat(second.output)
        assert third.exit_code == 1
        assert "$0.50 cost ceiling is spent" in flat(third.output)
        assert self.runs(database, strong) == [(0.25, 0.5), (0.25, 0.5)]
        assert github.calls.call_count == before
        store = SQLiteStore(database)
        session = store.agent_sessions.get(strong)
        investigation = store.investigations.get(strong)
        assert session is not None and investigation is not None
        assert [lead.target for lead in session.pending] == ["carol"]
        assert investigation.status is InvestigationStatus.PAUSED

    def test_earlier_spend_is_not_forgotten_inside_a_run(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        start(strong, "--max-cost", "0.6")
        look = ("github", {"username": "erkanx99", "reason": "r"})
        provider = scripted(monkeypatch, *[calling(look, cost=0.2)] * 3)
        monkeypatch.setattr(provider, "estimated_converse_cost", lambda request: 0.2)

        result = agent("--resume", strong)

        assert "budget exhausted" in flat(result.output)
        assert self.runs(database, strong) == [(0.25, 0.6), (pytest.approx(0.2), 0.6)]

    @pytest.mark.parametrize("ceiling", ["0.4", "2"])
    def test_the_configured_ceiling_is_the_current_one(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path, ceiling: str
    ) -> None:
        start(strong)
        monkeypatch.setenv("OSINT_MAX_COST", ceiling)

        agent("--resume", strong)

        assert self.runs(database, strong) == [(0.25, 5.0), (0.25, float(ceiling))]

    def test_a_ceiling_lowered_below_what_was_spent_refuses(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        start(strong, "--max-cost", "3")
        monkeypatch.setenv("OSINT_MAX_COST", "0.1")

        assert agent("--resume", strong).exit_code == 1
        assert len(self.runs(database, strong)) == 1

    def test_the_operator_can_raise_a_spent_ceiling_by_name(
        self, strong: str, database: Path
    ) -> None:
        start(strong, "--max-cost", "0.25")
        assert agent("--resume", strong).exit_code == 1

        agent("--resume", strong, "--max-cost", "1")
        agent("--resume", strong)

        assert self.runs(database, strong) == [(0.25, 0.25), (0.25, 1.0), (0.25, 1.0)]

    def test_a_new_start_has_a_ceiling_of_its_own(self, strong: str, database: Path) -> None:
        start(strong, "--max-cost", "0.25")

        start(strong, "--max-cost", "0.3")

        assert self.runs(database, strong) == [(0.25, 0.25), (0.25, 0.3)]


class TestLimits:
    def test_running_out_of_rounds_is_not_a_conclusion(
        self, monkeypatch: pytest.MonkeyPatch, strong: str
    ) -> None:
        look = ("github", {"username": "erkanx99", "reason": "r"})
        scripted(monkeypatch, calling(look))

        result = start(strong, "--max-rounds", "1")

        assert result.exit_code == 2
        assert "out of rounds" in flat(result.output)
        assert "stopped short" in flat(result.output)

    def test_the_cost_ceiling_binds_and_carries_over_to_a_resume(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        lead = {"kind": "username", "target": "bobsmith", "reason": "r", "evidence_ids": []}
        look = ("github", {"username": "bobsmith", "reason": "r"})
        scripted(monkeypatch, calling(("propose_lead", lead), CONCLUDE))
        start(strong, "--max-cost", "0.3")

        scripted(monkeypatch, *[calling(look, cost=0.4)] * 3)
        result = agent("--resume", strong, "--approve", leads(database, strong)["bobsmith"])

        assert result.exit_code == 2
        assert "budget exhausted" in flat(result.output)

    @pytest.mark.parametrize("cost", ["nan", "inf", "-inf", "-1"])
    @pytest.mark.parametrize(
        "command", [["investigate", "--agent"], ["investigate"], ["budget", "show"]]
    )
    def test_a_ceiling_must_be_a_real_amount(
        self, strong: str, github: respx.MockRouter, command: list[str], cost: str
    ) -> None:
        result = runner.invoke(app, [*command, "-i", strong, "--max-cost", cost])

        assert result.exit_code == 2
        assert "0 or more" in flat(result.output.replace("│", ""))
        assert not github.calls

    def test_a_provider_failure_keeps_the_record(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        provider = scripted(monkeypatch)
        provider.failure = AIResponseError("model fell over")

        result = start(strong)

        assert result.exit_code == 1
        assert "model fell over" in result.output
        session = SQLiteStore(database).agent_sessions.get(strong)
        assert session is not None
        assert len(session.runs) == 1


class TestTheRecord:
    def test_it_survives_the_case_being_saved_again(self, strong: str, database: Path) -> None:
        """Saving replaces the investigation's row, which cascades."""
        start(strong)
        store = SQLiteStore(database)
        investigation = store.investigations.get(strong)
        assert investigation is not None

        store.save_investigation(investigation)

        assert store.agent_sessions.get(strong) is not None

    @pytest.mark.parametrize("purge", [[], ["--purge"]])
    def test_deleting_the_case_deletes_it(
        self, strong: str, database: Path, purge: list[str]
    ) -> None:
        start(strong)
        assert b"bobsmith" in database.read_bytes()

        runner.invoke(app, ["privacy", "delete", "-i", strong, "--yes", *purge])

        store = SQLiteStore(database)
        assert store.investigations.get(strong) is None
        assert store.agent_sessions.get(strong) is None
        if purge:
            assert b"bobsmith" not in database.read_bytes()

    def test_deleting_the_engagement_deletes_it(self, strong: str, database: Path) -> None:
        start(strong)
        store = SQLiteStore(database)
        investigation = store.investigations.get(strong)
        assert investigation is not None

        store.engagements.delete(investigation.engagement_id)

        assert store.agent_sessions.get(strong) is None

    def test_a_case_deleted_during_a_run_does_not_come_back(
        self, monkeypatch: pytest.MonkeyPatch, strong: str, database: Path
    ) -> None:
        provider = scripted(monkeypatch, calling(CONCLUDE))
        converse = provider.converse

        async def deleting(request: object) -> ConverseResponse:
            SQLiteStore(database).investigations.delete(strong)
            return await converse(request)  # type: ignore[arg-type]

        monkeypatch.setattr(provider, "converse", deleting)

        result = start(strong)

        assert result.exit_code == 1
        assert "deleted" in result.output
        store = SQLiteStore(database)
        assert store.investigations.get(strong) is None
        assert store.agent_sessions.get(strong) is None
