"""What the budget commands must show an operator.

The output's central risk is a misleading zero: a $0.00 total means "nothing
was priced" as often as it means "nothing was spent", and those need different
responses. The other is a bare usage count, which says nothing about whether a
run is about to stop.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from osint_profiler.cli import budget as budget_cli
from osint_profiler.cli.main import app
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits, Prices, Resource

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


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture(autouse=True)
def unpriced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test from an unconfigured, unpriced environment."""
    for name in (
        "OSINT_PRICE_PER_SEARCH",
        "OSINT_PRICE_PER_FETCH",
        "OSINT_PRICE_PER_1K_AI_TOKENS",
        "OSINT_PRICE_PER_IMAGE",
    ):
        monkeypatch.delenv(name, raising=False)


def _investigation(depth: str = "standard") -> str:
    engagement = runner.invoke(app, ["engagement", "create", "--name", "Budget host"])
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
            "--depth",
            depth,
        ],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


class TestPlan:
    """Answers 'what will this actually do?' before a run, not after."""

    def test_a_depth_shows_every_ceiling(self) -> None:
        result = runner.invoke(app, ["budget", "plan", "--depth", "standard"])

        output = flat(result.output)
        for label in ("searches", "fetches", "AI tokens", "images", "time"):
            assert label in output

    def test_deep_is_stated_to_be_bounded(self) -> None:
        """An operator choosing DEEP should not expect an unlimited run."""
        result = runner.invoke(app, ["budget", "plan", "--depth", "deep"])

        assert "bounded, not unlimited" in flat(result.output)

    def test_quick_does_not_carry_that_note(self) -> None:
        result = runner.invoke(app, ["budget", "plan", "--depth", "quick"])

        assert "bounded, not unlimited" not in flat(result.output)

    def test_an_unpriced_environment_is_called_out(self) -> None:
        """Otherwise an estimate of $0.00 reads as a promise."""
        result = runner.invoke(app, ["budget", "plan"])

        assert "No provider prices are configured" in flat(result.output)

    def test_configured_prices_drop_the_warning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OSINT_PRICE_PER_SEARCH", "0.01")

        result = runner.invoke(app, ["budget", "plan"])

        assert "No provider prices are configured" not in flat(result.output)

    def test_a_cost_ceiling_is_shown(self) -> None:
        result = runner.invoke(app, ["budget", "plan", "--max-cost", "2.50"])

        assert "$2.50" in flat(result.output)


class TestDepths:
    def test_every_depth_is_compared(self) -> None:
        result = runner.invoke(app, ["budget", "depths"])

        output = flat(result.output)
        for depth in ("quick", "standard", "deep"):
            assert depth in output

    def test_ceilings_grow_with_depth(self) -> None:
        result = runner.invoke(app, ["budget", "depths"])

        output = flat(result.output)
        assert "10" in output and "200" in output

    def test_cost_is_explained_as_the_operators_choice(self) -> None:
        result = runner.invoke(app, ["budget", "depths"])

        assert "operator's to set" in flat(result.output)


class TestShow:
    def test_usage_is_always_shown_against_its_ceiling(self) -> None:
        """A bare count of 43 says nothing about whether the run will stop."""
        result = runner.invoke(app, ["budget", "show", "-i", _investigation()])

        output = flat(result.output)
        assert "Used" in output
        assert "Limit" in output

    def test_every_resource_has_a_row(self) -> None:
        """A missing row is ambiguous: unused, or never wired up?"""
        result = runner.invoke(app, ["budget", "show", "-i", _investigation()])

        output = flat(result.output)
        for label in ("Search requests", "Pages fetched", "AI tokens", "Elapsed"):
            assert label in output

    def test_the_depths_ceilings_are_the_ones_reported(self) -> None:
        result = runner.invoke(app, ["budget", "show", "-i", _investigation("quick")])

        # QUICK permits ten searches; STANDARD permits fifty.
        assert "10" in flat(result.output)

    def test_the_cost_ceiling_is_shown(self) -> None:
        result = runner.invoke(
            app, ["budget", "show", "-i", _investigation(), "--max-cost", "3.00"]
        )

        assert "$3.00" in flat(result.output)

    def test_an_unknown_investigation_fails_clearly(self) -> None:
        result = runner.invoke(app, ["budget", "show", "-i", "nope"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_a_fresh_budget_is_not_exhausted(self) -> None:
        result = runner.invoke(app, ["budget", "show", "-i", _investigation()])

        assert result.exit_code == 0
        assert "Budget exhausted" not in flat(result.output)

    def test_a_quick_run_does_not_open_by_claiming_exhaustion(self) -> None:
        """QUICK permits no AI, images or expansions. Those zeros are the
        profile, not a budget that ran out before anything started."""
        result = runner.invoke(app, ["budget", "show", "-i", _investigation("quick")])

        assert result.exit_code == 0
        assert "Budget exhausted" not in flat(result.output)

    def test_a_forbidden_resource_reads_as_not_permitted(self) -> None:
        """A limit of 0 beside a usage of 0 otherwise reads as almost spent."""
        result = runner.invoke(app, ["budget", "show", "-i", _investigation("quick")])

        assert "not permitted" in flat(result.output)


class TestReportRendering:
    """The report writer, exercised directly for the states a fresh
    investigation cannot reach through the CLI."""

    def test_an_unpriced_run_says_so_rather_than_showing_a_bare_zero(self) -> None:
        engine = BudgetEngine()
        engine.record(Resource.SEARCH, 5)

        with _captured(budget_cli) as output:
            budget_cli._print_report(engine.report())

        assert "No provider prices are configured" in flat(output())

    def test_refusals_mark_the_run_as_truncated(self) -> None:
        """A refusal is reported even when no ceiling was used up: the run
        still returned less than a complete one would have."""
        engine = BudgetEngine(BudgetLimits(max_searches=0))
        engine.spend_on(Resource.SEARCH)

        with _captured(budget_cli) as output:
            budget_cli._print_report(engine.report())

        text = flat(output())
        assert "1 request(s) refused" in text
        assert "truncated, not exhaustive" in text

    def test_exhaustion_names_the_ceiling_and_exits_non_zero(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_fetches=2))
        engine.record(Resource.FETCH, 2)

        with _captured(budget_cli) as output, pytest.raises(typer.Exit) as caught:
            budget_cli._print_report(engine.report())

        assert caught.value.exit_code == 2
        assert "Pages fetched" in flat(output())

    def test_a_priced_run_shows_no_unpriced_warning(self) -> None:
        engine = BudgetEngine(prices=Prices(per_search=0.01))
        engine.record(Resource.SEARCH, 5)

        with _captured(budget_cli) as output:
            budget_cli._print_report(engine.report())

        text = flat(output())
        assert "No provider prices" not in text
        assert "$0.05" in text
