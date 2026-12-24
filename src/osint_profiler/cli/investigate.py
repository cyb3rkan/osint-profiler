"""Running an investigation end to end from the console.

The output has one job beyond reporting what happened: making the difference
between a finished run and a truncated one impossible to miss. Those produce
similar-looking results — some evidence, some entities, a graph — and only one
of them is a complete picture. An operator who reads a budget-exhausted run as
a finished one will treat its gaps as facts about the subject.

So the stop reason leads the summary, truncation is stated in yellow rather
than implied by a count, and a run that reached outward and collected nothing
says whether that was an absence of results or an absence of collectors.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli import agent as agent_cli
from osint_profiler.cli._context import (
    cost_ceiling,
    make_console,
    open_store,
    plain,
    print_critiques,
)
from osint_profiler.config import get_settings
from osint_profiler.core.analysts.critic import Critic
from osint_profiler.core.analysts.evidence import EvidenceAnalyst
from osint_profiler.core.analysts.identity import IdentityAnalyst
from osint_profiler.core.analysts.planner import PlanningAnalyst
from osint_profiler.core.analysts.timeline import TimelineAnalyst
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetReport, Resource
from osint_profiler.core.budget.profiles import limits_for
from osint_profiler.core.cache.service import CacheService
from osint_profiler.core.collectors.factory import COLLECTOR_FACTORIES
from osint_profiler.core.collectors.factory import (
    build_registry as build_collectors,
)
from osint_profiler.core.investigation.agent_session import AgentOptions, AgentProvider
from osint_profiler.core.investigation.service import InvestigationService
from osint_profiler.core.models import (
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
)
from osint_profiler.core.orchestrator.engine import (
    PIPELINE,
    STATE_BY_PHASE,
    InvestigationOrchestrator,
    OrchestratorContext,
)
from osint_profiler.core.orchestrator.model import (
    Phase,
    PhaseResult,
    RunResult,
    StopReason,
)
from osint_profiler.core.providers.ai.factory import build_ai_service
from osint_profiler.core.providers.search.base import SearchResponse
from osint_profiler.core.providers.search.factory import build_search_service
from osint_profiler.core.security.http_client import FetchResult, SecureHttpClient
from osint_profiler.core.storage.sqlite import SQLiteStore

console = make_console()

#: How each stop reason reads, and how loudly. The enum values are storage
#: keys; an operator should not have to translate "reached_requested_phase".
_STOP_LABEL: dict[StopReason, tuple[str, str]] = {
    StopReason.COMPLETED: ("completed", "green"),
    StopReason.REACHED_REQUESTED_PHASE: ("stopped where you asked", "cyan"),
    StopReason.NOTHING_LEFT: ("nothing left to do", "green"),
    StopReason.GATE_CLOSED: ("seeds too weak to proceed", "yellow"),
    StopReason.BUDGET_EXHAUSTED: ("budget exhausted", "yellow"),
    StopReason.FAILED: ("failed", "red"),
}


def investigate(
    investigation: str | None = typer.Option(
        None, "--investigation", "-i", help="Investigation to run."
    ),
    until: Phase | None = typer.Option(
        None, "--until", help="Stop after this phase rather than running them all."
    ),
    max_cost: float | None = typer.Option(
        None,
        "--max-cost",
        help="Cost ceiling in USD. With --resume it includes what earlier runs spent.",
        callback=cost_ceiling,
    ),
    collector: list[str] | None = typer.Option(
        None,
        "--collector",
        "-c",
        help="Run only these collectors. Repeatable.",
    ),
    image_root: Path | None = typer.Option(
        None,
        "--image-root",
        help=(
            "Directory local image seeds are read from. Without it, no local "
            "image is read: an image seed becomes a filesystem read, and that "
            "boundary is the operator's to draw."
        ),
        exists=True,
        file_okay=False,
        readable=True,
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Report what the run would do without reaching outward.",
    ),
    agent: bool = typer.Option(
        False,
        "--agent",
        help="Let a model choose the steps instead of running the pipeline.",
    ),
    provider: AgentProvider | None = typer.Option(
        None,
        "--provider",
        help="With --agent: who plays the model. Default: OSINT_AI_PROVIDER.",
    ),
    depth: InvestigationDepth | None = typer.Option(
        None,
        "--depth",
        help="With --agent: use this depth's limits instead of the investigation's.",
    ),
    max_rounds: int | None = typer.Option(
        None, "--max-rounds", min=1, max=50, help="With --agent: rounds before it must stop."
    ),
    resume: str | None = typer.Option(
        None, "--resume", help="With --agent: continue this paused investigation."
    ),
    approve: list[str] | None = typer.Option(
        None, "--approve", help="With --resume: allow this lead to be looked up. Repeatable."
    ),
    reject: list[str] | None = typer.Option(
        None, "--reject", help="With --resume: turn this lead down. Repeatable."
    ),
) -> None:
    """Run an investigation, through the pipeline or with --agent."""
    if agent:
        _refuse_ignored(
            "does not apply with --agent",
            {
                "--until": until,
                "--collector": collector,
                "--image-root": image_root,
                "--dry-run": dry_run,
            },
        )
        if resume is None:
            _refuse_ignored("needs --resume", {"--approve": approve, "--reject": reject})
        if (resume is None) == (investigation is None):
            raise typer.BadParameter("--agent needs either --investigation or --resume")
        agent_cli.run(
            resume or investigation or "",
            AgentOptions(
                provider=provider, depth=depth, max_cost=max_cost, max_rounds=max_rounds
            ),
            resume=resume is not None,
            approve=approve or (),
            reject=reject or (),
        )
        return

    _refuse_ignored(
        "needs --agent",
        {
            "--provider": provider,
            "--depth": depth,
            "--max-rounds": max_rounds,
            "--resume": resume,
            "--approve": approve,
            "--reject": reject,
        },
    )
    if investigation is None:
        raise typer.BadParameter("Missing option '--investigation' / '-i'.")

    store = open_store()
    found = store.investigations.get(investigation)
    if found is None:
        console.print(f"[red]No investigation[/red] {investigation}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold cyan]Investigate[/bold cyan]  [dim]{investigation}[/dim]\n"
            f"[dim]{found.title} · depth {found.depth.value} · "
            f"from {found.status.value}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    if dry_run:
        _print_dry_run(found, max_cost, only=collector)
        return

    result = asyncio.run(
        _run(
            store,
            found,
            until=until,
            max_cost=max_cost,
            only=collector,
            image_root=image_root,
        )
    )
    store.save_investigation(found)

    _print_phases(result)
    if found.critiques and any(p.phase is Phase.ANALYSIS for p in result.phases):
        console.print("\n[bold]Critic[/bold]")
        print_critiques(console, found.critiques)
    _print_budget(result.budget)
    _print_summary(result)


def _refuse_ignored(why: str, options: dict[str, object]) -> None:
    """Stop on an option this kind of run would silently disregard."""
    for name, value in options.items():
        if value:
            raise typer.BadParameter(f"{name} {why}")


async def _run(
    store: SQLiteStore,
    investigation: Investigation,
    *,
    until: Phase | None,
    max_cost: float | None,
    only: list[str] | None = None,
    image_root: Path | None = None,
) -> RunResult:
    """Assemble the pipeline's dependencies and run it once."""
    engagement = store.engagements.get(investigation.engagement_id)
    if engagement is None:
        console.print(
            f"[red]No engagement[/red] {investigation.engagement_id} — "
            "an investigation cannot run outside its authorization record"
        )
        raise typer.Exit(code=1)

    settings = get_settings()
    ceiling = max_cost if max_cost is not None else settings.max_cost
    budget = BudgetEngine(
        limits_for(investigation.depth, max_cost=ceiling), prices=settings.prices()
    )

    # The service is handed the investigation it will move, so its transition
    # rules apply to the same object the orchestrator holds.
    investigations = InvestigationService(
        investigations={investigation.id: investigation}
    )

    try:
        collectors = build_collectors(
            investigation.depth, only=only, image_root=image_root
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    # One cache and one client for the whole run: several collectors routinely
    # reach the same page, and without sharing them each would pay for it.
    fetch_cache: CacheService[FetchResult] = CacheService()
    search_cache: CacheService[SearchResponse] = CacheService()

    async with SecureHttpClient(cache=fetch_cache, budget=budget) as http:
        context = OrchestratorContext(
            engagement=engagement,
            investigations=investigations,
            collectors=collectors,
            http=http,
            search=build_search_service(cache=search_cache, budget=budget),
            budget=budget,
        )
        # An analyst only when a model can actually run. Handing the
        # orchestrator one that is going to report "unavailable" on every call
        # would add a note to every run saying so, which is noise for the
        # majority of operators who never configure a model.
        ai = build_ai_service(budget=budget)
        has_ai = ai.has_provider

        return await InvestigationOrchestrator(
            context,
            analyst=EvidenceAnalyst(ai=ai) if has_ai else None,
            identity_analyst=IdentityAnalyst(ai=ai) if has_ai else None,
            timeline_analyst=TimelineAnalyst(ai=ai) if has_ai else None,
            planning_analyst=PlanningAnalyst(ai=ai) if has_ai else None,
            # Always constructed: its rule checks need no provider, and a
            # run that concluded things without reviewing them is what
            # §37 makes mandatory to avoid.
            critic=Critic(ai=ai if has_ai else None),
        ).run(investigation, until=until)


def _print_dry_run(
    investigation: Investigation,
    max_cost: float | None,
    *,
    only: list[str] | None = None,
) -> None:
    """Say what a run would do, without doing any of it."""
    settings = get_settings()
    ceiling = max_cost if max_cost is not None else settings.max_cost
    limits = limits_for(investigation.depth, max_cost=ceiling)

    table = Table(box=None)
    table.add_column("Phase", style="bold")
    table.add_column("Would run in state")

    for phase in PIPELINE:
        table.add_row(phase.value, STATE_BY_PHASE[phase].value)

    console.print(table)

    try:
        registry = build_collectors(investigation.depth, only=only)
    except ValueError as exc:
        console.print(f"\n[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        f"\n[dim]Collectors: {', '.join(registry.names()) or 'none'}[/dim]"
    )

    # What this run skips, not what the depth skips. With --collector narrowing
    # the roster further, reporting the depth's own list would name `document`
    # while quietly omitting the collectors the operator's own flag dropped.
    not_run = _not_running(investigation.depth, registry.names())
    if not_run:
        reason = (
            f"{investigation.depth.value} does not run"
            if only is None
            else "this run does not include"
        )
        console.print(f"[dim]{reason}: {', '.join(not_run)}[/dim]")

    console.print(
        f"\n[dim]Ceilings: {limits.max_searches} searches · "
        f"{limits.max_fetches} fetches · ${ceiling:.2f}[/dim]"
    )
    console.print(
        "\n[dim]Nothing was collected — this reports the plan, not a run.[/dim]"
    )


def _not_running(depth: InvestigationDepth, running: list[str]) -> list[str]:
    """Collectors this run will not use, whether dropped by depth or by flag.

    Both reasons produce the same absence in the result, so both have to be
    named — an operator reading a thin area needs to know nobody asked,
    regardless of which lever caused it.
    """
    active = set(running)
    return [name for name in COLLECTOR_FACTORIES if name not in active]


#: Notes that must survive truncation, matched by prefix.
#:
#: `not run:` — a source nobody asked and a source that found nothing are the
#: same shape in a report, and this note is the only thing separating them.
#:
#: `hop ` — which lead an expansion round actually followed. Without it the
#: run reports a count and the operator cannot tell where it went; §43's whole
#: point is that a deep run goes further, and "further" has to be legible.
#:
#: `deep:` — that this run followed weaker leads than the default. A relaxed
#: threshold the operator cannot see in the output is a silent one.
_PRIORITY_NOTES = ("not run:", "hop ", "deep:")

#: Detail lines shown per phase. A cap exists so one loud phase cannot push
#: the rest of the run off the screen.
_MAX_DETAIL_LINES = 3


def _detail_lines(phase: PhaseResult) -> list[str]:
    """The detail column for one phase, keeping what must not be dropped.

    Ordering, in decreasing consequence:

    1. Why the phase could not run, if it could not. Truncating that away to
       make room for notes would hide why the whole run is thin.
    2. Notes that record what was never asked. These are load-bearing: §24
       distinguishes "we did not look" from "there was nothing there", and
       only this line carries that distinction into the output.
    3. Everything else, until the cap.
    """
    skipped = [phase.skipped_reason] if phase.was_skipped else []

    priority = [
        note
        for note in phase.notes
        if note.startswith(_PRIORITY_NOTES)
    ]
    ordinary = [note for note in phase.notes if note not in priority]

    return (skipped + priority + ordinary)[:_MAX_DETAIL_LINES]


def _print_phases(result: RunResult) -> None:
    """Show what each phase did, including the ones that failed."""
    for note in result.notes:
        # Printed above the table, because it explains why the table is short.
        # A resumed run shows only the phases it ran, and without this that is
        # indistinguishable from a run that skipped them.
        console.print(f"[dim]{note}[/dim]")

    if not result.phases:
        console.print("[dim]No phase ran.[/dim]")
        return

    table = Table(box=None)
    table.add_column("Phase", style="bold")
    table.add_column("Result")
    table.add_column("Detail")

    for phase in result.phases:
        style = "red" if not phase.succeeded else "dim"
        table.add_row(
            phase.phase.value,
            f"[{style}]{phase.describe().split(': ', 1)[-1]}[/{style}]",
            # Notes quote claims and pages, and begin with labels in brackets.
            "\n".join(plain(line) for line in _detail_lines(phase)) or "—",
        )

    console.print(table)

    if result.failures:
        # A source going missing is otherwise indistinguishable from a source
        # having nothing to say.
        console.print(f"\n[red]{len(result.failures)} failure(s):[/red]")
        for failure in result.failures[:5]:
            console.print(f"  [red]{failure}[/red]")
        if len(result.failures) > 5:
            console.print(f"  [dim]… and {len(result.failures) - 5} more[/dim]")


def _print_budget(report: BudgetReport | None) -> None:
    """Show what the run consumed, against what it was allowed."""
    if report is None:
        return

    spent = [
        status
        for status in report.statuses
        if status.used and status.resource is not Resource.TIME
    ]
    if not spent and not report.cost:
        return

    parts = [f"{status.resource.value} {status.used:,.0f}" for status in spent]
    console.print(f"\n[dim]Spent: {' · '.join(parts) or 'nothing'}[/dim]")

    if report.max_cost is not None:
        console.print(
            f"[dim]Estimated cost ${report.cost:.2f} of ${report.max_cost:.2f}[/dim]"
        )


def _print_summary(result: RunResult) -> None:
    """Lead with why the run stopped, then say what that means."""
    label, style = _STOP_LABEL[result.stop_reason]

    console.print(
        f"\n[{style}]{label}[/{style}] "
        f"[dim]· {len(result.phases_run)} phase(s) run · "
        f"{result.evidence_count} evidence · "
        f"{result.entities_added} entities · "
        f"ended in {result.final_status.value}[/dim]"
    )

    if result.error:
        console.print(f"[red]{result.error}[/red]")

    if result.was_truncated:
        # The misreading this exists to prevent: treating a truncated run's
        # gaps as facts about the subject.
        console.print(
            "\n[yellow]This run stopped short of what it was asked to do.[/yellow] "
            "[dim]Its findings are real but incomplete — the gaps are gaps in "
            "the collection, not facts about the subject.[/dim]"
        )
        raise typer.Exit(code=2)

    if result.stop_reason is StopReason.FAILED:
        raise typer.Exit(code=1)

    if result.final_status is InvestigationStatus.COMPLETED:
        console.print(
            "\n[dim]Run `gaps`, `contradictions` and `timeline` against this "
            "investigation to read what it found.[/dim]"
        )
