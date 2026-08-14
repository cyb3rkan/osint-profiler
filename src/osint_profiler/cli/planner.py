"""Showing an operator what to do next, in the order worth doing it.

The blocked half of this output is the part that changes what an operator
does. A plan that lists only what the investigation can currently do reads as
complete, and the operator never learns that one more seed would open four
lines of enquiry that are more valuable than everything on the list.

So blocked actions are shown with their remedy, and an investigation that has
work worth doing but nothing to start it with says so outright rather than
returning a short list that looks like progress.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.config import get_settings
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.profiles import limits_for
from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.models import Investigation, SeedType
from osint_profiler.core.planner.engine import InvestigationPlanner
from osint_profiler.core.planner.model import ActionKind, Blocker, Plan, RankedAction

console = Console()

app = typer.Typer(
    help="Decide what an investigation should do next.",
    no_args_is_help=True,
)

_KIND_STYLE = {
    ActionKind.RESOLVE: ("resolve", "red"),
    ActionKind.DISCOVER: ("discover", "cyan"),
    ActionKind.VERIFY: ("verify", "yellow"),
    ActionKind.EXPAND: ("expand", "green"),
}

#: How each blocker reads in a report. The enum values are storage keys; an
#: operator should not have to translate "no_starting_point".
_BLOCKER_LABEL = {
    Blocker.NO_STARTING_POINT: "nothing to start from",
    Blocker.NO_CAPABILITY: "no collector for it",
    Blocker.BUDGET: "budget will not cover it",
    Blocker.OUT_OF_SCOPE: "outside the engagement",
}


@app.command("next")
def next_actions(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to plan for."
    ),
    limit: int = typer.Option(
        5, "--limit", "-n", help="How many actions to show."
    ),
    show_all: bool = typer.Option(
        False, "--all", help="Show every action, including low-priority ones."
    ),
    explain: str | None = typer.Option(
        None, "--explain", help="Show the full arithmetic for one area."
    ),
) -> None:
    """Show what this investigation should do next."""
    plan = _build(investigation)

    console.print(
        Panel(
            f"[bold cyan]Next actions[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    if explain is not None:
        _explain(plan, explain)
        return

    actionable = plan.next_actions
    shown = actionable if show_all else actionable[:limit]

    if shown:
        console.print(_table("Do these next", shown))
    elif plan.is_complete:
        console.print(
            "[green]Nothing left worth doing — every expected area is "
            "covered and adequately supported.[/green]"
        )

    if plan.blocked:
        console.print(_table("\nWorth doing, but blocked", plan.blocked, blocked=True))

    _print_summary(plan, shown=len(shown))


def _build(investigation_id: str) -> Plan:
    """Rebuild the investigation and plan its next actions."""
    store = open_store()
    found = store.investigations.get(investigation_id)
    if found is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    evidence = store.evidence.list(investigation_id)
    graph = build_graph(
        found,
        evidence=evidence,
        entities=store.entities.list(investigation_id),
        relations=store.relations.list(investigation_id),
    )

    contradictions = ContradictionEngine().analyse(claims_from_graph(graph))
    gaps = GapEngine().analyse(graph, evidence=evidence, contradictions=contradictions)

    settings = get_settings()
    budget = BudgetEngine(
        limits_for(found.depth, max_cost=settings.max_cost), prices=settings.prices()
    )

    return InvestigationPlanner(budget=budget).plan(
        gaps, graph=graph, subject=_subject(found)
    )


def _subject(investigation: Investigation) -> str:
    """The subject's name, for building searches aimed at gaps.

    Read from the seeds rather than the investigation title: a title is
    whatever the operator called the case, and searching for it would be
    worse than not searching at all.
    """
    names = [
        seed.value
        for seed in investigation.seeds
        if seed.seed_type is SeedType.FULL_NAME
    ]
    return names[0] if names else ""


def _table(
    title: str, items: list[RankedAction], *, blocked: bool = False
) -> Table:
    """Render ranked actions, most valuable first."""
    table = Table(title=title, box=None, title_justify="left")
    table.add_column("Priority", justify="right", style="bold")
    table.add_column("Kind")
    table.add_column("What to do")
    table.add_column("Remedy" if blocked else "Why")

    for item in items:
        label, style = _KIND_STYLE[item.action.kind]
        last = (
            item.action.remedy
            if blocked and item.action.remedy
            else item.rationale
        )
        table.add_row(
            f"{item.priority:.2f}",
            f"[{style}]{label}[/{style}]",
            item.action.objective,
            last,
        )

    return table


def _explain(plan: Plan, area: str) -> None:
    """Show every term behind an area's ranking.

    An area can carry several actions — a gap to search and known nodes to
    work outward from are both "identity" work. Showing only the first would
    quietly hide the rest, and an operator asking why an area ranks where it
    does needs all of it.
    """
    wanted = area.strip().lower().replace(" ", "_")
    matches = [item for item in plan.actions if item.action.area.lower() == wanted]

    if not matches:
        known = sorted({item.action.area for item in plan.actions})
        console.print(
            f"[red]No planned action for[/red] {area}. "
            f"Known areas: {', '.join(known) or 'none'}"
        )
        raise typer.Exit(code=1)

    for index, match in enumerate(matches):
        if index:
            console.print()
        for line in match.describe():
            console.print(line)
        _print_leads(match)

    if len(matches) > 1:
        console.print(
            f"\n[dim]{len(matches)} actions serve this area.[/dim]"
        )


def _print_leads(match: RankedAction) -> None:
    """List the concrete work one action would run."""
    if not match.action.leads:
        return

    console.print("\n[dim]Would run:[/dim]")
    for lead in match.action.leads[:5]:
        console.print(f"  [dim]{lead.describe()}[/dim]")
    if len(match.action.leads) > 5:
        console.print(f"  [dim]… and {len(match.action.leads) - 5} more[/dim]")


def _print_summary(plan: Plan, *, shown: int) -> None:
    """Count what the plan holds, then say what is stopping the rest."""
    console.print(
        f"\n[dim]{shown} of {len(plan.next_actions)} action(s) shown · "
        f"{len(plan.blocked)} blocked · "
        f"{len(plan.settled_areas)} area(s) already settled[/dim]"
    )

    counts = plan.blockers()
    if counts:
        breakdown = ", ".join(
            f"{count} {_BLOCKER_LABEL[blocker]}" for blocker, count in counts.items()
        )
        console.print(f"[dim]Blocked: {breakdown}[/dim]")

    if plan.is_stuck:
        # An investigation waiting on an operator is a different state from
        # one that is finished, and the results alone cannot tell them apart.
        console.print(
            "\n[yellow]This investigation has work worth doing and nothing to "
            "start it with.[/yellow] [dim]The remedies above say what would "
            "unstick it.[/dim]"
        )
        raise typer.Exit(code=2)
