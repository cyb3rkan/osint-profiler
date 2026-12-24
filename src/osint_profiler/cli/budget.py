"""Showing what an investigation may spend, and what it has.

Two things this output must not do. It must not let a $0.00 total read as
"this run was cheap" when the truth is that nobody configured a price — those
are different facts and they look identical in a number. And it must not show
usage without its ceiling, because a bare count of 43 searches tells an
operator nothing about whether the run is about to stop.

So every row carries its limit, unpriced runs say so explicitly, and refusals
are surfaced rather than left implicit in a short result list.
"""

from __future__ import annotations

import typer
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import cost_ceiling, make_console, open_store
from osint_profiler.config import get_settings
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetReport, Resource, ResourceStatus
from osint_profiler.core.budget.profiles import DEPTH_LIMITS, describe, limits_for
from osint_profiler.core.models import InvestigationDepth

console = make_console()

app = typer.Typer(
    help="Inspect and plan investigation spending limits.",
    no_args_is_help=True,
)

#: How each resource is titled in the table.
_ROW_LABEL = {
    Resource.SEARCH: "Search requests",
    Resource.FETCH: "Pages fetched",
    Resource.AI_TOKENS: "AI tokens",
    Resource.IMAGES: "Images analyzed",
    Resource.EXPANSIONS: "Graph expansions",
    Resource.TIME: "Elapsed",
}

#: Fraction of a ceiling at which the row is worth an operator's eye.
_WARN_AT = 0.8


@app.command("show")
def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to report on."
    ),
    max_cost: float | None = typer.Option(
        None,
        "--max-cost",
        help="Cost ceiling in USD to plan against.",
        callback=cost_ceiling,
    ),
) -> None:
    """Show an investigation's budget and what it has consumed.

    Consumption is not yet persisted between commands, so this reports the
    ceilings the investigation runs under and a spend of zero. It becomes a
    live report once the orchestrator drives a run end to end.
    """
    store = open_store()
    found = store.investigations.get(investigation)
    if found is None:
        console.print(f"[red]No investigation[/red] {investigation}")
        raise typer.Exit(code=1)

    settings = get_settings()
    ceiling = max_cost if max_cost is not None else settings.max_cost
    engine = BudgetEngine(
        limits_for(found.depth, max_cost=ceiling), prices=settings.prices()
    )

    console.print(
        Panel(
            f"[bold cyan]Budget[/bold cyan]  [dim]{investigation}[/dim]\n"
            f"[dim]depth {found.depth.value}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )
    _print_report(engine.report())


@app.command("plan")
def plan(
    depth: InvestigationDepth = typer.Option(
        InvestigationDepth.STANDARD, "--depth", "-d", help="Depth to describe."
    ),
    max_cost: float | None = typer.Option(
        None, "--max-cost", help="Cost ceiling in USD.", callback=cost_ceiling
    ),
) -> None:
    """Show the ceilings a depth runs under, before starting anything.

    Answers "what will this actually do?" ahead of a run rather than after
    one, which is the only point at which the answer can change a decision.
    """
    console.print(
        Panel(
            f"[bold cyan]Budget plan[/bold cyan]  [dim]{depth.value}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    for line in describe(depth):
        console.print(f"  {line}")

    settings = get_settings()
    ceiling = max_cost if max_cost is not None else settings.max_cost
    console.print(f"  max cost      ${ceiling:.2f}")

    if not settings.prices().are_configured:
        console.print(
            "\n[yellow]No provider prices are configured.[/yellow] [dim]Estimated "
            "cost will read as $0.00 regardless of what providers charge. Set "
            "OSINT_PRICE_PER_SEARCH and friends to get real figures.[/dim]"
        )

    if depth is InvestigationDepth.DEEP:
        console.print(
            "\n[dim]DEEP is bounded, not unlimited: adaptive expansion still "
            "stops at these ceilings.[/dim]"
        )


@app.command("depths")
def depths() -> None:
    """Compare the ceilings of every depth side by side."""
    table = Table(box=None)
    table.add_column("Resource", style="bold")
    for level in DEPTH_LIMITS:
        table.add_column(level.value, justify="right")

    # Read from the limits directly rather than by re-parsing `describe`'s
    # prose: a table built by splitting formatted strings breaks the moment
    # anyone rewords a label.
    rows: list[tuple[str, list[str | None]]] = [
        ("searches", [_int_of(level, "max_searches") for level in DEPTH_LIMITS]),
        ("fetches", [_int_of(level, "max_fetches") for level in DEPTH_LIMITS]),
        ("AI tokens", [_int_of(level, "max_ai_tokens") for level in DEPTH_LIMITS]),
        ("images", [_int_of(level, "max_images") for level in DEPTH_LIMITS]),
        ("expansions", [_int_of(level, "max_expansions") for level in DEPTH_LIMITS]),
        ("time", [_time_of(level) for level in DEPTH_LIMITS]),
        ("max depth", [_int_of(level, "max_depth") for level in DEPTH_LIMITS]),
    ]

    for label, values in rows:
        table.add_row(label, *[value or "unlimited" for value in values])

    console.print(table)
    console.print(
        "\n[dim]Cost is not shown per depth: the monetary ceiling is the "
        "operator's to set with --max-cost, and it applies at any depth.[/dim]"
    )


def _int_of(depth: InvestigationDepth, field: str) -> str | None:
    """One integer ceiling from a depth's limits, formatted for the table."""
    value: int | None = getattr(DEPTH_LIMITS[depth], field)
    return None if value is None else f"{value:,}"


def _time_of(depth: InvestigationDepth) -> str | None:
    value = DEPTH_LIMITS[depth].max_seconds
    if value is None:
        return None
    return f"{value / 60:g} min" if value >= 60 else f"{value:g}s"


def _print_report(report: BudgetReport) -> None:
    """Render usage against ceilings, then the money."""
    table = Table(box=None)
    table.add_column("Resource", style="bold")
    table.add_column("Used", justify="right")
    table.add_column("Limit", justify="right")
    table.add_column("", justify="right")

    for status in report.statuses:
        table.add_row(
            _ROW_LABEL[status.resource],
            _used(status),
            _limit(status),
            _bar(status),
        )

    console.print(table)

    if report.max_cost is not None:
        console.print(
            f"\n[bold]Estimated cost[/bold]  "
            f"${report.cost:.2f} / ${report.max_cost:.2f}"
        )
    else:
        console.print(f"\n[bold]Estimated cost[/bold]  ${report.cost:.2f}")

    if report.unpriced:
        # Without this a zero total reads as a cheap run rather than an
        # unpriced one, and those are different facts.
        console.print(
            "[yellow]No provider prices are configured[/yellow] [dim]— this "
            "total reflects what was priced, not what was charged.[/dim]"
        )

    if report.refusals:
        console.print(
            f"\n[yellow]{report.refusals} request(s) refused by the budget."
            "[/yellow] [dim]This run is truncated, not exhaustive.[/dim]"
        )

    if report.is_exhausted:
        hit = ", ".join(_ROW_LABEL[s.resource] for s in report.exhausted) or "cost"
        console.print(f"\n[red]Budget exhausted:[/red] {hit}")
        raise typer.Exit(code=2)


def _used(status: ResourceStatus) -> str:
    if status.resource is Resource.TIME:
        return f"{status.used:.0f}s"
    return f"{status.used:,.0f}"


def _limit(status: ResourceStatus) -> str:
    if status.limit is None:
        return "[dim]unlimited[/dim]"
    if status.is_forbidden:
        # A ceiling of zero is a choice, not a shortage. Rendering it as "0"
        # next to a usage of 0 reads as a resource about to run out.
        return "[dim]not permitted[/dim]"
    if status.resource is Resource.TIME:
        return f"{status.limit:.0f}s"
    return f"{status.limit:,.0f}"


def _bar(status: ResourceStatus) -> str:
    """A short visual for how much of the ceiling is gone."""
    fraction = status.fraction
    if fraction is None or status.is_forbidden:
        return ""

    filled = round(fraction * 10)
    style = "red" if fraction >= 1.0 else "yellow" if fraction >= _WARN_AT else "green"
    return f"[{style}]{'█' * filled}{'░' * (10 - filled)}[/{style}] {fraction:.0%}"
