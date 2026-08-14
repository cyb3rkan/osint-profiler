"""Reading an investigation's timeline from the console.

The output has one job beyond listing dates: making clear which of them mean
anything. An entry dated from when a page was fetched sits next to one dated
from a registration record, and they look identical unless the difference is
shown. So the basis is printed for every row, and entries that only know when
we looked are dimmed rather than presented as history.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.timeline.model import TimeBasis, Timeline
from osint_profiler.core.timeline.service import TimelineBuilder

console = Console()

#: How each basis is presented. Collection time is dimmed on purpose: it is
#: the one that looks like history and is not.
_BASIS_STYLE = {
    TimeBasis.OBSERVED: ("observed", "green"),
    TimeBasis.VALID_FROM: ("valid from", "green"),
    TimeBasis.VALID_TO: ("valid to", "green"),
    TimeBasis.COLLECTED: ("collected", "yellow"),
}


def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to plot."
    ),
    year: int | None = typer.Option(
        None, "--year", "-y", help="Show only this year."
    ),
    reliable_only: bool = typer.Option(
        False,
        "--reliable-only",
        help="Hide entries dated only from when the evidence was collected.",
    ),
) -> None:
    """Show an investigation's timeline."""
    timeline = _build(investigation)

    entries = timeline.reliable if reliable_only else timeline.entries
    if year is not None:
        entries = [e for e in entries if e.when.year == year]

    console.print(
        Panel(
            f"[bold cyan]Timeline[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    if not entries:
        console.print("[dim]Nothing dated to show.[/dim]")
        _print_undated(timeline)
        return

    table = Table(box=None)
    table.add_column("When", style="bold")
    table.add_column("Basis")
    table.add_column("Category")
    table.add_column("What")

    for entry in entries:
        label, style = _BASIS_STYLE[entry.point.basis]
        when = entry.point.describe()
        if entry.until is not None:
            when = f"{when} – {entry.until.describe()}"

        row_style = "" if entry.is_reliable else "dim"
        table.add_row(
            when,
            f"[{style}]{label}[/{style}]",
            entry.category,
            entry.label,
            style=row_style,
        )

    console.print(table)
    _print_summary(timeline, shown=len(entries))
    _print_undated(timeline)


def _build(investigation_id: str) -> Timeline:
    """Rebuild the graph and evidence, then derive the timeline."""
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    evidence = store.evidence.list(investigation_id)
    graph = build_graph(
        investigation,
        evidence=evidence,
        entities=store.entities.list(investigation_id),
        relations=store.relations.list(investigation_id),
    )
    return TimelineBuilder().from_graph(graph, evidence)


def _print_summary(timeline: Timeline, *, shown: int) -> None:
    """Say what the timeline covers, and how much of it is worth trusting."""
    reliable = len(timeline.reliable)
    total = len(timeline)

    console.print(
        f"\n[dim]{shown} of {total} dated entries · "
        f"{reliable} dated from a source rather than from collection[/dim]"
    )

    span = timeline.span_days
    if span is not None:
        console.print(f"[dim]Reliable entries span {span} days[/dim]")

    if reliable < total:
        console.print(
            f"\n[yellow]{total - reliable} entry(s) are dated only from when "
            "the evidence was collected.[/yellow] [dim]That says when we "
            "looked, not when anything was true.[/dim]"
        )


def _print_undated(timeline: Timeline) -> None:
    """List what could not be placed, rather than omitting it."""
    if not timeline.undated:
        return

    console.print(
        f"\n[bold]{len(timeline.undated)} finding(s) could not be placed[/bold]"
    )
    for label in timeline.undated[:10]:
        console.print(f"  [dim]{label}[/dim]")
    if len(timeline.undated) > 10:
        console.print(f"  [dim]… and {len(timeline.undated) - 10} more[/dim]")
