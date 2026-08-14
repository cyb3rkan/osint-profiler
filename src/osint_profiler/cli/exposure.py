"""Showing what one run found to be publicly findable (§45).

The hard thing in this output is stopping a number from being read as a
verdict about a person. "Exposure 0.73" invites two wrong readings: that the
subject is 73% attackable, and that a low number would mean they are safe.

So the framing does the work. The score is stated with the count of dimensions
it rests on, an incomplete picture says so on the same line rather than in a
footnote, and the caveat is printed every time — not as a disclaimer nobody
reads, but because the sentence is the difference between a self-assessment
and a target assessment.

Unexamined dimensions get their own section for the same reason gaps do: a
dimension nothing looked at, shown as a blank row beside scored ones, reads as
a zero. It is not one.

Implications (§46) print behind a flag rather than by default. Not because
they are dangerous to show — the whole module is built so they are not — but
because they are long-form prose about the reader's own life, and an operator
checking a score does not want a page of advice every time. The flag makes
reading them a choice; the caveat travels with them either way.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.exposure import (
    ExposureReport,
    ImplicationReport,
    Level,
    derive_implications,
    score_exposure,
)
from osint_profiler.core.graph.builder import build_graph

console = Console()

_LEVEL_STYLE: dict[Level, str] = {
    Level.NONE: "dim",
    Level.LIMITED: "green",
    Level.MODERATE: "yellow",
    Level.BROAD: "red",
}


def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to examine."
    ),
    evidence: bool = typer.Option(
        False, "--evidence", help="Show the evidence behind each dimension."
    ),
    implications: bool = typer.Option(
        False,
        "--implications",
        help="Explain what the findings mean for the subject.",
    ),
) -> None:
    """Report how much of the subject is findable from public sources."""
    report = _score(investigation)

    console.print(
        Panel(
            f"[bold cyan]Exposure[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    if report.scored:
        console.print(_table(report, show_evidence=evidence))
    else:
        console.print(
            "[dim]Nothing was found to score. This run collected too little "
            "to say anything about what is public.[/dim]"
        )

    _print_unexamined(report)
    _print_summary(report)

    if implications:
        _print_implications(derive_implications(report))


def _score(investigation_id: str) -> ExposureReport:
    """Rebuild the investigation and score what it made findable."""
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

    return score_exposure(graph, evidence_count=len(evidence))


def _table(report: ExposureReport, *, show_evidence: bool) -> Table:
    """One row per scored dimension."""
    table = Table(box=None)
    table.add_column("Dimension", style="bold")
    table.add_column("Level")
    table.add_column("What was found")
    if show_evidence:
        table.add_column("Evidence")

    for item in sorted(report.scored, key=lambda d: -d.score):
        style = _LEVEL_STYLE[item.level]
        row = [
            item.dimension.value,
            f"[{style}]{item.level.value}[/{style}]",
            item.finding,
        ]
        if show_evidence:
            row.append(f"{len(item.evidence_ids)} record(s)")
        table.add_row(*row)

    return table


def _print_unexamined(report: ExposureReport) -> None:
    """Name what this run could not speak to.

    Separated from the scored rows deliberately: an unexamined dimension
    shown as a zero would tell someone their employer is not discoverable
    when nothing ever went looking for it.
    """
    if not report.unexamined:
        return

    names = ", ".join(dimension.value for dimension in report.unexamined)
    console.print(
        f"\n[dim]Not examined: {names}. "
        "This run found nothing to score them from — which is a fact about "
        "the run, not about what is public.[/dim]"
    )


def _print_summary(report: ExposureReport) -> None:
    """The score, and the sentence that keeps it honest."""
    style = _LEVEL_STYLE[report.level]

    console.print(
        f"\n[{style}]{report.level.value}[/{style}] "
        f"({report.score:.2f}) from {len(report.scored)} of "
        f"{len(report.scored) + len(report.unexamined)} dimension(s) "
        f"· {report.evidence_count} evidence record(s)"
    )

    if not report.is_conclusive:
        console.print(
            "[yellow]Too little was examined to read this as a full "
            "picture.[/yellow]"
        )

    console.print(f"\n[dim]{report.caveat()}[/dim]")


def _print_implications(report: ImplicationReport) -> None:
    """What the findings mean for the subject, and what they can do (§46).

    Consequence and guidance are printed together, never apart. A consequence
    alone is a statement about someone's exposure with nothing to do about it,
    which is the shape of a warning rather than an assessment — and the
    guidance is most of what makes this section worth printing at all.

    Combinations are marked because they are usually the part the subject has
    not considered: each fact looked harmless until it was read beside the
    others.
    """
    console.print(
        f"\n[bold cyan]What this means[/bold cyan] [dim]· "
        f"{report.describe()}[/dim]"
    )

    if not report.implications:
        console.print(
            "\n[dim]Nothing found in this run carries an implication worth "
            "stating.[/dim]"
        )
        return

    for item in report.implications:
        marker = " [dim](these link together)[/dim]" if item.is_combination else ""
        console.print(f"\n[bold]{item.kind.value}[/bold]{marker}")
        console.print(f"  {item.consequence}.")
        console.print(f"  [green]→[/green] {item.guidance}")
        console.print(
            f"  [dim]from {', '.join(d.value for d in item.dimensions)} "
            f"· {len(item.evidence_ids)} record(s)[/dim]"
        )

    console.print(f"\n[dim]{report.caveat()}[/dim]")
