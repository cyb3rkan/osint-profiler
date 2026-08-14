"""Showing an operator what the investigation does not know.

The hardest thing to convey in this output is that an unknown is a statement
about our collection and not about the subject. A line reading "employment:
nothing found" is one small step from being read as "unemployed", and a reader
who takes that step is drawing intelligence out of silence.

So the framing does the work: the section is titled by what the investigation
could not establish, unknowns say "nothing found" rather than naming an
absence, and the footer states the rule outright. The four kinds are kept
visually distinct for the same reason — a weak claim and an unverified one need
different responses, and a single "needs work" bucket would flatten them.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.gaps.model import Gap, GapKind, GapPriority, GapReport
from osint_profiler.core.graph.builder import build_graph

console = Console()

_KIND_LABEL = {
    GapKind.CONFLICTING: ("conflicting", "red"),
    GapKind.UNKNOWN: ("unknown", "yellow"),
    GapKind.WEAK: ("weak", "magenta"),
    GapKind.UNVERIFIED: ("unverified", "cyan"),
}

_PRIORITY_STYLE = {
    GapPriority.HIGH: "red",
    GapPriority.MEDIUM: "yellow",
    GapPriority.LOW: "dim",
}


def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to examine."
    ),
    kind: str | None = typer.Option(
        None,
        "--kind",
        "-k",
        help="Show only one kind: unknown, weak, conflicting, unverified.",
    ),
    high_only: bool = typer.Option(
        False, "--high-only", help="Show only gaps that most affect the picture."
    ),
) -> None:
    """Report what an investigation cannot currently support.

    Exits 2 when a high-priority gap is present, so a pipeline can refuse to
    ship a report whose picture has consequential holes in it. That is the
    ordinary state of a fresh investigation, not an error — a run that has
    only just collected will almost always exit 2 here.
    """
    report = _analyse(investigation)

    console.print(
        Panel(
            f"[bold cyan]Intelligence gaps[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    gaps = _filtered(report, kind=kind, high_only=high_only)

    if not gaps:
        if report.gaps:
            console.print("[dim]No gaps match that filter.[/dim]")
        else:
            console.print(
                "[green]Every expected area is covered and adequately "
                "supported.[/green]"
            )
    else:
        console.print(_table(gaps))

    _print_summary(report, shown=len(gaps))


def _analyse(investigation_id: str) -> GapReport:
    """Rebuild the investigation and derive its gaps.

    The contradiction engine runs first and its verdicts are handed over
    rather than re-derived, so the two commands can never disagree about what
    conflicts.
    """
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
    contradictions = ContradictionEngine().analyse(claims_from_graph(graph))

    return GapEngine().analyse(
        graph, evidence=evidence, contradictions=contradictions
    )


def _filtered(
    report: GapReport, *, kind: str | None, high_only: bool
) -> list[Gap]:
    """Apply the operator's filters, rejecting a kind nobody defined."""
    gaps = report.gaps

    if kind is not None:
        try:
            wanted = GapKind(kind.strip().lower())
        except ValueError:
            names = ", ".join(k.value for k in GapKind)
            console.print(f"[red]Unknown kind[/red] {kind!r}. Try one of: {names}")
            raise typer.Exit(code=1) from None
        gaps = [g for g in gaps if g.kind is wanted]

    if high_only:
        gaps = [g for g in gaps if g.priority is GapPriority.HIGH]

    return gaps


def _table(gaps: list[Gap]) -> Table:
    """Render gaps, most consequential first."""
    table = Table(box=None)
    table.add_column("Area", style="bold")
    table.add_column("Kind")
    table.add_column("Priority")
    table.add_column("What")
    table.add_column("Next step")

    for gap in gaps:
        label, style = _KIND_LABEL[gap.kind]
        detail = f"{gap.value} — {gap.detail}" if gap.value else gap.detail

        table.add_row(
            gap.area.replace("_", " "),
            f"[{style}]{label}[/{style}]",
            f"[{_PRIORITY_STYLE[gap.priority]}]{gap.priority.value}[/"
            f"{_PRIORITY_STYLE[gap.priority]}]",
            detail,
            gap.suggestion or "[dim]—[/dim]",
        )

    return table


def _print_summary(report: GapReport, *, shown: int) -> None:
    """Count each kind, then restate what an unknown does and does not mean."""
    console.print(
        f"\n[dim]{shown} of {len(report)} gap(s) shown · "
        f"{len(report.unknown)} unknown · "
        f"{len(report.weak)} weak · "
        f"{len(report.conflicting)} conflicting · "
        f"{len(report.unverified)} unverified[/dim]"
    )

    if report.covered_areas or report.unknown:
        console.print(
            f"[dim]Area coverage {report.coverage:.0%} "
            f"({len(report.covered_areas)} area(s) adequately supported)[/dim]"
        )

    if report.unknown:
        console.print(
            "\n[dim]An unknown says nothing was found, which is a fact about "
            "this investigation and not about the subject. Absence of evidence "
            "is not evidence of absence.[/dim]"
        )

    if report.high_priority:
        # A non-zero exit lets a pipeline hold a report whose picture has
        # consequential holes in it.
        raise typer.Exit(code=2)
