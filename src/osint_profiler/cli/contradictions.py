"""Showing what disagrees in an investigation, and what only looks like it.

The output is organized around the distinction the engine exists to make.
Contradictions and unresolved questions come first because they need an
operator; successions and coexistences follow, quietly, because their presence
is reassurance rather than a finding.

Every explanation is labelled as an inference. That label is not decoration:
"probably a relocation" is the engine reasoning over observations, and an
operator who mistakes it for something the evidence established would be
acting on a guess.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.contradiction.model import (
    Conflict,
    ConflictKind,
    ContradictionReport,
    Severity,
)
from osint_profiler.core.graph.builder import build_graph

console = Console()

_SEVERITY_STYLE = {
    Severity.HIGH: "red",
    Severity.MEDIUM: "yellow",
    Severity.LOW: "cyan",
    Severity.INFORMATIONAL: "dim",
}

_KIND_LABEL = {
    ConflictKind.CONTRADICTION: ("contradiction", "red"),
    ConflictKind.UNRESOLVED: ("unresolved", "yellow"),
    ConflictKind.SUCCESSION: ("change over time", "green"),
    ConflictKind.COEXISTENCE: ("both true at once", "dim"),
}


def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to check."
    ),
    all_findings: bool = typer.Option(
        False,
        "--all",
        help="Include changes over time and values that coexist.",
    ),
) -> None:
    """Report what disagrees in an investigation."""
    report = _analyse(investigation)

    console.print(
        Panel(
            f"[bold cyan]Contradictions[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    attention = report.needs_attention
    if attention:
        console.print(_table("Needs attention", attention))
    else:
        console.print(
            "[green]Nothing in this investigation genuinely competes.[/green]"
        )

    if all_findings:
        explained = report.successions + report.coexistences
        if explained:
            console.print(_table("\nExplained, no action needed", explained))

    _print_summary(report, showing_all=all_findings)


def _analyse(investigation_id: str) -> ContradictionReport:
    """Rebuild the graph and run the engine over the claims it makes."""
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    graph = build_graph(
        investigation,
        evidence=store.evidence.list(investigation_id),
        entities=store.entities.list(investigation_id),
        relations=store.relations.list(investigation_id),
    )
    return ContradictionEngine().analyse(claims_from_graph(graph))


def _table(title: str, conflicts: list[Conflict]) -> Table:
    """Render conflicts, worst first."""
    table = Table(title=title, box=None)
    table.add_column("Attribute", style="bold")
    table.add_column("Kind")
    table.add_column("Claims")
    table.add_column("Reading")

    for conflict in sorted(conflicts, key=_worst_first):
        label, style = _KIND_LABEL[conflict.kind]
        severity_style = _SEVERITY_STYLE[conflict.severity]

        table.add_row(
            conflict.display_attribute,
            f"[{style}]{label}[/{style}]",
            f"{conflict.left.describe()}\n{conflict.right.describe()}",
            f"[{severity_style}]{conflict.explanation}[/{severity_style}]",
        )

    return table


def _worst_first(conflict: Conflict) -> tuple[int, int]:
    """Sort contradictions above unresolved, and severe above mild."""
    kind_rank = {
        ConflictKind.CONTRADICTION: 0,
        ConflictKind.UNRESOLVED: 1,
        ConflictKind.SUCCESSION: 2,
        ConflictKind.COEXISTENCE: 3,
    }
    severity_rank = {
        Severity.HIGH: 0,
        Severity.MEDIUM: 1,
        Severity.LOW: 2,
        Severity.INFORMATIONAL: 3,
    }
    return (kind_rank[conflict.kind], severity_rank[conflict.severity])


def _print_summary(report: ContradictionReport, *, showing_all: bool) -> None:
    """Say what was found, and remind the reader what the readings are."""
    console.print(
        f"\n[dim]{len(report.contradictions)} contradiction(s) · "
        f"{len(report.unresolved)} unresolved · "
        f"{len(report.successions)} change(s) over time · "
        f"{len(report.coexistences)} value(s) that coexist[/dim]"
    )

    if not showing_all and (report.successions or report.coexistences):
        hidden = len(report.successions) + len(report.coexistences)
        console.print(
            f"[dim]{hidden} disagreement(s) explained by time or by attributes "
            "that hold several values. Use --all to see them.[/dim]"
        )

    if report.conflicts:
        console.print(
            "\n[dim]Every reading above is an inference over the evidence, not "
            "something the evidence states. A change over time is the engine's "
            "reading of two dated claims, not a fact any source reported.[/dim]"
        )

    if report.needs_attention:
        # A non-zero exit lets a pipeline hold a report whose underlying
        # intelligence has open questions in it.
        raise typer.Exit(code=2)
