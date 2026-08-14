"""The whole investigation on one screen (§47).

Everything on this screen is a number, and a number on a dashboard gets read as
a verdict. That is the problem this renderer exists to solve, and it shows up
in three specific places:

**A low count reads as reassurance.** Two conflicts, three gaps and a modest
exposure score look like a clean bill of health. They are equally the shape of
a run that barely collected anything. So the caveat prints every time, and a
thin run says so in yellow before the reader has finished the first panel.

**An identity number makes everything else look settled.** The subject's
confidence sits above the other panels because they are all *about* whoever it
resolved to — a wrong resolution makes every panel below it wrong at once
(§20). It is printed with the lifecycle state that produced it, so "0.90" can
never be read without "the gate never opened" beside it.

**A silent source looks like an empty one.** A collector that never ran leaves
the same absence in every count as one that ran and found nothing, so the two
are separated by name rather than left to the totals.

The layout is plain sections rather than boxes-within-boxes. §47's sketch draws
rules under headings, and that is worth copying: an operator scanning for one
number finds it faster in a flat list than in nested panels, and panels that
nest tend to grow until the screen is mostly border.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.collectors.factory import build_registry
from osint_profiler.core.exposure.model import Level
from osint_profiler.core.models import InvestigationStatus
from osint_profiler.core.reporting import Dashboard, build_dashboard

console = Console()

#: How each lifecycle state reads. Terminal states that are not COMPLETED are
#: coloured as such: an investigation that stopped at INSUFFICIENT_SEED has a
#: dashboard full of zeroes, and the state is the only thing explaining them.
_STATUS_STYLE: dict[InvestigationStatus, str] = {
    InvestigationStatus.COMPLETED: "green",
    InvestigationStatus.FAILED: "red",
    InvestigationStatus.CANCELLED: "red",
    InvestigationStatus.INSUFFICIENT_SEED: "yellow",
    InvestigationStatus.AMBIGUOUS_IDENTITY: "yellow",
    InvestigationStatus.BUDGET_EXHAUSTED: "yellow",
    InvestigationStatus.PAUSED: "yellow",
}

_LEVEL_STYLE: dict[Level, str] = {
    Level.NONE: "dim",
    Level.LIMITED: "green",
    Level.MODERATE: "yellow",
    Level.BROAD: "red",
}


def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to summarise."
    ),
) -> None:
    """Show everything one investigation knows, on one screen."""
    view = _assemble(investigation)

    _print_header(view)
    _print_identity(view)
    _print_evidence(view)
    _print_graph(view)
    _print_findings(view)
    _print_exposure(view)
    _print_footer(view)


def _assemble(investigation_id: str) -> Dashboard:
    """Load the investigation and gather what it can say about itself."""
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    # The roster this investigation's depth would have run. Without it nothing
    # can be called silent — an absence would be indistinguishable from a
    # source that was never in play.
    known = build_registry(investigation.depth).names()

    return build_dashboard(
        investigation,
        evidence=store.evidence.list(investigation_id),
        entities=store.entities.list(investigation_id),
        relations=store.relations.list(investigation_id),
        known_collectors=known,
    )


def _section(title: str) -> None:
    """A heading and a rule, as §47's sketch draws them."""
    console.print(f"\n[bold]{title}[/bold]")
    console.print("[dim]" + "━" * 44 + "[/dim]")


def _print_header(view: Dashboard) -> None:
    """Identify the run, and say up front whether it finished."""
    investigation = view.investigation
    style = _STATUS_STYLE.get(investigation.status, "cyan")

    console.print(
        Panel(
            f"[bold cyan]{investigation.title}[/bold cyan]\n"
            f"[dim]{investigation.id}[/dim]\n\n"
            f"Depth   [bold]{investigation.depth.value}[/bold]\n"
            f"Status  [{style}]{investigation.status.value}[/{style}]",
            title="[bold]OSINT PROFILER[/bold]",
            border_style="cyan",
            padding=(1, 2),
        )
    )


def _print_identity(view: Dashboard) -> None:
    """Who the investigation is about, and how firmly it knows.

    First because everything below is about whoever this resolved to. An
    ambiguous identity is stated as a warning rather than a count, since a
    dashboard built over two people mixed together is worse than no dashboard
    at all (§20).
    """
    _section("Identity")

    identity = view.identity

    if not identity.is_resolved:
        console.print(
            "[yellow]No subject resolved.[/yellow] [dim]Nothing below is "
            "attributed to a person — these are observations in search of "
            "one.[/dim]"
        )
        return

    confirmed = (
        "[green]confirmed[/green]"
        if identity.is_confirmed
        else "[yellow]not confirmed[/yellow]"
    )
    console.print(
        f"Confidence   [bold]{identity.confidence:.2f}[/bold]  {confirmed} "
        f"[dim]· from {view.investigation.status.value}[/dim]"
    )

    if identity.is_ambiguous:
        # Louder than a count: a dashboard whose panels blend two people is
        # the critical quality failure §20 names, and averaging would hide it.
        console.print(
            f"[red]{identity.candidates} candidate people in the graph.[/red] "
            "[dim]Findings below may belong to more than one of them.[/dim]"
        )


def _print_evidence(view: Dashboard) -> None:
    """What was observed, split by how firmly it is held."""
    _section("Evidence")

    breakdown = view.evidence

    if not breakdown.total:
        console.print("[dim]Nothing collected.[/dim]")
        return

    table = Table(box=None, show_header=False)
    table.add_column("", style="bold")
    table.add_column("", justify="right")

    table.add_row("Total", f"{breakdown.total}")
    table.add_row("[green]Verified[/green]", f"{breakdown.verified}")
    table.add_row("Unverified", f"{breakdown.unverified}")
    if breakdown.conflicting:
        table.add_row("[red]Conflicting[/red]", f"{breakdown.conflicting}")
    if breakdown.weak:
        table.add_row("[magenta]Weak[/magenta]", f"{breakdown.weak}")

    console.print(table)
    console.print(
        f"[dim]{breakdown.verified_fraction:.0%} corroborated by something "
        "independent[/dim]"
    )

    if view.silent_collectors:
        # A source nobody heard from is not a source that found nothing.
        console.print(
            f"[dim]Silent sources: {', '.join(view.silent_collectors)} — "
            "these produced nothing, which is a fact about the run.[/dim]"
        )


def _print_graph(view: Dashboard) -> None:
    """The shape of what was built."""
    _section("Knowledge graph")

    summary = view.graph

    if not summary.node_count:
        console.print("[dim]Empty.[/dim]")
        return

    table = Table(box=None, show_header=False)
    table.add_column("", style="bold")
    table.add_column("", justify="right")

    table.add_row("Entities", f"{summary.node_count}")
    table.add_row("Relations", f"{summary.edge_count}")
    table.add_row("Sources", f"{summary.evidence_count}")
    console.print(table)

    if summary.isolated_nodes:
        # Usually a collector producing observations nothing tied to the
        # subject — worth surfacing, since they inflate the entity count
        # without adding to the picture.
        console.print(
            f"[dim]{summary.isolated_nodes} entity(s) connect to nothing "
            "else.[/dim]"
        )


def _print_findings(view: Dashboard) -> None:
    """What needs attention before the rest can be trusted."""
    _section("Findings")

    gaps = view.gaps
    conflicts = view.contradictions

    table = Table(box=None, show_header=False)
    table.add_column("", style="bold")
    table.add_column("", justify="right")

    table.add_row("Timeline entries", f"{len(view.timeline)}")
    table.add_row("Contradictions", f"{len(conflicts.contradictions)}")
    table.add_row("Gaps", f"{len(gaps)}")
    table.add_row("[yellow]Unknown[/yellow]", f"{len(gaps.unknown)}")
    console.print(table)

    if view.needs_attention:
        console.print(
            f"[yellow]{view.needs_attention} finding(s) need attention[/yellow] "
            "[dim]— run `contradictions` and `gaps --high-only`.[/dim]"
        )


def _print_exposure(view: Dashboard) -> None:
    """How much of the subject is findable, and what that means."""
    _section("Exposure")

    exposure = view.exposure

    if not exposure.scored:
        console.print(
            "[dim]Nothing scored — this run collected too little to say what "
            "is public.[/dim]"
        )
        return

    style = _LEVEL_STYLE[exposure.level]
    console.print(
        f"[{style}]{exposure.level.value}[/{style}] "
        f"[bold]{exposure.score:.2f}[/bold] "
        f"[dim]from {len(exposure.scored)} of "
        f"{len(exposure.scored) + len(exposure.unexamined)} dimension(s)[/dim]"
    )

    if view.implications.implications:
        console.print(
            f"[dim]{len(view.implications)} implication(s) — run "
            "`exposure --implications` to read them.[/dim]"
        )


def _print_footer(view: Dashboard) -> None:
    """The sentence that keeps every number above honest.

    Printed unconditionally. A caveat shown only on bad runs teaches an
    operator that its absence means the numbers are safe to take at face
    value, which is the opposite of what it is for.
    """
    if view.is_thin:
        console.print(
            "\n[yellow]This view rests on very little.[/yellow] "
            "[dim]Low counts above mean the run found little, not that "
            "little is there.[/dim]"
        )

    console.print(f"\n[dim]{view.caveat()}[/dim]")
