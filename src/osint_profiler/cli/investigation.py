"""CLI commands for investigation lifecycle management.

Parsing and rendering only; the lifecycle rules live in
`core.investigation.service`.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.investigation.service import (
    InvestigationError,
    InvestigationService,
)
from osint_profiler.core.models import Investigation, InvestigationDepth, InvestigationStatus

console = Console()

app = typer.Typer(
    name="investigation",
    help="Create and inspect investigations.",
    no_args_is_help=True,
)


def _service() -> InvestigationService:
    """Build a service that only accepts existing engagements."""
    store = open_store()
    known = {engagement.id for engagement in store.list_engagements()}
    return InvestigationService(known_engagement_ids=known)


@app.command("create")
def create(
    engagement_id: str = typer.Option(..., "--engagement", "-e", help="Owning engagement ID."),
    title: str = typer.Option(..., "--title", "-t", help="Investigation title."),
    depth: InvestigationDepth = typer.Option(
        InvestigationDepth.STANDARD,
        "--depth",
        "-d",
        help="Investigation depth.",
    ),
) -> None:
    """Create a new investigation inside an existing engagement."""
    try:
        investigation = _service().create_investigation(
            engagement_id=engagement_id,
            title=title,
            depth=depth,
        )
    except InvestigationError as exc:
        console.print(f"[red]Investigation rejected:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    open_store().save_investigation(investigation)

    console.print(f"[green]Created investigation[/green] [bold]{investigation.id}[/bold]")
    _render_investigation(investigation)


@app.command("status")
def status(
    investigation_id: str = typer.Argument(..., help="Investigation ID."),
) -> None:
    """Show the current state and transition history of an investigation."""
    investigation = open_store().get_investigation(investigation_id)

    if investigation is None:
        console.print(f"[red]No investigation with ID[/red] {investigation_id}")
        raise typer.Exit(code=1)

    _render_investigation(investigation)

    if not investigation.history:
        console.print("\n[dim]No transitions recorded yet.[/dim]")
        return

    history = Table(title="History", box=None)
    history.add_column("From", style="bold")
    history.add_column("To")
    history.add_column("At")
    history.add_column("Reason")

    for entry in investigation.history:
        history.add_row(
            entry.from_status.value,
            entry.to_status.value,
            entry.at.isoformat(timespec="seconds"),
            entry.reason or "[dim]—[/dim]",
        )

    console.print(history)


@app.command("list")
def list_investigations(
    engagement_id: str | None = typer.Option(
        None, "--engagement", "-e", help="Filter by engagement ID."
    ),
) -> None:
    """List stored investigations."""
    investigations = open_store().list_investigations()
    if engagement_id:
        investigations = [i for i in investigations if i.engagement_id == engagement_id]

    if not investigations:
        console.print("[dim]No investigations found.[/dim]")
        return

    table = Table(box=None)
    table.add_column("ID", style="bold")
    table.add_column("Title")
    table.add_column("Status")
    table.add_column("Depth")
    table.add_column("Seeds")

    for investigation in investigations:
        table.add_row(
            investigation.id,
            investigation.title,
            investigation.status.value,
            investigation.depth.value,
            str(len(investigation.seeds)),
        )

    console.print(table)


@app.command("transition")
def transition(
    investigation_id: str = typer.Argument(..., help="Investigation ID."),
    to_status: InvestigationStatus = typer.Option(..., "--to", help="Target state."),
    reason: str = typer.Option("", "--reason", "-r", help="Why this move was made."),
) -> None:
    """Move an investigation to a new lifecycle state."""
    store = open_store()
    investigation = store.get_investigation(investigation_id)

    if investigation is None:
        console.print(f"[red]No investigation with ID[/red] {investigation_id}")
        raise typer.Exit(code=1)

    service = InvestigationService()

    try:
        service.transition(investigation, to_status, reason=reason)
    except InvestigationError as exc:
        console.print(f"[red]Transition refused:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    store.save_investigation(investigation)
    console.print(
        f"[green]{investigation_id}[/green] → [bold]{investigation.status.value}[/bold]"
    )


@app.command("pause")
def pause(
    investigation_id: str = typer.Argument(..., help="Investigation ID."),
    reason: str = typer.Option("", "--reason", "-r", help="Why it was paused."),
) -> None:
    """Pause an in-flight investigation, remembering where it stopped.

    The state it was paused from is recorded, so resuming picks the pipeline
    back up rather than starting it over — a restart would refetch every source
    the run already paid for.
    """
    store = open_store()
    investigation = store.get_investigation(investigation_id)

    if investigation is None:
        console.print(f"[red]No investigation with ID[/red] {investigation_id}")
        raise typer.Exit(code=1)

    try:
        InvestigationService().pause(investigation, reason=reason)
    except InvestigationError as exc:
        console.print(f"[red]Cannot pause:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    store.save_investigation(investigation)

    paused_from = investigation.paused_from
    where = f" from [bold]{paused_from.value}[/bold]" if paused_from else ""
    console.print(f"[yellow]Paused[/yellow] {investigation_id}{where}")
    console.print("[dim]Run `investigate` to pick it up where it stopped.[/dim]")


@app.command("resume")
def resume(
    investigation_id: str = typer.Argument(..., help="Investigation ID."),
    reason: str = typer.Option("", "--reason", "-r", help="Why it was resumed."),
) -> None:
    """Return a paused investigation to the state it was paused from.

    Resuming only moves the lifecycle state; it runs nothing. `investigate`
    does the work, and it resumes a paused investigation on its own — this
    command exists for an operator who wants the state back without starting a
    run, which is a different thing to want.
    """
    store = open_store()
    investigation = store.get_investigation(investigation_id)

    if investigation is None:
        console.print(f"[red]No investigation with ID[/red] {investigation_id}")
        raise typer.Exit(code=1)

    try:
        InvestigationService().resume(investigation, reason=reason)
    except InvestigationError as exc:
        console.print(f"[red]Cannot resume:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    store.save_investigation(investigation)
    console.print(
        f"[green]Resumed[/green] {investigation_id} → "
        f"[bold]{investigation.status.value}[/bold]"
    )


def _render_investigation(investigation: Investigation) -> None:
    """Print an investigation as a key/value table."""
    table = Table(box=None)
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Engagement", investigation.engagement_id)
    table.add_row("Title", investigation.title)
    table.add_row("Status", investigation.status.value)
    table.add_row("Depth", investigation.depth.value)
    table.add_row("Seeds", str(len(investigation.seeds)))
    if investigation.paused_from:
        table.add_row("Paused from", investigation.paused_from.value)
    console.print(table)
