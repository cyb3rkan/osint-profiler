"""CLI commands for engagement management.

This layer only parses input, calls the core service and renders the result.
No engagement rules live here — they belong to `core.engagement.service`.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.engagement.service import EngagementError, EngagementService
from osint_profiler.core.models import Engagement, EngagementType

console = Console()

app = typer.Typer(
    name="engagement",
    help="Create and inspect engagements.",
    no_args_is_help=True,
)


@app.command("create")
def create(
    name: str = typer.Option(..., "--name", "-n", help="Engagement name."),
    engagement_type: EngagementType = typer.Option(
        EngagementType.SELF_ASSESSMENT,
        "--type",
        "-t",
        help="Engagement type.",
    ),
    description: str | None = typer.Option(None, "--description", "-d", help="Free-text notes."),
    client: str | None = typer.Option(None, "--client", help="Client the work is performed for."),
    authorization: str | None = typer.Option(
        None,
        "--authorization",
        "-a",
        help="Authorization reference. Required for authorized_red_team.",
    ),
    scope: list[str] = typer.Option(
        [],
        "--scope",
        "-s",
        help="Allowed source host (repeatable). Empty means no host restriction.",
    ),
) -> None:
    """Create a new engagement."""
    service = EngagementService()

    try:
        engagement = service.create_engagement(
            name=name,
            engagement_type=engagement_type,
            description=description,
            client=client,
            authorization_reference=authorization,
            allowed_sources=list(scope),
        )
    except EngagementError as exc:
        console.print(f"[red]Engagement rejected:[/red] {_first_line(str(exc))}")
        raise typer.Exit(code=1) from exc

    open_store().save_engagement(engagement)

    console.print(f"[green]Created engagement[/green] [bold]{engagement.id}[/bold]")
    _render_engagement(engagement)


@app.command("list")
def list_engagements() -> None:
    """List all stored engagements."""
    engagements = open_store().list_engagements()

    if not engagements:
        console.print("[dim]No engagements yet. Create one with 'engagement create'.[/dim]")
        return

    table = Table(box=None)
    table.add_column("ID", style="bold")
    table.add_column("Type")
    table.add_column("Name")
    table.add_column("Authorization")
    table.add_column("Scope")

    for engagement in engagements:
        table.add_row(
            engagement.id,
            engagement.engagement_type.value,
            engagement.name,
            engagement.authorization_reference or "[dim]—[/dim]",
            ", ".join(engagement.allowed_sources) or "[dim]unrestricted[/dim]",
        )

    console.print(table)


def _render_engagement(engagement: Engagement) -> None:
    """Print a single engagement as a key/value table."""
    table = Table(box=None)
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Type", engagement.engagement_type.value)
    table.add_row("Name", engagement.name)
    table.add_row("Client", engagement.client or "[dim]—[/dim]")
    table.add_row("Authorization", engagement.authorization_reference or "[dim]—[/dim]")
    table.add_row(
        "Allowed sources",
        ", ".join(engagement.allowed_sources) or "[dim]unrestricted[/dim]",
    )
    console.print(table)


def _first_line(message: str) -> str:
    """Collapse a multi-line validation error to something CLI-sized."""
    for line in message.splitlines():
        if "Value error," in line:
            return line.split("Value error,", 1)[1].strip()
    return message.splitlines()[0] if message else "invalid engagement"
