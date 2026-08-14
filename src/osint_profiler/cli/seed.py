"""CLI commands for seed management.

Seeds belong to an investigation, so every command here operates against one.
Validation and normalization live in `core.seed`.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.investigation.service import SEED_MUTABLE_STATES
from osint_profiler.core.models import Investigation, SeedType
from osint_profiler.core.seed.service import SeedError, SeedService

console = Console()

app = typer.Typer(
    name="seed",
    help="Add and inspect investigation seeds.",
    no_args_is_help=True,
)


def _load_investigation(investigation_id: str) -> Investigation:
    """Fetch an investigation or exit with a clear message."""
    investigation = open_store().get_investigation(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation with ID[/red] {investigation_id}")
        raise typer.Exit(code=1)
    return investigation


@app.command("add")
def add(
    investigation_id: str = typer.Option(..., "--investigation", "-i", help="Investigation ID."),
    seed_type: SeedType = typer.Option(..., "--type", "-t", help="Seed type."),
    value: str = typer.Option(..., "--value", "-v", help="Seed value."),
) -> None:
    """Add a seed to an investigation."""
    store = open_store()
    investigation = _load_investigation(investigation_id)

    # The lifecycle decides whether seeds may still change; a late seed could
    # otherwise invalidate an already-confirmed identity.
    if investigation.status not in SEED_MUTABLE_STATES:
        console.print(
            f"[red]Seed rejected:[/red] seeds are frozen in state "
            f"{investigation.status.value}"
        )
        raise typer.Exit(code=1)

    service = SeedService.from_seeds(investigation.seeds)

    try:
        seed = service.create_seed(seed_type=seed_type, value=value)
    except SeedError as exc:
        console.print(f"[red]Seed rejected:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    investigation.seeds = service.list_seeds()
    store.save_investigation(investigation)

    console.print(
        f"[green]Added[/green] [bold]{seed.seed_type.value}[/bold] seed: {seed.value}"
    )
    if seed.value != value.strip():
        console.print(f"[dim]Normalized from {value.strip()!r}[/dim]")


@app.command("list")
def list_seeds(
    investigation_id: str = typer.Option(..., "--investigation", "-i", help="Investigation ID."),
    seed_type: SeedType | None = typer.Option(None, "--type", "-t", help="Filter by type."),
) -> None:
    """List the seeds attached to an investigation."""
    investigation = _load_investigation(investigation_id)
    seeds = SeedService.from_seeds(investigation.seeds).list_seeds(seed_type=seed_type)

    if not seeds:
        console.print("[dim]No seeds yet. Add one with 'seed add'.[/dim]")
        return

    table = Table(box=None)
    table.add_column("ID", style="bold")
    table.add_column("Type")
    table.add_column("Value")
    table.add_column("Added")

    for seed in seeds:
        table.add_row(
            seed.id,
            seed.seed_type.value,
            seed.value,
            seed.created_at.isoformat(timespec="seconds"),
        )

    console.print(table)
    console.print(f"\n[dim]{len(seeds)} seed(s).[/dim]")


@app.command("remove")
def remove(
    investigation_id: str = typer.Option(..., "--investigation", "-i", help="Investigation ID."),
    seed_id: str = typer.Argument(..., help="Seed ID to remove."),
) -> None:
    """Remove a seed from an investigation."""
    store = open_store()
    investigation = _load_investigation(investigation_id)

    service = SeedService.from_seeds(investigation.seeds)
    if not service.remove_seed(seed_id):
        console.print(f"[red]No seed with ID[/red] {seed_id}")
        raise typer.Exit(code=1)

    investigation.seeds = service.list_seeds()
    store.save_investigation(investigation)
    console.print(f"[green]Removed seed[/green] {seed_id}")
