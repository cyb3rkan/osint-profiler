"""What leaves this machine, and how to remove what stayed (§52).

Two commands that answer the questions an operator has before a run and after
one: where does the subject's data go, and how do I destroy it.

The disclosure view exists because `privacy_mode` used to be printed on the
status screen and read by nothing. An operator saw `strict_local`, concluded
their work stayed local, and was wrong the moment a search key was configured.
This prints what is actually wired up, and says so plainly when the mode and
the configuration disagree.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import database_path, open_store
from osint_profiler.config import get_settings
from osint_profiler.core.privacy import (
    Destination,
    DisclosureReport,
    describe_disclosures,
    erase_investigation,
)
from osint_profiler.core.providers.ai.factory import (
    available_provider_names as ai_provider_names,
)
from osint_profiler.core.providers.search.factory import available_provider_names

app = typer.Typer(
    help="See what leaves this machine, and remove what stayed.",
    no_args_is_help=True,
)

console = Console()

_DESTINATION_LABEL: dict[Destination, str] = {
    Destination.LOCAL: "This machine",
    Destination.SEARCH_PROVIDER: "Search provider",
    Destination.AI_PROVIDER: "AI provider",
    Destination.DNS_RESOLVER: "DNS resolver",
    Destination.FETCHED_SITES: "Sites fetched",
}


@app.command("disclosures")
def disclosures() -> None:
    """Show which third parties see the subject's data."""
    report = _report()

    console.print(
        Panel(
            report.summary(),
            title="[bold]DATA DISCLOSURE[/bold]",
            border_style="yellow" if report.third_parties else "green",
            padding=(1, 2),
        )
    )

    table = Table(box=None, padding=(0, 2, 0, 0))
    table.add_column("Destination", style="bold")
    table.add_column("Via", style="dim")
    table.add_column("Sees")

    for item in report.disclosures:
        style = "yellow" if item.is_third_party else "green"
        table.add_row(
            f"[{style}]{_DESTINATION_LABEL[item.destination]}[/{style}]",
            item.via or "—",
            item.what,
        )

    console.print(table)

    if report.mode_is_contradicted:
        # Louder than the summary line, because the operator set the mode
        # deliberately and is entitled to know it does not do what it says.
        console.print(
            f"\n[red]Privacy mode {report.mode.value} is not enforced.[/red] "
            "[dim]It is a label on the status screen; the providers above are "
            "what actually run. To keep data local, unset the provider keys "
            "rather than relying on the mode.[/dim]"
        )

    console.print(f"\n[dim]{report.caveat()}[/dim]")


def _report() -> DisclosureReport:
    """Build the disclosure report from what can actually run.

    Readiness rather than configuration: a provider named in settings but
    missing its key does not run, and listing it would teach an operator to
    skim the list.
    """
    return describe_disclosures(
        get_settings(),
        search_ready=bool(available_provider_names()),
        ai_ready=bool(ai_provider_names()),
    )


@app.command("delete")
def delete(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to remove."
    ),
    purge: bool = typer.Option(
        False,
        "--purge",
        help="Also rewrite the database so freed pages cannot be read back.",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the confirmation prompt."
    ),
) -> None:
    """Delete an investigation and everything collected under it."""
    settings = get_settings()
    path = database_path(settings.database_url)
    store = open_store()

    target = store.investigations.get(investigation)
    if target is None:
        console.print(f"[red]No investigation[/red] {investigation}")
        raise typer.Exit(code=1)

    # Counted for the prompt, so the operator confirms against a number rather
    # than against an identifier they cannot weigh.
    evidence = len(store.evidence.list(investigation))
    entities = len(store.entities.list(investigation))

    if not yes:
        console.print(
            f"[bold]{target.title}[/bold] [dim]{investigation}[/dim]\n"
            f"{evidence} evidence record(s), {entities} entity(s)"
        )
        if not typer.confirm("Delete this permanently?"):
            console.print("[dim]Nothing was deleted.[/dim]")
            raise typer.Exit()

    result = erase_investigation(
        store, investigation, purge=purge, database_path=path
    )

    console.print(f"[green]{result.describe()}[/green]")

    if not purge:
        # Said every time an unpurged delete runs. An operator who needs the
        # stronger guarantee will not think to ask for it unless the weaker one
        # names its own limit.
        console.print(
            "[dim]Pass --purge if this data must be unrecoverable from the "
            "database file.[/dim]"
        )
