"""OSINT Profiler — CLI entry point.

This module defines the top-level Typer application.
Business logic lives in core/; this layer only dispatches commands.
"""

from __future__ import annotations

import os

import typer
from rich.panel import Panel
from rich.table import Table

from osint_profiler import __app_name__, __version__
from osint_profiler.cli import budget as budget_cli
from osint_profiler.cli import collectors as collectors_cli
from osint_profiler.cli import contradictions as contradictions_cli
from osint_profiler.cli import dashboard as dashboard_cli
from osint_profiler.cli import engagement as engagement_cli
from osint_profiler.cli import entities as entities_cli
from osint_profiler.cli import expansion as expansion_cli
from osint_profiler.cli import export as export_cli
from osint_profiler.cli import exposure as exposure_cli
from osint_profiler.cli import gaps as gaps_cli
from osint_profiler.cli import gate as gate_cli
from osint_profiler.cli import graph as graph_cli
from osint_profiler.cli import investigate as investigate_cli
from osint_profiler.cli import investigation as investigation_cli
from osint_profiler.cli import planner as planner_cli
from osint_profiler.cli import privacy as privacy_cli
from osint_profiler.cli import report as report_cli
from osint_profiler.cli import seed as seed_cli
from osint_profiler.cli import serve as serve_cli
from osint_profiler.cli import timeline as timeline_cli
from osint_profiler.cli import tree as tree_cli
from osint_profiler.cli import visual as visual_cli
from osint_profiler.cli._context import make_console
from osint_profiler.config import PrivacyMode, get_settings
from osint_profiler.core.privacy import describe_disclosures
from osint_profiler.core.providers.ai.factory import (
    available_provider_names as ai_provider_names,
)
from osint_profiler.core.providers.ai.ollama import DEFAULT_BASE_URL as DEFAULT_OLLAMA_URL
from osint_profiler.core.providers.ai.ollama import DEFAULT_MODEL as DEFAULT_OLLAMA_MODEL
from osint_profiler.core.providers.ai.ollama import OllamaProvider
from osint_profiler.core.providers.ai.ollama import probe as probe_ollama
from osint_profiler.core.providers.search.factory import available_provider_names

# ---------------------------------------------------------------------------
# App & Console
# ---------------------------------------------------------------------------

console = make_console()

app = typer.Typer(
    name=__app_name__,
    help="Advanced OSINT and Human Attack Surface Intelligence Platform.",
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)

app.add_typer(engagement_cli.app, name="engagement")
app.add_typer(investigation_cli.app, name="investigation")
app.add_typer(seed_cli.app, name="seed")
app.add_typer(gate_cli.app, name="gate")
app.add_typer(collectors_cli.app, name="collectors")
app.add_typer(entities_cli.app, name="entities")
app.add_typer(graph_cli.app, name="graph")
app.add_typer(budget_cli.app, name="budget")
app.add_typer(expansion_cli.app, name="expansion")
app.add_typer(planner_cli.app, name="plan")
app.add_typer(visual_cli.app, name="visual")
app.add_typer(privacy_cli.app, name="privacy")
# Registered as a command rather than a group: the timeline is one view, and
# making an operator type `timeline show` would be noise for no gain.
app.command("timeline")(timeline_cli.show)
app.command("contradictions")(contradictions_cli.show)
app.command("gaps")(gaps_cli.show)
app.command("exposure")(exposure_cli.show)
# The one screen an operator opens first: every other view answers one
# question, this one says which of them is worth opening.
app.command("dashboard")(dashboard_cli.show)
# Its counterpart: the dashboard says what was found, this says how.
app.command("tree")(tree_cli.show)
# The dashboard is for whoever ran the investigation; this is for whoever reads
# it afterwards, with none of the context in the room.
app.command("report")(report_cli.show)
# Where the local-first guarantee ends: everything above renders to a terminal,
# this writes a file that travels.
app.command("export")(export_cli.export)
# The pipeline is one command, not a group: an operator runs an investigation,
# they do not pick a sub-verb for it.
app.command("investigate")(investigate_cli.investigate)
app.command("serve")(serve_cli.serve)


# ---------------------------------------------------------------------------
# Version callback
# ---------------------------------------------------------------------------

def _version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(
            Panel(
                f"[bold cyan]{__app_name__}[/bold cyan]  "
                f"[dim]v{__version__}[/dim]\n\n"
                "[dim]Advanced OSINT and Human Attack Surface Intelligence Platform[/dim]\n"
                "[dim]Local-first · Self-hosted · BYOK[/dim]",
                border_style="cyan",
                padding=(1, 2),
            )
        )
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool | None = typer.Option(
        None,
        "--version",
        "-V",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """OSINT Profiler — Advanced OSINT and Human Attack Surface Intelligence Platform."""
    if ctx.invoked_subcommand is None and version is not True:
        typer.echo(ctx.get_help())
        raise typer.Exit()


def _search_provider_status(configured: str) -> str:
    """Report which search providers can actually run.

    Reports readiness rather than the setting alone: a provider named in
    configuration but missing its key would otherwise look enabled while
    silently returning nothing.
    """
    usable = available_provider_names()

    if not usable:
        if (
            os.environ.get("BRAVE_API_KEY")
            and get_settings().privacy_mode is PrivacyMode.STRICT_LOCAL
        ):
            return (
                "[yellow]brave key set, but strict_local refuses search providers; "
                "set OSINT_PRIVACY_MODE=cloud_assisted to allow them[/yellow]"
            )
        if configured:
            return f"{configured} [yellow](no API key)[/yellow]"
        return "[dim]not configured[/dim]"

    if configured and configured.lower() not in usable:
        return f"{configured} [yellow](no API key)[/yellow]; ready: {', '.join(usable)}"

    return f"{', '.join(usable)} [green](ready)[/green]"


def _ai_provider_status(configured: str) -> str:
    """Report which AI provider can actually run, and what is missing if none.

    Readiness rather than the setting alone, for the same reason search does
    it: a provider named in configuration but missing its key would otherwise
    look enabled while doing nothing.

    A provider needs two things — a key and its SDK — and naming which one is
    absent is the difference between a status line an operator can act on and
    one that only says no. An investigation with no model must not look like
    one whose model found nothing, so the unconfigured case says what it
    means.
    """
    if usable := ai_provider_names():
        ready = f"{', '.join(usable)} [green](ready)[/green]"
        if "ollama" in usable:
            ready += _ollama_note()
        return ready

    missing = _missing_ai_requirement()
    if missing:
        return f"[yellow]{missing}[/yellow]"
    if configured:
        return f"{configured} [yellow](not available)[/yellow]"
    return "[dim]not configured — findings will be evidence only[/dim]"


def _ollama_note() -> str:
    """Say whether the configured local model is actually installed.

    "Enabled" and "has the model" are different facts for a local runtime, and
    the gap between them is a call that fails with `ollama pull`. Checking here
    turns that into something an operator reads before a run rather than during
    one. A server that is not answering yields nothing and stays quiet — the
    run will report it, and a status screen is not the place to raise an alarm
    about a daemon the operator may be about to start.
    """
    installed = probe_ollama(os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL))

    if not installed:
        return ""

    wanted = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    if any(name == wanted or name.startswith(f"{wanted}:") for name in installed):
        return f" [dim]· {wanted}[/dim]"

    return (
        f" [yellow]· {wanted} is not installed[/yellow] "
        f"[dim](have: {', '.join(installed[:3])})[/dim]"
    )


def _missing_ai_requirement() -> str:
    """Name what stands between the configured provider and a usable one."""
    ollama = OllamaProvider()
    if ollama.enabled and (refusal := ollama.privacy_refusal()):
        return refusal

    refused = [
        name
        for name in ("anthropic", "groq")
        if os.environ.get(f"{name.upper()}_API_KEY")
    ]
    if refused and get_settings().privacy_mode is PrivacyMode.STRICT_LOCAL:
        return (
            f"{', '.join(refused)} key set, but strict_local refuses cloud models; "
            "set OSINT_PRIVACY_MODE=cloud_assisted to allow them"
        )
    if "anthropic" not in refused:
        return ""

    try:
        import anthropic  # noqa: F401
    except ImportError:
        return "anthropic key set, but the `anthropic` package is not installed"

    return ""


def _privacy_mode_status(mode: PrivacyMode) -> str:
    """Report the mode, what it refuses, and what it does not cover.

    Computed from what can run rather than assumed from the setting, so a guard
    that failed would show here. The collectors are named because they still
    ask public sites about the subject, and "enforced" alone would read as
    "nothing leaves".
    """
    if mode is not PrivacyMode.STRICT_LOCAL:
        return mode.value

    report = describe_disclosures(
        get_settings(),
        search_ready=bool(available_provider_names()),
        ai_ready=bool(ai_provider_names()),
    )
    if report.mode_is_contradicted:
        return (
            f"{mode.value} [red](not enforced)[/red] "
            "[dim]· a provider it should refuse can run — "
            "run `privacy disclosures`[/dim]"
        )

    return (
        f"{mode.value} [green](enforced)[/green] "
        "[dim]· cloud AI, search and remote Ollama are refused; collectors still "
        "query public sites — run `privacy disclosures`[/dim]"
    )


@app.command("status")
def status() -> None:
    """Show the current runtime configuration and readiness of the platform."""
    settings = get_settings()

    console.print(
        Panel(
            f"[bold cyan]{__app_name__}[/bold cyan] [dim]v{__version__}[/dim]",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    table = Table(box=None)
    table.add_column("Setting", style="bold")
    table.add_column("Value")
    table.add_row("Privacy mode", _privacy_mode_status(settings.privacy_mode))
    table.add_row("Default depth", settings.default_depth.value)
    table.add_row("Database", settings.database_url)
    table.add_row("Max cost", f"${settings.max_cost:.2f}")
    table.add_row("AI provider", _ai_provider_status(settings.ai_provider))
    table.add_row("Search provider", _search_provider_status(settings.search_provider))
    table.add_row("DNS resolver", settings.doh_endpoint)
    console.print(table)

    console.print(
        "\n[dim]Findings are evidence-backed: a model reasons over what the "
        "collectors observed and cites it. Without a provider an investigation "
        "still runs — it reports what was collected, not what was inferred.[/dim]"
    )
