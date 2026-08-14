"""Inspecting what the collectors would do, without running them.

Running collectors belongs to the orchestrator. What an operator needs before
that is the ability to see the roster: which platforms are checked, which of
them a given handle is even eligible for, and what each depth level costs in
requests. All of it is answerable locally, so none of these commands touch the
network.
"""

from __future__ import annotations

import typer
from rich.table import Table

from osint_profiler.cli._context import make_console
from osint_profiler.core.collectors.document.collector import (
    MAX_DOCUMENTS_BY_DEPTH,
    TEXT_EXCERPT_BY_DEPTH,
)
from osint_profiler.core.collectors.domain.collector import (
    FETCH_RDAP_BY_DEPTH,
    MAX_DOMAINS_BY_DEPTH,
)
from osint_profiler.core.collectors.domain.dns import types_for_depth
from osint_profiler.core.collectors.factory import (
    COLLECTOR_FACTORIES,
    collector_names,
)
from osint_profiler.core.collectors.github.collector import (
    FETCH_DETAIL_BY_DEPTH,
    MAX_ACCOUNTS_BY_DEPTH,
)
from osint_profiler.core.collectors.username.collector import (
    PLATFORM_LIMIT_BY_DEPTH,
)
from osint_profiler.core.collectors.username.platforms import PlatformRegistry
from osint_profiler.core.collectors.web.collector import (
    FOLLOW_DEPTH_BY_LEVEL,
    MAX_PAGES_BY_LEVEL,
)
from osint_profiler.core.models import InvestigationDepth, SeedType
from osint_profiler.core.seed.normalize import SeedValidationError, normalize_seed

console = make_console()

app = typer.Typer(
    help="Inspect the collectors and the sources they would query.",
    no_args_is_help=True,
)


@app.command("platforms")
def platforms(
    username: str | None = typer.Option(
        None,
        "--username",
        "-u",
        help="Show only the platforms this handle is eligible for.",
    ),
    depth: InvestigationDepth = typer.Option(
        InvestigationDepth.STANDARD,
        "--depth",
        "-d",
        help="Apply the platform limit this depth level imposes.",
    ),
) -> None:
    """List the platforms the username collector checks.

    Makes no requests: eligibility is decided from the handle's shape against
    what each platform will issue.
    """
    registry = PlatformRegistry()

    eligible_count = len(registry)

    if username is None:
        selected = list(registry)
        handle = None
    else:
        try:
            handle = normalize_seed(SeedType.USERNAME, username)
        except SeedValidationError as exc:
            console.print(f"[red]Invalid username:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        eligible = registry.for_username(handle)
        eligible_count = len(eligible)

        limit = PLATFORM_LIMIT_BY_DEPTH.get(depth)
        selected = eligible if limit is None else eligible[:limit]

    table = Table(title="Username collector roster", box=None)
    table.add_column("Platform", style="bold")
    table.add_column("Source kind")
    table.add_column("Profile URL")

    for platform in selected:
        table.add_row(
            platform.display_name,
            platform.source_kind.value,
            platform.url_for(handle) if handle else platform.url_template,
        )

    console.print(table)

    if handle is not None:
        # Two different reasons a platform is not checked, kept apart: one is
        # about the handle, the other about the depth setting. Reporting a
        # single "skipped" count would hide which lever to pull.
        ineligible = len(registry) - eligible_count
        depth_capped = eligible_count - len(selected)

        reasons = []
        if ineligible:
            reasons.append(f"{ineligible} cannot issue this handle")
        if depth_capped:
            reasons.append(f"{depth_capped} beyond the {depth.value} depth limit")

        summary = (
            f"\n[dim]{len(selected)} of {len(registry)} platforms would be checked "
            f"for {handle!r} at {depth.value} depth"
        )
        console.print(summary + (f" ({'; '.join(reasons)})[/dim]" if reasons else "[/dim]"))

    console.print(
        "\n[dim]A handle existing on a platform is not evidence the target owns "
        "it. Matches are recorded with ownership unestablished.[/dim]"
    )


@app.command("roster")
def roster() -> None:
    """Show which collectors each depth runs.

    Depth selects the roster, and that selection is what QUICK is: a narrower
    run, not a hurried one. Which sources a depth never asks is as much a
    property of the result as what those sources returned.
    """
    table = Table(title="Collectors by depth", box=None)
    table.add_column("Collector", style="bold")
    for level in InvestigationDepth:
        table.add_column(level.value, justify="center")

    for name in COLLECTOR_FACTORIES:
        table.add_row(
            name,
            *[
                "[green]yes[/green]" if name in collector_names(level) else "[dim]—[/dim]"
                for level in InvestigationDepth
            ],
        )

    console.print(table)
    console.print(
        "\n[dim]A depth that skips a collector produces a result with nothing "
        "in that area. That is a narrow run, not an empty subject — the "
        "investigate output names what was skipped so the two stay apart.[/dim]"
    )
    console.print(
        "[dim]Each collector's own per-depth limits still apply on top; see "
        "`collectors budgets`.[/dim]"
    )


@app.command("budgets")
def budgets() -> None:
    """Show what each depth level permits each collector to spend.

    Depth is the main lever an operator has over how far an investigation
    reaches, so what it actually changes should be readable before a run
    rather than inferred from the results afterwards.
    """
    table = Table(title="Per-depth collection limits", box=None)
    table.add_column("Depth", style="bold")
    table.add_column("Username platforms", justify="right")
    table.add_column("Web pages", justify="right")
    table.add_column("Link hops", justify="right")
    table.add_column("GitHub accounts", justify="right")
    table.add_column("GitHub detail", justify="right")

    for level in InvestigationDepth:
        platform_limit = PLATFORM_LIMIT_BY_DEPTH.get(level)
        table.add_row(
            level.value,
            "all" if platform_limit is None else str(platform_limit),
            str(MAX_PAGES_BY_LEVEL.get(level, "-")),
            str(FOLLOW_DEPTH_BY_LEVEL.get(level, "-")),
            str(MAX_ACCOUNTS_BY_DEPTH.get(level, "-")),
            "repos+orgs" if FETCH_DETAIL_BY_DEPTH.get(level) else "profile only",
        )

    console.print(table)

    domains = Table(title="\nPer-depth domain and document limits", box=None)
    domains.add_column("Depth", style="bold")
    domains.add_column("Domains", justify="right")
    domains.add_column("Registration", justify="right")
    domains.add_column("DNS record types")
    domains.add_column("Documents", justify="right")
    domains.add_column("Text excerpt", justify="right")

    for level in InvestigationDepth:
        domains.add_row(
            level.value,
            str(MAX_DOMAINS_BY_DEPTH.get(level, "-")),
            "RDAP" if FETCH_RDAP_BY_DEPTH.get(level) else "skipped",
            ", ".join(t.value for t in types_for_depth(level.value)),
            str(MAX_DOCUMENTS_BY_DEPTH.get(level, "-")),
            f"{TEXT_EXCERPT_BY_DEPTH.get(level, 0):,} chars",
        )

    console.print(domains)

    console.print(
        '\n[dim]Link hops counts only rel="me" links, the web\'s first-party '
        "identity claim. Ordinary links are recorded but never followed.[/dim]"
    )
    console.print(
        "[dim]GitHub is read unauthenticated, against a 60-request hourly quota; "
        "each account costs up to three requests.[/dim]"
    )
    console.print(
        "[dim]DNS is queried over HTTPS, so the configured resolver sees which "
        "domains are looked up. Point it at your own to avoid that.[/dim]"
    )
    console.print(
        "[dim]Documents are stored as excerpts, never in full, and nothing "
        "linked from inside a document is ever fetched.[/dim]"
    )
