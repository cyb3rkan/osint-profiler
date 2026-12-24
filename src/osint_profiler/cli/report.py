"""The full intelligence report, printed (§50).

The dashboard (§47) is for the operator who just ran something. This is for
whoever reads the result afterwards — a colleague, a client, the same operator
in three months — and the difference is that none of the context is in the
room. So the printing rules are stricter than anywhere else in the CLI:

**Nothing is coloured for decoration.** Colour here means one thing: how firmly
something is held. A red line is weakly supported, not important.

**Empty sections are printed.** The temptation is to skip them for a tidier
report, and it is exactly backwards — a report that silently omits Education
reads as one where Education was checked and the subject had none. The section
prints, and says which of the two it is.

**The caveat opens and closes the document.** At the top because it governs
everything after it, and at the bottom because a long report is scrolled past
and the last screen is the one that stays.

Layout follows §47's flat sections. Nested panels look thorough and cost the
reader the ability to scan.
"""

from __future__ import annotations

import typer
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import make_console, open_store, plain, print_critiques
from osint_profiler.core.collectors.factory import build_registry
from osint_profiler.core.exposure.model import Level
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.models import SourceReliability
from osint_profiler.core.reporting import (
    IntelligenceReport,
    ReportSection,
    build_dashboard,
    build_report,
)

console = make_console()

#: Confidence bands. The thresholds match how the rest of the platform speaks
#: about corroboration: below half, one source said something and nothing
#: agreed.
_STRONG = 0.75
_MODERATE = 0.5

_RELIABILITY_STYLE: dict[SourceReliability, str] = {
    SourceReliability.HIGH: "green",
    SourceReliability.MEDIUM: "yellow",
    SourceReliability.LOW: "red",
    # Should never appear: §16 forbids AI output from becoming evidence. If it
    # does, it must not look like an ordinary source.
    SourceReliability.NOT_A_SOURCE: "bold red",
}

_LEVEL_STYLE: dict[Level, str] = {
    Level.NONE: "dim",
    Level.LIMITED: "green",
    Level.MODERATE: "yellow",
    Level.BROAD: "red",
}


def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to report on."
    ),
    sources: bool = typer.Option(
        True, "--sources/--no-sources", help="Include the source list."
    ),
) -> None:
    """Print the full intelligence report for an investigation."""
    report = _assemble(investigation)

    _print_header(report)
    _print_summary(report)
    _print_identity(report)
    _print_sections(report)
    _print_timeline(report)
    _print_contradictions(report)
    _print_critic(report)
    _print_gaps(report)
    _print_exposure(report)
    _print_recommendations(report)
    if sources:
        _print_sources(report)
    _print_footer(report)


def _assemble(investigation_id: str) -> IntelligenceReport:
    """Load the investigation and compose its report."""
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    evidence = store.evidence.list(investigation_id)
    entities = store.entities.list(investigation_id)
    relations = store.relations.list(investigation_id)

    dashboard = build_dashboard(
        investigation,
        evidence=evidence,
        entities=entities,
        relations=relations,
        known_collectors=build_registry(investigation.depth).names(),
    )
    graph = build_graph(
        investigation, evidence=evidence, entities=entities, relations=relations
    )

    return build_report(dashboard, graph=graph, evidence=evidence)


def _section(title: str) -> None:
    console.print(f"\n[bold]{title}[/bold]")
    console.print("[dim]" + "━" * 60 + "[/dim]")


def _confidence_style(score: float) -> str:
    """Colour by how firmly something is held, never by importance."""
    if score >= _STRONG:
        return "green"
    if score >= _MODERATE:
        return "yellow"
    return "red"


def _print_header(report: IntelligenceReport) -> None:
    investigation = report.dashboard.investigation
    console.print(
        Panel(
            f"[bold cyan]{investigation.title}[/bold cyan]\n"
            f"[dim]{investigation.id}[/dim]\n\n"
            f"Depth   [bold]{investigation.depth.value}[/bold]\n"
            f"Status  [bold]{investigation.status.value}[/bold]",
            title="[bold]INTELLIGENCE REPORT[/bold]",
            border_style="cyan",
            padding=(1, 2),
        )
    )


def _print_summary(report: IntelligenceReport) -> None:
    """What a reader who reads nothing else will read."""
    _section("Executive summary")
    console.print(report.summary())


def _print_identity(report: IntelligenceReport) -> None:
    """Who this report is about — and whether that was ever settled."""
    _section("Identity resolution")

    identity = report.dashboard.identity

    if not identity.is_resolved or report.subject is None:
        console.print(
            "[yellow]No subject was resolved.[/yellow] [dim]The findings below "
            "are observations in search of a person, and must not be read as a "
            "profile of one.[/dim]"
        )
        return

    # Named before the confidence. Every section below describes this person,
    # and a report that quantifies its certainty without saying who it is
    # certain about invites the reader to supply their own answer.
    console.print(f"Subject     [bold]{report.subject.label}[/bold]")

    style = _confidence_style(identity.confidence)
    state = "confirmed" if identity.is_confirmed else "[yellow]not confirmed[/yellow]"
    console.print(
        f"Confidence  [{style}]{identity.confidence:.2f}[/{style}]  {state} "
        f"[dim]· lifecycle reached {report.dashboard.investigation.status.value}[/dim]"
    )

    if identity.is_ambiguous:
        console.print(
            f"\n[red]{identity.candidates} candidate people were found and not "
            "separated.[/red] [dim]Everything below may describe more than one "
            "of them — §20 treats this as a quality failure, not a caveat.[/dim]"
        )


def _print_sections(report: IntelligenceReport) -> None:
    """§14's taxonomy, including the categories that came back empty."""
    for section in report.sections:
        _section(section.title)
        _print_section_body(section)


def _print_section_body(section: ReportSection) -> None:
    if section.is_empty:
        # Printed rather than skipped: an omitted heading reads as a category
        # that was checked and found bare.
        style = "yellow" if section.unexamined else "dim"
        console.print(f"[{style}]{section.caveat()}[/{style}]")
        return

    table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
    table.add_column("")
    table.add_column("", justify="right")
    table.add_column("", style="dim")

    for item in section.items:
        style = _confidence_style(item.confidence)
        support = (
            f"{len(item.evidence_ids)} source(s)"
            if item.is_supported
            else "[yellow]unsupported[/yellow]"
        )
        table.add_row(
            item.label,
            f"[{style}]{item.confidence:.2f}[/{style}]",
            f"{item.detail} · {support}" if item.detail else support,
        )

    console.print(table)

    if caveat := section.caveat():
        console.print(f"[dim]{caveat}[/dim]")


def _print_timeline(report: IntelligenceReport) -> None:
    _section("Timeline")

    timeline = report.dashboard.timeline

    if not timeline.entries:
        console.print("[dim]Nothing in this investigation carries a date.[/dim]")
        return

    table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
    table.add_column("", style="cyan")
    table.add_column("")
    table.add_column("", style="dim")

    for entry in timeline.entries:
        table.add_row(
            entry.point.when.date().isoformat(),
            entry.label,
            # Precision travels with every date: an exact timestamp and a year
            # inferred from a graduation must not read alike (§23).
            entry.point.precision.value,
        )

    console.print(table)

    if timeline.undated:
        console.print(
            f"[dim]{len(timeline.undated)} finding(s) carry no date and are "
            "absent from this timeline.[/dim]"
        )


def _print_contradictions(report: IntelligenceReport) -> None:
    """What disagrees — and what merely changed over time."""
    _section("Contradictions")

    conflicts = report.dashboard.contradictions

    if not conflicts.conflicts:
        console.print("[dim]Nothing in this investigation competes.[/dim]")
        return

    for conflict in conflicts.conflicts:
        style = "red" if conflict.needs_attention else "dim"
        console.print(
            f"[{style}]{conflict.display_attribute}[/{style}] "
            f"[dim]· {conflict.kind.value} · {conflict.severity.value}[/dim]"
        )
        console.print(f"  {conflict.left.describe()}")
        console.print(f"  {conflict.right.describe()}")
        # Marked as inference every time. The engine's explanation is reasoning
        # about evidence, never an observation itself (§16).
        console.print(f"  [dim]{conflict.explanation} [inference][/dim]\n")


def _print_critic(report: IntelligenceReport) -> None:
    """What a model claimed and the critic could not stand behind."""
    _section("Critic review")

    investigation = report.dashboard.investigation

    if not investigation.critic:
        console.print("[dim]No critic review is stored for this investigation.[/dim]")
        return

    console.print(f"[dim]Latest review: {plain(investigation.critic)}[/dim]")
    if not investigation.critiques:
        console.print("[dim]No claim was faulted.[/dim]")
        return

    console.print(
        "[dim]A model made these claims. They are inferences, and none is "
        "among the findings above.[/dim]\n"
    )
    print_critiques(console, investigation.critiques)


def _print_gaps(report: IntelligenceReport) -> None:
    """What the investigation could not establish."""
    _section("Intelligence gaps")

    gaps = report.dashboard.gaps

    if not gaps.gaps:
        console.print("[dim]No gaps recorded.[/dim]")
        return

    table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
    table.add_column("", style="bold")
    table.add_column("")
    table.add_column("", style="dim")

    for gap in gaps.gaps:
        table.add_row(gap.area, gap.kind.value, gap.detail)

    console.print(table)


def _print_exposure(report: IntelligenceReport) -> None:
    """How much of the subject is findable, and from how much looking."""
    _section("Exposure")

    exposure = report.dashboard.exposure

    if not exposure.scored:
        console.print(
            "[dim]Nothing was scored — this run collected too little to say "
            "what is public.[/dim]"
        )
        return

    style = _LEVEL_STYLE[exposure.level]
    console.print(
        f"[{style}]{exposure.level.value}[/{style}] "
        f"[bold]{exposure.score:.2f}[/bold]  "
        f"[dim]from {len(exposure.scored)} of "
        f"{len(exposure.scored) + len(exposure.unexamined)} dimension(s)[/dim]\n"
    )

    table = Table(box=None, show_header=False, padding=(0, 2, 0, 0))
    table.add_column("", style="bold")
    table.add_column("", justify="right")
    table.add_column("", style="dim")

    for dimension in exposure.dimensions:
        table.add_row(
            dimension.dimension.value,
            f"{dimension.score:.2f}",
            dimension.finding,
        )

    console.print(table)

    if exposure.unexamined:
        console.print(
            f"\n[yellow]Unexamined:[/yellow] "
            f"[dim]{', '.join(d.value for d in exposure.unexamined)} — "
            "these are unknown, not zero.[/dim]"
        )


def _print_recommendations(report: IntelligenceReport) -> None:
    """What to do about it — the section a reader acts on.

    Labelled as inference in its heading rather than in a footnote. This is the
    only part of the report a reader turns into action, and §46's implications
    are reasoning over evidence, not findings in their own right.
    """
    _section("Recommendations")

    implications = report.dashboard.implications

    if not implications.implications:
        console.print("[dim]Nothing scored highly enough to advise on.[/dim]")
        return

    console.print(
        "[dim]Derived from the exposure above. These are inferences, not "
        "observations.[/dim]\n"
    )

    for implication in implications.implications:
        marker = "" if implication.is_supported else " [yellow](weakly held)[/yellow]"
        console.print(f"[bold]{implication.kind.value}[/bold]{marker}")
        console.print(f"  {implication.consequence}")
        console.print(f"  [dim]{implication.guidance}[/dim]\n")

    console.print(f"[dim]{implications.caveat()}[/dim]")


def _print_sources(report: IntelligenceReport) -> None:
    """What the report rests on, and how far each source is trusted."""
    _section("Source provenance")

    if not report.sources:
        console.print("[dim]No source produced anything.[/dim]")
        return

    table = Table(box=None, padding=(0, 2, 0, 0))
    table.add_column("Source", style="bold")
    table.add_column("Reliability")
    table.add_column("Observations", justify="right")
    table.add_column("Drawn from", style="dim")

    for record in report.sources:
        style = _RELIABILITY_STYLE[record.reliability]
        table.add_row(
            record.collector,
            f"[{style}]{record.reliability.value}[/{style}]",
            str(record.observations),
            ", ".join(record.hosts) or "—",
        )

    console.print(table)


def _print_footer(report: IntelligenceReport) -> None:
    """The sentence that governs everything above it.

    Repeated from the summary deliberately. A long report is scrolled through,
    and the last screen is the one a reader carries away.
    """
    console.print()
    console.print(
        Panel(
            report.caveat(),
            border_style="dim",
            padding=(1, 2),
        )
    )
