"""Reading the knowledge graph from the console.

Two questions an operator needs to ask of a finished investigation: what shape
did the graph end up in, and why does this particular edge exist. The second is
the one that matters — a graph nobody can interrogate is a graph nobody should
act on.

The commands read from the local store. Nothing here touches the network.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.graph.provenance import ProvenanceTracker
from osint_profiler.core.graph.service import KnowledgeGraph
from osint_profiler.core.models import Evidence

console = Console()

app = typer.Typer(
    help="Inspect the knowledge graph built for an investigation.",
    no_args_is_help=True,
)


def _load(investigation_id: str) -> tuple[KnowledgeGraph, dict[str, Evidence]]:
    """Rebuild the graph for an investigation, or exit with a clear message."""
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    evidence = store.evidence.list(investigation_id)
    entities = store.entities.list(investigation_id)
    relations = store.relations.list(investigation_id)

    graph = build_graph(
        investigation,
        evidence=evidence,
        entities=entities,
        relations=relations,
    )
    return graph, {item.id: item for item in evidence}


@app.command("summary")
def summary(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to summarize."
    ),
) -> None:
    """Show the shape of an investigation's graph."""
    graph, _ = _load(investigation)
    result = graph.summary()

    console.print(
        Panel(
            f"[bold cyan]Knowledge graph[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    overview = Table(box=None)
    overview.add_column("", style="bold")
    overview.add_column("", justify="right")
    overview.add_row("Nodes", str(result.node_count))
    overview.add_row("Relations", str(result.edge_count))
    overview.add_row("Distinct evidence", str(result.evidence_count))
    overview.add_row("Seed nodes", str(result.seed_nodes))
    overview.add_row("Unverified relations", str(result.unverified_edges))
    overview.add_row("Isolated nodes", str(result.isolated_nodes))
    console.print(overview)

    if result.nodes_by_type:
        console.print(_breakdown("Nodes by type", result.nodes_by_type))
    if result.edges_by_type:
        console.print(_breakdown("Relations by type", result.edges_by_type))

    if result.isolated_nodes:
        console.print(
            f"\n[yellow]{result.isolated_nodes} node(s) connect to nothing[/yellow] "
            "[dim]— usually a collector produced observations that were never "
            "tied to the subject.[/dim]"
        )

    console.print(
        "\n[dim]This is an evidence-supported intelligence graph, not a record "
        "of established fact. Relations named 'claims_*' are what a source "
        "said, not what was verified.[/dim]"
    )


@app.command("entity")
def entity(
    node_id: str = typer.Argument(..., help="Node to describe."),
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation the node belongs to."
    ),
    why: bool = typer.Option(
        False, "--why", help="Show the evidence behind every relation."
    ),
) -> None:
    """Describe one node and everything the graph says about it."""
    graph, evidence = _load(investigation)

    neighbourhood = graph.neighbourhood(node_id)
    if neighbourhood is None:
        console.print(f"[red]No node[/red] {node_id} [dim]in this graph[/dim]")
        raise typer.Exit(code=1)

    node = neighbourhood.node
    console.print(
        Panel(
            f"[bold]{node.label}[/bold]\n"
            f"[dim]{node.node_type.value} · confidence "
            f"{node.confidence.score:.2f} · "
            f"{len(node.evidence_ids)} observation(s)"
            + (" · seed" if node.is_seed else "")
            + "[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    if not neighbourhood.degree:
        console.print("[dim]Nothing in the graph connects to this node.[/dim]")
        return

    table = Table(box=None)
    table.add_column("", width=3)
    table.add_column("Relation", style="bold")
    table.add_column("Node")
    table.add_column("Confidence", justify="right")
    table.add_column("State")

    for edge, other in neighbourhood.outgoing:
        table.add_row(
            "→",
            edge.relation_type.value,
            other.label,
            f"{edge.confidence.score:.2f}",
            edge.verification_state.value,
        )
    for edge, other in neighbourhood.incoming:
        table.add_row(
            "←",
            edge.relation_type.value,
            other.label,
            f"{edge.confidence.score:.2f}",
            edge.verification_state.value,
        )

    console.print(table)

    if why:
        console.print("\n[bold]Why these relations exist[/bold]")
        tracker = ProvenanceTracker(graph, evidence)
        for edge, _ in [*neighbourhood.outgoing, *neighbourhood.incoming]:
            provenance = tracker.for_edge(edge.id)
            if provenance is None:
                continue
            for line in provenance.explain():
                console.print(f"  {line}")
            console.print()


@app.command("provenance")
def provenance(
    node_id: str = typer.Argument(..., help="Node to trace."),
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation the node belongs to."
    ),
    depth: int = typer.Option(
        2, "--depth", "-d", min=1, max=4, help="How far out to trace."
    ),
) -> None:
    """Trace how a node came to be in the graph.

    Follows the node's own support outward through the relations touching it,
    so a finding an operator doubts can be audited back to the sources it
    rests on.
    """
    graph, evidence = _load(investigation)
    tracker = ProvenanceTracker(graph, evidence)

    chain = tracker.chain(node_id, max_depth=depth)
    if not chain:
        console.print(f"[red]No node[/red] {node_id} [dim]in this graph[/dim]")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold cyan]Provenance[/bold cyan]  [dim]{chain[0].subject}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    for step in chain:
        marker = "[green]✓[/green]" if step.is_supported else "[red]✗[/red]"
        console.print(f"\n{marker} [bold]{step.subject}[/bold]")
        for line in step.explain()[1:]:
            style = "yellow" if "no longer in the store" in line else "dim"
            console.print(f"    [{style}]{line}[/{style}]")


@app.command("audit")
def audit(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to audit."
    ),
) -> None:
    """Check that every claim in the graph can still be traced to a source.

    Worth running before a report is produced: a graph citing evidence it can
    no longer produce is making claims it cannot support, and that has to be
    visible before anyone acts on it.
    """
    graph, evidence = _load(investigation)
    report = ProvenanceTracker(graph, evidence).audit()

    verdict = (
        "[green]SOUND[/green]" if report.is_sound else "[red]DEFECTS FOUND[/red]"
    )
    console.print(
        Panel(
            f"{verdict}\n\n"
            f"Relations            {report.total_edges}\n"
            f"Corroborated         {report.corroborated}\n"
            f"Single-sourced       {report.single_sourced}\n"
            f"Corroboration rate   {report.corroboration_rate:.0%}",
            title="Provenance audit",
            border_style="green" if report.is_sound else "red",
            padding=(1, 2),
        )
    )

    if report.sources_by_reliability:
        console.print(_breakdown("Citations by reliability", report.sources_by_reliability))

    sources = ProvenanceTracker(graph, evidence).sources()
    if sources:
        console.print(_breakdown("Claims per source", sources))
        if len(sources) == 1 and report.total_edges > 1:
            console.print(
                "\n[yellow]Every relation rests on one source.[/yellow] "
                "[dim]A graph that looks broad and leans on a single site is "
                "not corroborated, however many relations it has.[/dim]"
            )

    if report.unsupported:
        console.print(
            f"\n[red]{len(report.unsupported)} relation(s) rest on nothing "
            "the store can produce[/red]"
        )
        for edge_id in report.unsupported[:10]:
            console.print(f"    [dim]{edge_id}[/dim]")

    if report.broken:
        console.print(f"\n[yellow]{len(report.broken)} dangling citation(s)[/yellow]")
        for missing in report.broken[:10]:
            console.print(f"    [dim]{missing.describe()}[/dim]")

    if report.single_sourced and report.is_sound:
        console.print(
            f"\n[dim]{report.single_sourced} relation(s) rest on a single "
            "source. Not a defect — but the first thing a verification pass "
            "should look at.[/dim]"
        )

    if not report.is_sound:
        # A non-zero exit lets a pipeline refuse to publish a report built on
        # a graph that cannot support its own claims.
        raise typer.Exit(code=2)


def _breakdown(title: str, counts: dict[str, int]) -> Table:
    """Render a type breakdown, most numerous first."""
    table = Table(title=f"\n{title}", box=None)
    table.add_column("Type", style="bold")
    table.add_column("Count", justify="right")
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        table.add_row(name, str(count))
    return table
