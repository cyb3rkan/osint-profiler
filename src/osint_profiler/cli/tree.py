"""Showing the route from seeds to findings (§48).

The output is a tree because the structure genuinely is one, and because the
alternative — a flat list of steps — loses the thing an operator came for. They
are not asking what happened; they are asking *what followed from what*, and
indentation is the cheapest honest way to show that.

Two framing decisions carry the rest:

**Unattributed evidence is printed, not hidden.** Evidence the tree cannot
trace back to a seed is the one thing a route diagram is tempted to omit — it
spoils the shape. Omitting it would let the tree claim a completeness it does
not have, and an operator who vouches for a chain that quietly excluded a
third of the observations has vouched for nothing.

**Pruned leads are shown beside followed ones.** §27 recorded why each was set
aside, and a tree showing only what was followed answers a question nobody
asked. The interesting audit is almost always what the run threw away.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.tree import Tree as RichTree

from osint_profiler.cli._context import open_store
from osint_profiler.core.reporting import Branch, BranchKind, InvestigationTree
from osint_profiler.core.reporting.build_tree import build_tree

console = Console()

#: How each stage of the chain reads. Colour carries the stage so a reader
#: scanning a deep tree can see where they are without counting indents.
_KIND_STYLE: dict[BranchKind, str] = {
    BranchKind.SEED: "bold cyan",
    BranchKind.SOURCE: "bold",
    BranchKind.EVIDENCE: "white",
    BranchKind.ENTITY: "green",
    BranchKind.LEAD: "magenta",
}

#: Notes that mean something went wrong or was set aside, and should not be
#: dim. A pruned lead printed in grey reads as a footnote; it is the finding.
_LOUD_NOTES = ("pruned", "deferred", "nothing acted on", "low-reliability")


def show(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to trace."
    ),
    max_depth: int = typer.Option(
        0,
        "--max-depth",
        help="Stop descending after this many levels. 0 shows everything.",
        min=0,
    ),
) -> None:
    """Show how the investigation got from its seeds to its findings."""
    tree = _build(investigation)

    console.print(
        Panel(
            f"[bold cyan]Investigation tree[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    if not tree.roots:
        console.print(
            "[dim]No seeds. This investigation has no route to show — "
            "nothing was supplied for it to start from.[/dim]"
        )
        return

    for root in tree.roots:
        console.print(_render(root, max_depth=max_depth))
        console.print()

    _print_unattributed(tree)
    _print_summary(tree)


def _build(investigation_id: str) -> InvestigationTree:
    """Load the investigation and trace its route.

    No expansion plan is passed: §27's verdicts belong to a run, and this
    command reads stored state rather than re-running anything. Re-scoring the
    leads here would show what the engine would decide *now*, which is not
    what the run did — and a tree that reports a decision the run never made
    is the one failure this module is built to avoid.
    """
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    return build_tree(
        investigation,
        evidence=store.evidence.list(investigation_id),
        entities=store.entities.list(investigation_id),
    )


def _label(branch: Branch) -> str:
    """One line of the tree, with everything that line has to carry."""
    style = _KIND_STYLE[branch.kind]
    line = f"[{style}]{branch.label}[/{style}]"

    if branch.detail:
        line += f" [dim]{branch.detail}[/dim]"

    if branch.confidence is not None:
        line += f" [dim]({branch.confidence:.2f})[/dim]"

    if branch.note:
        loud = branch.note.startswith(_LOUD_NOTES)
        note_style = "yellow" if loud else "dim"
        line += f" [{note_style}]· {branch.note}[/{note_style}]"

    return line


def _render(branch: Branch, *, max_depth: int, depth: int = 0) -> RichTree:
    """Turn a branch into a Rich tree, honouring the depth limit.

    A truncated branch says how much it is hiding rather than ending silently.
    A tree that stops without saying so is indistinguishable from one that
    reached the end, which would understate what the run did.
    """
    node = RichTree(_label(branch))

    if max_depth and depth >= max_depth:
        hidden = branch.size - 1
        if hidden > 0:
            node.add(f"[dim]… {hidden} more step(s) below[/dim]")
        return node

    for child in branch.children:
        node.add(_render(child, max_depth=max_depth, depth=depth + 1))

    return node


def _print_unattributed(tree: InvestigationTree) -> None:
    """Name what the tree could not place.

    The section a route diagram most wants to leave out, and therefore the one
    that most has to be here.
    """
    if not tree.unattributed:
        return

    console.print("[yellow]Not traceable to a seed[/yellow]")
    for collector, count in tree.unattributed.items():
        console.print(f"  [dim]{collector}: {count} observation(s)[/dim]")

    console.print(
        "\n[dim]These entered the investigation by a route the tree cannot "
        "establish from stored state — an expansion hop, typically. They are "
        "real observations; only their path is unknown.[/dim]"
    )


def _print_summary(tree: InvestigationTree) -> None:
    """The shape of the route, and what it does not vouch for."""
    console.print(f"\n[dim]{tree.describe()}[/dim]")

    if tree.barren_seeds:
        # An operator who supplied a seed and saw no findings needs to know
        # whether nothing was found or nothing was asked.
        console.print(
            f"[yellow]Nothing acted on: {', '.join(tree.barren_seeds)}[/yellow] "
            "[dim]— no collector in this investigation could start from "
            "these.[/dim]"
        )

    console.print(f"\n[dim]{tree.caveat()}[/dim]")
