"""CLI command for the seed strength / intelligence gate.

Reports what the seed set is worth and whether it is specific enough to open
automated discovery. Scoring lives in `core.scoring`.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.core.scoring.seed_strength import (
    SeedStrengthLevel,
    SeedStrengthResult,
    SeedStrengthScorer,
)

console = Console()

app = typer.Typer(
    name="gate",
    help="Evaluate seed strength and the intelligence gate.",
    no_args_is_help=True,
)

_LEVEL_STYLE = {
    SeedStrengthLevel.STRONG: "green",
    SeedStrengthLevel.MODERATE: "yellow",
    SeedStrengthLevel.INSUFFICIENT_SEED: "red",
}


@app.command("check")
def check(
    investigation_id: str = typer.Option(..., "--investigation", "-i", help="Investigation ID."),
) -> None:
    """Score an investigation's seeds and report the gate decision."""
    investigation = open_store().get_investigation(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation with ID[/red] {investigation_id}")
        raise typer.Exit(code=1)

    result = SeedStrengthScorer().score(investigation.seeds)
    _render(result)

    # A non-zero exit lets scripts branch on the gate without parsing output.
    if not result.opens_intelligence_mode:
        raise typer.Exit(code=2)


def _render(result: SeedStrengthResult) -> None:
    """Print the verdict, the reasoning and the per-seed contributions."""
    style = _LEVEL_STYLE[result.strength]
    verdict = (
        "INTELLIGENCE MODE AVAILABLE"
        if result.opens_intelligence_mode
        else "INTELLIGENCE MODE LOCKED"
    )

    console.print(
        Panel(
            f"[bold {style}]{result.strength.value.upper()}[/bold {style}]\n\n"
            f"Seed strength      {result.score:.2f}\n"
            f"Identity confidence {result.identity_confidence:.2f}\n\n"
            f"[bold]{verdict}[/bold]",
            title="Intelligence Gate",
            border_style=style,
            padding=(1, 2),
        )
    )

    if result.reasons:
        console.print("\n[bold]Why[/bold]")
        for reason in result.reasons:
            console.print(f"  • {reason}")

    if result.contributions:
        table = Table(title="\nSeed contributions", box=None)
        table.add_column("Type", style="bold")
        table.add_column("Value")
        table.add_column("Distinctiveness", justify="right")
        table.add_column("Reason")

        for contribution in sorted(
            result.contributions, key=lambda c: c.distinctiveness, reverse=True
        ):
            table.add_row(
                contribution.seed_type.value,
                contribution.value,
                f"{contribution.distinctiveness:.2f}",
                contribution.reason,
            )
        console.print(table)

    if result.missing_useful_seeds:
        console.print(
            "\n[bold]Would help most[/bold]\n  "
            + ", ".join(result.missing_useful_seeds)
        )
