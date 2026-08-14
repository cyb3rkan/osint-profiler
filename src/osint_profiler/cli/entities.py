"""Inspecting how identity decisions are made.

Entity resolution is the one component whose mistakes are invisible in the
output: a wrong merge produces a report that reads perfectly and is wrong
throughout. The defence is that every decision can be printed — which signals
counted, how much each was worth, and what the verdict rests on.

These commands make that inspectable before a run rather than only afterwards.
Nothing here touches the network.
"""

from __future__ import annotations

import typer
from rich.table import Table

from osint_profiler.cli._context import make_console
from osint_profiler.core.entities.claims import (
    CONFLICT_WEIGHTS,
    MATCH_WEIGHTS,
    ClaimType,
)
from osint_profiler.core.entities.resolver import (
    DISTINCTIVE_TYPES,
    MIN_DISTINCTIVE_MATCH,
    PROBABLE_THRESHOLD,
    SAME_THRESHOLD,
)

console = make_console()

app = typer.Typer(
    help="Inspect how identities are resolved.",
    no_args_is_help=True,
)


@app.command("weights")
def weights() -> None:
    """Show what each kind of shared identifier counts for.

    The spread is the point: a matching address outweighs a matching city by
    an order of magnitude, because it *is* worth that much more. A resolver
    that treated them as comparable would merge everyone in the same city.
    """
    table = Table(title="Identity signal weights", box=None)
    table.add_column("Identifier", style="bold")
    table.add_column("Match", justify="right")
    table.add_column("Conflict", justify="right")
    table.add_column("Distinctive", justify="center")

    for claim_type in sorted(MATCH_WEIGHTS, key=lambda t: -MATCH_WEIGHTS[t]):
        table.add_row(
            claim_type.value,
            f"{MATCH_WEIGHTS[claim_type]:.2f}",
            f"{CONFLICT_WEIGHTS.get(claim_type, 0.0):.2f}",
            "yes" if claim_type in DISTINCTIVE_TYPES else "",
        )

    console.print(table)

    console.print(
        f"\n[bold]Merge threshold[/bold]      {SAME_THRESHOLD:.2f}"
        f"\n[bold]Probable threshold[/bold]   {PROBABLE_THRESHOLD:.2f}"
        f"\n[bold]Distinctive floor[/bold]    {MIN_DISTINCTIVE_MATCH:.2f}"
    )

    console.print(
        "\n[dim]A merge needs both: a score above the merge threshold AND one "
        "distinctive match above the floor. Weak agreement alone never merges, "
        "however much of it there is — many people share a city, a language and "
        "a common name.[/dim]"
    )
    console.print(
        "[dim]A conflict is never proof of two people. Two addresses or handles "
        "count for nothing, since people hold several; a differing name, city or "
        "employer counts only a little, since all three change.[/dim]"
    )


@app.command("verdicts")
def verdicts() -> None:
    """Explain what each verdict means and what it permits."""
    table = Table(title="Resolution verdicts", box=None)
    table.add_column("Verdict", style="bold")
    table.add_column("Merges?", justify="center")
    table.add_column("Meaning")

    rows = [
        (
            "same_person",
            "yes",
            "Distinctive identifiers agree; safe to join into one entity.",
        ),
        (
            "probably_same",
            "no",
            "Likely one person, but waiting on verification. Never merged: a "
            "join cannot be undone once the graph is built on it.",
        ),
        (
            "uncertain",
            "no",
            "Too little overlap to decide. The honest answer under ambiguity.",
        ),
        (
            "probably_different",
            "no",
            "Little in common and something disagrees.",
        ),
        (
            "different",
            "no",
            "Several attributes that rarely differ for one person disagree.",
        ),
    ]

    for verdict, merges, meaning in rows:
        table.add_row(verdict, merges, meaning)

    console.print(table)
    console.print(
        "\n[dim]Only same_person permits a merge. Under doubt the resolver "
        "answers uncertain rather than guessing: an unresolved identity is a "
        "gap in a report, while a wrong merge is a false report that reads as "
        "a true one.[/dim]"
    )


@app.command("claim-types")
def claim_types() -> None:
    """List the identifier kinds evidence is reduced to before comparison."""
    table = Table(title="Identity claim types", box=None)
    table.add_column("Type", style="bold")
    table.add_column("Example")

    examples = {
        ClaimType.EMAIL: "erkan@erkan.example",
        ClaimType.PROFILE_URL: "github.com/erkan-sahin",
        ClaimType.DOMAIN: "erkan.example",
        ClaimType.USERNAME: "erkan-sahin",
        ClaimType.DISPLAY_NAME: "Erkan Şahin",
        ClaimType.AFFILIATION: "Example University",
        ClaimType.LOCATION: "Elazığ",
        ClaimType.TECHNOLOGY: "Python",
        ClaimType.OTHER: "anything else carrying identity signal",
    }

    for claim_type, example in examples.items():
        table.add_row(claim_type.value, example)

    console.print(table)
