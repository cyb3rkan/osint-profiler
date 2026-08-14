"""Showing what an investigation would look at next, and what it would not.

The pruned list is the more important half of this output. An operator who can
only see what a run decided to follow has no way to catch it discarding the one
lead that mattered — and no way to see it wandering, either, because a plan full
of drift looks identical to a plan full of good judgement when only the chosen
leads are shown.

So pruning is shown with its reason, counted by reason, and the arithmetic
behind any single decision is available. A decision an operator cannot argue
with is one they can only accept.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import open_store
from osint_profiler.config import get_settings
from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.profiles import limits_for
from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.extract import claims_from_graph
from osint_profiler.core.expansion.derive import leads_from_gaps, leads_from_graph
from osint_profiler.core.expansion.engine import ExpansionEngine
from osint_profiler.core.expansion.model import (
    Decision,
    ExpansionPlan,
    PruneReason,
    ScoredLead,
)
from osint_profiler.core.expansion.scorer import LeadScorer
from osint_profiler.core.gaps.engine import GapEngine
from osint_profiler.core.graph.builder import build_graph
from osint_profiler.core.models import Investigation, SeedType

console = Console()

app = typer.Typer(
    help="Plan which leads an investigation follows next.",
    no_args_is_help=True,
)

_DECISION_STYLE = {
    Decision.EXPAND: ("expand", "green"),
    Decision.DEFER: ("deferred", "yellow"),
    Decision.PRUNE: ("prune", "dim"),
}

#: How each prune reason reads in a report. The enum values are storage keys;
#: an operator should not have to translate "weak_identity_link".
_REASON_LABEL = {
    PruneReason.LOW_SCORE: "not worth the cost",
    PruneReason.WEAK_IDENTITY_LINK: "not established to be the subject",
    PruneReason.AMBIGUOUS: "likely a different person",
    PruneReason.NO_INFORMATION_GAIN: "we already know this",
    PruneReason.OUT_OF_SCOPE: "outside the engagement",
    PruneReason.ALREADY_SEEN: "already followed",
    PruneReason.TOO_DEEP: "too many hops from a seed",
    PruneReason.BUDGET: "run out of budget",
}


@app.command("plan")
def plan(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to plan for."
    ),
    show_pruned: bool = typer.Option(
        False, "--pruned", help="Show the leads that were set aside, and why."
    ),
    explain: str | None = typer.Option(
        None, "--explain", help="Show the full arithmetic for one target."
    ),
) -> None:
    """Show which leads this investigation would follow next."""
    plan_result = _build(investigation)

    console.print(
        Panel(
            f"[bold cyan]Expansion plan[/bold cyan]  [dim]{investigation}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    if explain is not None:
        _explain(plan_result, explain)
        return

    if plan_result.expand:
        console.print(_table("Would follow", plan_result.expand))
    else:
        console.print("[dim]Nothing is worth following from here.[/dim]")

    if plan_result.deferred:
        console.print(_table("\nWorth following, but unaffordable", plan_result.deferred))

    if show_pruned and plan_result.pruned:
        console.print(_table("\nSet aside", plan_result.pruned))

    _print_summary(plan_result, showing_pruned=show_pruned)


def _build(investigation_id: str) -> ExpansionPlan:
    """Rebuild the investigation and plan its next round of expansion."""
    store = open_store()
    found = store.investigations.get(investigation_id)
    if found is None:
        console.print(f"[red]No investigation[/red] {investigation_id}")
        raise typer.Exit(code=1)

    evidence = store.evidence.list(investigation_id)
    graph = build_graph(
        found,
        evidence=evidence,
        entities=store.entities.list(investigation_id),
        relations=store.relations.list(investigation_id),
    )

    contradictions = ContradictionEngine().analyse(claims_from_graph(graph))
    gaps = GapEngine().analyse(graph, evidence=evidence, contradictions=contradictions)

    settings = get_settings()
    limits = limits_for(found.depth, max_cost=settings.max_cost)
    budget = BudgetEngine(limits, prices=settings.prices())

    leads = leads_from_graph(graph) + leads_from_gaps(gaps, subject=_subject(found))

    engine = ExpansionEngine(
        scorer=LeadScorer(max_depth=limits.max_depth),
        budget=budget,
    )
    return engine.plan(leads)


def _subject(investigation: Investigation) -> str:
    """The subject's name, for building searches aimed at gaps.

    Read from the seeds rather than the investigation title: a title is
    whatever the operator called the case, and searching for "Manual case"
    would be worse than not searching at all.
    """
    names = [
        seed.value
        for seed in investigation.seeds
        if seed.seed_type is SeedType.FULL_NAME
    ]
    return names[0] if names else ""


def _table(title: str, items: list[ScoredLead]) -> Table:
    """Render scored leads, best first."""
    table = Table(title=title, box=None, title_justify="left")
    table.add_column("Score", justify="right", style="bold")
    table.add_column("Action")
    table.add_column("Target")
    table.add_column("Why")

    for item in items:
        label, style = _DECISION_STYLE[item.decision]
        reason = (
            _REASON_LABEL.get(item.prune_reason, item.explanation)
            if item.prune_reason is not None
            else item.explanation
        )
        table.add_row(
            f"{item.score:.2f}",
            f"[{style}]{label}[/{style}] {item.lead.kind.value}",
            item.lead.target,
            reason,
        )

    return table


def _explain(plan_result: ExpansionPlan, target: str) -> None:
    """Show every term behind one lead's decision."""
    wanted = target.strip().lower()
    everything = plan_result.expand + plan_result.deferred + plan_result.pruned

    match = next(
        (item for item in everything if item.lead.target.strip().lower() == wanted),
        None,
    )
    if match is None:
        console.print(f"[red]No lead for[/red] {target}")
        raise typer.Exit(code=1)

    for line in match.describe():
        console.print(line)

    if not match.factors:
        # A disqualified lead has no arithmetic — it was refused on a ground
        # no other factor may overrule, and inventing numbers for it would
        # suggest the decision was close.
        console.print(
            "\n[dim]Refused outright, so no score was computed. "
            "The ground above overrules every other factor.[/dim]"
        )


def _print_summary(plan_result: ExpansionPlan, *, showing_pruned: bool) -> None:
    """Count what happened to every lead, then say why leads were dropped."""
    console.print(
        f"\n[dim]{plan_result.considered} lead(s) considered · "
        f"{len(plan_result.expand)} to follow · "
        f"{len(plan_result.deferred)} deferred · "
        f"{len(plan_result.pruned)} set aside[/dim]"
    )

    counts = plan_result.pruned_by_reason()
    if counts:
        # Shown whether or not the table is: a count by reason is what makes
        # a run's judgement checkable, and reading it off a long table by
        # hand is exactly the work this line exists to save.
        breakdown = ", ".join(
            f"{count} {_REASON_LABEL[reason]}" for reason, count in counts.items()
        )
        hint = "" if showing_pruned else " Use --pruned to see them."
        console.print(f"[dim]Set aside: {breakdown}.{hint}[/dim]")

    if plan_result.deferred:
        # A run that wanted to continue and could not is not a finished run.
        console.print(
            f"\n[yellow]{len(plan_result.deferred)} lead(s) were worth following "
            "but the budget could not pay for them.[/yellow] [dim]This plan is "
            "truncated, not complete.[/dim]"
        )
        raise typer.Exit(code=2)
