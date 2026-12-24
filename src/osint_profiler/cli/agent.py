"""Agent mode in the console: `investigate --agent`.

Everything a model or a page wrote is printed as plain text. Rich reads square
brackets as formatting and a terminal reads escape codes as commands, and both
can arrive in a stranger's profile.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import typer
from rich.markup import escape
from rich.panel import Panel

from osint_profiler.cli._context import make_console, open_store
from osint_profiler.core.agent import AgentStop
from osint_profiler.core.investigation.agent_record import (
    AgentLead,
    AgentRunRecord,
    AgentSession,
)
from osint_profiler.core.investigation.agent_session import (
    AgentOptions,
    AgentSessionError,
    resume_agent,
    start_agent,
)
from osint_profiler.core.models import Investigation, InvestigationStatus

console = make_console()

_STOP_LABEL: dict[AgentStop, tuple[str, str]] = {
    AgentStop.COMPLETED: ("the model concluded", "green"),
    AgentStop.GATE_CLOSED: ("seeds too weak to proceed", "yellow"),
    AgentStop.NO_CONCLUSION: ("the model reported nothing", "yellow"),
    AgentStop.MAX_STEPS: ("out of rounds", "yellow"),
    AgentStop.BUDGET_EXHAUSTED: ("budget exhausted", "yellow"),
    AgentStop.TRUNCATED: ("the model's answer was cut off", "yellow"),
    AgentStop.REFUSED: ("the model declined", "red"),
    AgentStop.UNAVAILABLE: ("no model could be reached", "red"),
    AgentStop.FAILED: ("failed", "red"),
}

#: Longest evidence value shown beside a citation.
_MAX_VALUE = 100


def run(
    investigation_id: str,
    options: AgentOptions,
    *,
    resume: bool,
    approve: Sequence[str],
    reject: Sequence[str],
) -> None:
    """Start or resume an agent run, print it, and exit with its outcome."""
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        console.print(f"[red]No investigation[/red] {_text(investigation_id)}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold cyan]Investigate · agent[/bold cyan]  [dim]{investigation_id}[/dim]\n"
            f"[dim]{_text(investigation.title)} · from {investigation.status.value}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )
    try:
        session = asyncio.run(
            resume_agent(store, investigation, options, approve=approve, reject=reject)
            if resume
            else start_agent(store, investigation, options)
        )
    except AgentSessionError as exc:
        console.print(f"[red]Not run:[/red] {_text(exc)}")
        raise typer.Exit(code=1) from exc

    record = session.runs[-1]
    _print_rounds(record)
    _print_findings(record, investigation)
    _print_leads(session, investigation)
    _print_outcome(session, record)


def _text(value: object) -> str:
    """Untrusted text, unable to format or control the terminal."""
    return escape("".join(ch if ch.isprintable() else " " for ch in str(value)))


def _print_rounds(record: AgentRunRecord) -> None:
    for item in record.rounds:
        console.print(
            f"\n[bold]Round {item.index}[/bold] [dim]· {item.evidence_added} new evidence · "
            f"{item.fetches} fetch(es) · {item.tokens:,} tokens · ${item.cost:.4f}[/dim]"
        )
        if item.reasoning:
            console.print(f"  [dim]{_text(item.reasoning)}[/dim]")
        for action in item.actions:
            style = "green" if action.outcome == "ok" else "yellow"
            # `conclude` carries the findings themselves, printed below.
            arguments = "" if action.tool == "conclude" else f" {_text(action.arguments)}"
            console.print(
                f"  [bold]{_text(action.tool)}[/bold]{arguments} "
                f"[{style}]{_text(action.outcome)}[/{style}]"
            )
            if action.tool != "conclude":
                console.print(f"    [dim]why: {_text(action.why)}[/dim]")


def _print_findings(record: AgentRunRecord, investigation: Investigation) -> None:
    console.print(f"\n[bold]Findings[/bold] [dim]({len(record.inferences)})[/dim]")
    if not record.inferences:
        console.print("  [dim]none reported[/dim]")
    for inference in record.inferences:
        console.print(
            f"  • {_text(inference.claim)} [dim]({inference.confidence.score:.2f})[/dim]"
        )
        _print_evidence(inference.evidence_ids, investigation)
    for reason in record.rejected:
        console.print(f"  [yellow]refused:[/yellow] {_text(reason)}")
    if record.critic:
        console.print(f"\n[bold]Critic[/bold] {_text(record.critic)}")
        for critique in record.critiques:
            console.print(f"  [yellow]{_text(critique)}[/yellow]")


def _print_evidence(ids: Sequence[str], investigation: Investigation) -> None:
    held = {item.id: item for item in investigation.evidence}
    for evidence_id in ids:
        item = held.get(evidence_id)
        value = _text(item.normalized_value[:_MAX_VALUE]) if item else "no longer held"
        console.print(f"      [dim]{_text(evidence_id)} · {value}[/dim]")


def _print_leads(session: AgentSession, investigation: Investigation) -> None:
    if not session.pending:
        return
    console.print(
        f"\n[bold yellow]Leads awaiting you[/bold yellow] [dim]({len(session.pending)}) — "
        "nothing about them was fetched[/dim]"
    )
    for lead in session.pending:
        console.print(f"  [bold]{lead.id}[/bold]  {lead.kind.value} {_text(lead.target)}")
        console.print(f"      [dim]{_text(lead.origin)}[/dim]")
        _print_evidence(lead.evidence_ids, investigation)
        if not lead.evidence_ids:
            console.print("      [dim]cited no evidence[/dim]")
        console.print(f"      [dim]{_grant(lead)}[/dim]")


def _grant(lead: AgentLead) -> str:
    if not lead.grants:
        return "cannot be approved: no agent tool can look this up yet"
    return f"approving allows one thing: reading {_text(lead.grants)}"


def _print_outcome(session: AgentSession, record: AgentRunRecord) -> None:
    label, style = _STOP_LABEL[AgentStop(record.stop)]
    console.print(f"\n[{style}]{label}[/{style}] [dim]· ended in {record.ended_in.value}[/dim]")
    if record.error:
        console.print(f"[{style}]{_text(record.error)}[/{style}]")
    if record.summary:
        console.print(f"[dim]The model's summary: {_text(record.summary)}[/dim]")
    for note in record.notes:
        console.print(f"[dim]{_text(note)}[/dim]")
    console.print(f"Total cost ${record.cost:.4f} [dim]of ${record.max_cost:.2f}[/dim]")
    if len(session.runs) > 1:
        console.print(
            f"[dim]${session.total_cost:.4f} across {len(session.runs)} runs of this case[/dim]"
        )

    if record.ended_in is InvestigationStatus.PAUSED:
        approve = " --approve <LEAD_ID>" if session.pending else ""
        console.print(
            "\nTo continue: "
            f"osint-profiler investigate --agent --resume {session.investigation_id}{approve}",
            soft_wrap=True,
        )

    if style == "yellow":
        console.print(
            "\n[yellow]This run stopped short.[/yellow] [dim]Its gaps are gaps in the "
            "collection, not facts about the subject.[/dim]"
        )
        raise typer.Exit(code=2)
    if style == "red":
        raise typer.Exit(code=1)
