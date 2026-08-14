"""Writing an investigation out as JSON (§49).

Every other command in this package renders for someone reading a terminal.
This one produces a file that outlives the session and travels — which makes it
the point where §6's local-first guarantee ends and the operator's own handling
begins. Three things follow from that.

**The default writes to stdout.** A command whose default is to create a file
puts a path in the operator's head instead of the contents, and the first thing
they do is `cat` it anyway. Piping composes with `jq`, with a diff, with an
upload — and it means nothing lands on disk unless someone asked for it.

**Refusing to overwrite is the default.** An export is often the artefact of a
run that took an hour and cost real money against a provider. `--force` exists,
but silently replacing one has no honest justification.

**Masking is stated on stderr, every time.** Including when nothing is masked.
A notice printed only when redaction happened teaches an operator that silence
means the file is safe, which is backwards: the unmasked export is the one that
carries everything. stderr rather than stdout so it survives being piped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console

from osint_profiler.cli._context import open_store
from osint_profiler.core.collectors.factory import build_registry
from osint_profiler.core.reporting import (
    ExportOptions,
    MaskPolicy,
    build_dashboard,
    export_investigation,
)

#: Notices go here so `export -i INV > file.json` yields clean JSON.
errors = Console(stderr=True)


def export(
    investigation: str = typer.Option(
        ..., "--investigation", "-i", help="Investigation to export."
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Write to this file instead of standard output.",
    ),
    mask: MaskPolicy = typer.Option(
        MaskPolicy.NONE.value,
        "--mask",
        help="Withhold contact values and raw source text.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Overwrite the output file if it exists."
    ),
    compact: bool = typer.Option(
        False, "--compact", help="Omit indentation."
    ),
    no_evidence: bool = typer.Option(
        False,
        "--no-evidence",
        help="Omit observations. Findings lose their citable basis.",
    ),
    no_graph: bool = typer.Option(False, "--no-graph", help="Omit the graph."),
    no_timeline: bool = typer.Option(
        False, "--no-timeline", help="Omit the timeline."
    ),
) -> None:
    """Export an investigation as versioned JSON."""
    document = _build(
        investigation,
        ExportOptions(
            policy=mask,
            include_evidence=not no_evidence,
            include_graph=not no_graph,
            include_timeline=not no_timeline,
        ),
    )

    text = json.dumps(
        document,
        indent=None if compact else 2,
        ensure_ascii=False,
        sort_keys=False,
    )

    if output is None:
        # Written raw rather than through Rich. A Console would wrap long lines
        # at the terminal width and read square brackets as markup — JSON is
        # made of both, and either one produces a file `jq` rejects.
        sys.stdout.write(text + "\n")
    else:
        _write(output, text, force=force)

    _report(document, output)


def _build(investigation_id: str, options: ExportOptions) -> dict[str, Any]:
    """Load the investigation and render it as a document.

    Assembles the same dashboard the `dashboard` command shows rather than
    deriving findings here. An export whose conflict count differs from the one
    on screen would leave an operator with two numbers and no way to choose.
    """
    store = open_store()
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        errors.print(f"[red]No investigation[/red] {investigation_id}")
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

    return export_investigation(
        dashboard,
        evidence=evidence,
        entities=entities,
        relations=relations,
        options=options,
    )


def _write(output: Path, text: str, *, force: bool) -> None:
    """Write the document, refusing to replace an existing file by default."""
    if output.exists() and not force:
        errors.print(
            f"[red]{output} already exists.[/red] "
            "[dim]Pass --force to replace it.[/dim]"
        )
        raise typer.Exit(code=1)

    try:
        output.write_text(text, encoding="utf-8")
    except OSError as exc:
        errors.print(f"[red]Could not write[/red] {output}: {exc}")
        raise typer.Exit(code=1) from exc


def _report(document: dict[str, Any], output: Path | None) -> None:
    """Say what left the machine, and what the file still carries.

    The masking line prints on every export, including unmasked ones. Its
    purpose is to make the operator's choice visible at the moment the data
    stops being local — and a notice that appears only when something was
    withheld would make its absence read as safety.
    """
    if output is not None:
        errors.print(f"[green]Wrote[/green] {output}")

    masking = document["masking"]
    policy = masking["policy"]

    if policy == MaskPolicy.NONE.value:
        errors.print(
            "[yellow]Nothing was masked.[/yellow] [dim]This file carries every "
            "value the investigation collected, including raw source text.[/dim]"
        )
    else:
        errors.print(
            f"[dim]Masking [bold]{policy}[/bold]: "
            f"{'; '.join(masking['applied'])}.[/dim]"
        )

    errors.print(f"[dim]{masking['limitation']}[/dim]")

    if document["coverage"]["is_thin"]:
        # The same warning the dashboard prints, for the same reason: small
        # counts in this file read as a clean result rather than as a run that
        # barely looked, and the file will be read without its terminal.
        errors.print(
            "[yellow]This export rests on very little.[/yellow] [dim]Low counts "
            "in it mean the run found little, not that little is there.[/dim]"
        )
