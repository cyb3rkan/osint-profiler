"""Inspecting an image, locally.

Nothing here touches the network. The file is read from disk, its structure and
metadata are parsed, and the result is printed. That is the whole command —
which is the point: an operator handed a photograph should be able to see what
it leaks before deciding whether it belongs in an investigation at all.

GPS is printed at the precision the file carried, with a warning when that is
precise enough to identify a building. Coarsening it here would hide from the
operator exactly what the subject has already published.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.panel import Panel
from rich.table import Table

from osint_profiler.cli._context import make_console
from osint_profiler.core.visual.clues import ClueStrength, extract_clues, is_stale
from osint_profiler.core.visual.inspect import (
    MAX_IMAGE_BYTES,
    ImageError,
    InspectedImage,
    inspect_image,
)
from osint_profiler.core.visual.ocr import NullOcrEngine

console = make_console()

app = typer.Typer(
    help="Inspect images locally: structure, hashes and metadata.",
    no_args_is_help=True,
)


@app.command("inspect")
def inspect(
    path: Path = typer.Argument(
        ...,
        help="Image file to inspect.",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
    show_gps: bool = typer.Option(
        False,
        "--show-gps",
        help="Print exact coordinates rather than a coarsened pair.",
    ),
    clues: bool = typer.Option(
        False,
        "--clues",
        help="Show what this image suggests for an investigation, and why.",
    ),
) -> None:
    """Read one image's structure and metadata without decoding it.

    Makes no requests and decodes no pixels — everything reported comes from
    container headers and the EXIF block.
    """
    try:
        content = path.read_bytes()
    except OSError as exc:
        console.print(f"[red]Could not read {path}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if len(content) > MAX_IMAGE_BYTES:
        console.print(
            f"[red]Image is {len(content):,} bytes,[/red] over the "
            f"{MAX_IMAGE_BYTES:,} byte limit."
        )
        raise typer.Exit(code=1)

    try:
        image = inspect_image(content, source=str(path))
    except ImageError as exc:
        console.print(f"[red]Could not inspect {path.name}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _render(image, path, show_gps=show_gps)

    if clues:
        _render_clues(image)


def _render_clues(image: InspectedImage) -> None:
    """Show what the image suggests, and why each suggestion is only that.

    The reason column is the point. A clue without it invites exactly the
    over-reading this layer exists to prevent — a name in `/Artist` becoming
    an identification, a GPS fix becoming an address.
    """
    findings = extract_clues(image)

    console.print("\n[bold]Investigative clues[/bold]")

    if findings.clues:
        table = Table(box=None, show_lines=True)
        table.add_column("Kind", style="bold")
        table.add_column("Value", overflow="fold")
        table.add_column("Weight")
        table.add_column("Why it is only a clue", overflow="fold")

        for clue in findings.clues:
            weight = (
                "[yellow]weak[/yellow]"
                if clue.strength is ClueStrength.WEAK
                else "medium"
            )
            table.add_row(clue.kind.value, clue.value, weight, clue.reason)

        console.print(table)
        console.print(
            "\n[dim]Nothing a single image yields exceeds MEDIUM. Confidence "
            "rises through corroboration across sources, in the graph.[/dim]"
        )
    else:
        console.print("[dim]  This image carried nothing usable.[/dim]")

    if findings.unread:
        # Gaps, not failures. An unread channel is something an operator can
        # act on; an absent finding is not.
        console.print("\n[bold]Not read[/bold]")
        for note in findings.unread:
            console.print(f"  [yellow]·[/yellow] {note}")

    if is_stale(image):
        console.print(
            "\n[yellow]This photograph is over ten years old.[/yellow] "
            "[dim]Its claims describe where someone was then, not now.[/dim]"
        )


def _render(image: InspectedImage, path: Path, *, show_gps: bool) -> None:
    """Print what was read, keeping claims and facts visibly apart."""
    console.print(
        Panel(
            f"[bold cyan]{path.name}[/bold cyan]  "
            f"[dim]{image.image_format.value}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    _render_file(image)
    _render_metadata(image)
    _render_gps(image, show_gps=show_gps)
    _render_notices(image)


def _render_file(image: InspectedImage) -> None:
    table = Table(box=None, title="File", title_justify="left", title_style="bold")
    table.add_column("Field", style="bold")
    table.add_column("Value")

    table.add_row("Size", f"{image.byte_size:,} bytes")

    if image.has_dimensions:
        note = "" if image.dimensions_plausible else "  [yellow](implausible)[/yellow]"
        table.add_row("Dimensions", f"{image.width} x {image.height}{note}")
        table.add_row("Megapixels", f"{image.megapixels}")
    else:
        table.add_row("Dimensions", "[dim]not stated in the header[/dim]")

    table.add_row("SHA-256", image.content_hash)
    table.add_row(
        "Perceptual hash",
        image.perceptual_hash
        or "[dim]unavailable for this format (pixels are not decoded)[/dim]",
    )
    console.print(table)


def _render_metadata(image: InspectedImage) -> None:
    metadata = image.metadata

    if metadata.is_empty:
        console.print(
            "\n[bold]Metadata[/bold]\n"
            "[dim]No EXIF metadata. Common for images re-encoded by a platform: "
            "most social networks strip it on upload.[/dim]"
        )
        return

    table = Table(
        box=None,
        title="\nMetadata [dim](claims by the file, not verified facts)[/dim]",
        title_justify="left",
        title_style="bold",
    )
    table.add_column("Field", style="bold")
    table.add_column("Value")

    rows = (
        ("Camera", metadata.camera),
        ("Software", metadata.software),
        ("Artist", metadata.artist),
        ("Copyright", metadata.copyright),
        ("Description", metadata.description),
        ("Taken", metadata.taken_at.isoformat() if metadata.taken_at else ""),
        ("Digitized", metadata.digitized_at.isoformat() if metadata.digitized_at else ""),
        ("Modified", metadata.modified_at.isoformat() if metadata.modified_at else ""),
    )
    for label, value in rows:
        if value:
            table.add_row(label, str(value))

    console.print(table)


def _render_gps(image: InspectedImage, *, show_gps: bool) -> None:
    gps = image.metadata.gps
    if gps is None:
        return

    if show_gps:
        position = f"{gps.latitude}, {gps.longitude}"
    else:
        latitude, longitude = gps.rounded(2)
        position = f"{latitude}, {longitude}  [dim](coarsened; --show-gps for exact)[/dim]"

    console.print(f"\n[bold]Location[/bold]\n  {position}")

    if gps.altitude_metres is not None:
        console.print(f"  Altitude: {gps.altitude_metres:.0f} m")

    if gps.is_precise:
        console.print(
            "  [yellow]This fix is precise enough to identify a building.[/yellow]"
        )


def _render_notices(image: InspectedImage) -> None:
    if image.truncated:
        console.print(
            f"\n[yellow]Partial read:[/yellow] {', '.join(image.truncated)} "
            "[dim](limits reached; this result is not complete)[/dim]"
        )

    for warning in image.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")


@app.command("ocr-status")
def ocr_status() -> None:
    """Report which text-recognition engine is configured.

    Reported separately because "no engine is configured" and "the images
    contained no text" are different findings, and a report that conflates
    them is wrong rather than merely thin.
    """
    engine = NullOcrEngine()

    console.print(
        Panel(
            "[bold]OCR engine[/bold]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    table = Table(box=None)
    table.add_column("Field", style="bold")
    table.add_column("Value")
    table.add_row("Engine", engine.name)
    table.add_row(
        "Available",
        "[green]yes[/green]" if engine.available() else "[yellow]no[/yellow]",
    )
    table.add_row(
        "Images stay local", "[green]yes[/green]" if engine.local else "[red]no[/red]"
    )
    console.print(table)

    if not engine.available():
        console.print(
            "\n[dim]No OCR engine ships with this build. Text in images is "
            "reported as unread rather than as absent.[/dim]"
        )
