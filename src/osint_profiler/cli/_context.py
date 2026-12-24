"""Shared CLI wiring.

Keeps store and console construction in one place so every command reads the
same configured database, writes through the same console, and reports an
unusable database the same way rather than twenty different ways.
"""

from __future__ import annotations

import math
import sqlite3
import sys
from collections.abc import Sequence

import typer
from rich.console import Console
from rich.markup import escape

from osint_profiler.config import get_settings
from osint_profiler.core.models import CritiqueRecord
from osint_profiler.core.storage.sqlite import SQLiteStore, StorageError


def make_console(*, stderr: bool = False) -> Console:
    """Build a console that survives having its output piped.

    On Windows, Rich reports `legacy_windows=True` from the OS version alone
    and then renders through the Win32 console API — `SetConsoleTextAttribute`
    and direct handle writes. Those calls are meaningless against a pipe, and
    when the reader closes early (`| head`) they raise `OSError: [Errno 22]`
    rather than the `BrokenPipeError` Rich catches. The command dies with exit
    120 after its work is already committed.

    Forcing `legacy_windows=False` when the stream is not a terminal keeps the
    portable renderer, which degrades to plain text against a pipe as intended.
    Interactive use is untouched: a real console still gets the legacy path it
    needs.
    """
    stream = sys.stderr if stderr else sys.stdout
    if stream is not None and not stream.isatty():
        return Console(stderr=stderr, legacy_windows=False)
    return Console(stderr=stderr)


_errors = make_console(stderr=True)


def plain(value: object) -> str:
    """Untrusted text, unable to format or control the terminal."""
    return escape("".join(ch if ch.isprintable() else " " for ch in str(value)))


def print_critiques(console: Console, critiques: Sequence[CritiqueRecord]) -> None:
    """Each faulted claim, with what is wrong with it."""
    for item in critiques:
        console.print(f"  • {plain(item.claim)}")
        console.print(f"    [yellow]{plain(f'[{item.defect}] {item.reason}')}[/yellow]")


def cost_ceiling(value: float | None) -> float | None:
    """Option callback for `--max-cost`. Click's float accepts nan and inf."""
    if value is not None and not (math.isfinite(value) and value >= 0):
        raise typer.BadParameter("a cost ceiling is an amount in USD, 0 or more")
    return value


def database_path(database_url: str) -> str:
    """Reduce a SQLAlchemy-style sqlite URL to a filesystem path."""
    prefix = "sqlite:///"
    if database_url.startswith(prefix):
        return database_url[len(prefix) :]
    return database_url


def open_store() -> SQLiteStore:
    """Open the configured local store, or explain why it cannot be opened.

    Every command reaches the database through here, so this is the one place
    an unusable file has to be handled. Left unhandled it surfaced as a Python
    traceback — which tells an operator nothing they can act on, and prints
    absolute filesystem paths onto a terminal that may be shared or logged.

    The path is still named, because "which file?" is the first thing the
    operator needs and it is a path they configured themselves.
    """
    path = database_path(get_settings().database_url)

    try:
        return SQLiteStore(path)
    except (sqlite3.DatabaseError, StorageError) as exc:
        _errors.print(
            f"[red]Cannot open the database at[/red] {path}\n"
            f"[dim]{exc}[/dim]\n\n"
            "[dim]The file exists but is not a readable OSINT Profiler "
            "database. Check OSINT_DATABASE_URL, or move the file aside to "
            "start a new one.[/dim]"
        )
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        # A directory that cannot be created, a path with no permission, a
        # disk that is full. Distinct from the above: nothing is wrong with
        # the file, something is wrong with reaching it.
        _errors.print(
            f"[red]Cannot reach the database at[/red] {path}\n"
            f"[dim]{exc}[/dim]"
        )
        raise typer.Exit(code=1) from exc
