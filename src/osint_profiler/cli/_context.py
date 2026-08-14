"""Shared CLI wiring.

Keeps store construction in one place so every command reads the same
configured database.
"""

from __future__ import annotations

from osint_profiler.config import get_settings
from osint_profiler.core.storage.sqlite import SQLiteStore


def database_path(database_url: str) -> str:
    """Reduce a SQLAlchemy-style sqlite URL to a filesystem path."""
    prefix = "sqlite:///"
    if database_url.startswith(prefix):
        return database_url[len(prefix) :]
    return database_url


def open_store() -> SQLiteStore:
    """Open the configured local store."""
    return SQLiteStore(database_path(get_settings().database_url))
