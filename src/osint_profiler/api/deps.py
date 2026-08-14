"""Shared request wiring.

The HTTP mirror of `cli/_context.py`: one place that opens the store, so an
unusable database is reported once rather than in every route.
"""

from __future__ import annotations

import sqlite3
from typing import Annotated

from fastapi import Depends, HTTPException, status

from osint_profiler.cli._context import database_path
from osint_profiler.config import get_settings
from osint_profiler.core.models import Investigation
from osint_profiler.core.storage.sqlite import SQLiteStore, StorageError


def get_store() -> SQLiteStore:
    """Open the configured local store.

    A database that cannot be opened is a server-side fault, not a bad
    request: the operator running this process configured it, and the client
    asking for a resource did nothing wrong. The path is deliberately *not*
    returned to the client — unlike the CLI, where the reader is the person
    who set it, an HTTP response may travel further than the operator's own
    terminal.
    """
    try:
        return SQLiteStore(database_path(get_settings().database_url))
    except (sqlite3.DatabaseError, StorageError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The configured database cannot be opened.",
        ) from exc


Store = Annotated[SQLiteStore, Depends(get_store)]


def get_investigation(investigation_id: str, store: Store) -> Investigation:
    """Load an investigation, or answer 404.

    A dependency rather than a helper so that every route naming an
    investigation answers the same way when it is missing — including the ones
    added later, which is where a per-route check would drift.
    """
    investigation = store.investigations.get(investigation_id)
    if investigation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No investigation {investigation_id}",
        )
    return investigation


CurrentInvestigation = Annotated[Investigation, Depends(get_investigation)]
