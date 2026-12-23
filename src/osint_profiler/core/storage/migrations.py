"""Schema migrations for the local SQLite database.

Versioning strategy: the schema version lives in SQLite's own
``PRAGMA user_version``. Each migration is a numbered step that moves the
database from version N-1 to N, applied in order inside a transaction.

Rules for adding a migration:

* Append a new entry to ``MIGRATIONS``; never edit or renumber an existing one.
  A released migration has already run on real databases.
* Migrations must be forward-only. There is no downgrade path — a user's
  investigation data is not worth risking to a reverse script.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

Migration = Callable[[sqlite3.Connection], None]


def _001_initial_schema(connection: sqlite3.Connection) -> None:
    """Engagements and investigations, each with a full JSON payload.

    The payload is the source of truth; the individual columns exist for
    querying and indexing. Storing only columns would silently drop fields
    added to the models later.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS engagements (
            id TEXT PRIMARY KEY,
            engagement_type TEXT NOT NULL,
            name TEXT NOT NULL,
            description TEXT,
            client TEXT,
            authorization_reference TEXT,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS investigations (
            id TEXT PRIMARY KEY,
            engagement_id TEXT NOT NULL,
            title TEXT NOT NULL,
            status TEXT NOT NULL,
            depth TEXT NOT NULL,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL,
            FOREIGN KEY (engagement_id) REFERENCES engagements (id) ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_investigations_engagement "
        "ON investigations (engagement_id)"
    )


def _002_intelligence_tables(connection: sqlite3.Connection) -> None:
    """Evidence, entities and relations.

    Every row is scoped to an investigation and cascades with it, which is
    what makes 'delete this investigation' a real deletion rather than an
    orphaning.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS evidence (
            id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL,
            source_type TEXT NOT NULL,
            source_url TEXT,
            collector TEXT NOT NULL,
            content_hash TEXT,
            data_type TEXT NOT NULL,
            source_reliability TEXT NOT NULL,
            verification_state TEXT NOT NULL,
            collected_at TEXT NOT NULL,
            payload TEXT NOT NULL,
            FOREIGN KEY (investigation_id) REFERENCES investigations (id) ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_evidence_investigation "
        "ON evidence (investigation_id)"
    )
    # Deduplication lookup: the same content collected twice is one observation.
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_evidence_hash "
        "ON evidence (investigation_id, content_hash)"
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS entities (
            id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL,
            FOREIGN KEY (investigation_id) REFERENCES investigations (id) ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_entities_investigation "
        "ON entities (investigation_id)"
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS relations (
            id TEXT PRIMARY KEY,
            investigation_id TEXT NOT NULL,
            source TEXT NOT NULL,
            target TEXT NOT NULL,
            relation_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            payload TEXT NOT NULL,
            FOREIGN KEY (investigation_id) REFERENCES investigations (id) ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_relations_investigation "
        "ON relations (investigation_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_relations_source ON relations (investigation_id, source)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_relations_target ON relations (investigation_id, target)"
    )


def _003_agent_sessions(connection: sqlite3.Connection) -> None:
    """Agent runs and the leads they left, one row per investigation.

    Deleted with the investigation by a trigger and not by a foreign key.
    Saving an investigation replaces its row, and a cascade fires on that too:
    every save would erase the leads an operator had yet to decide on. SQLite
    runs a delete trigger for a real deletion, a cascaded one included, but not
    for a replacement.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_sessions (
            investigation_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TRIGGER IF NOT EXISTS delete_agent_session
        AFTER DELETE ON investigations
        BEGIN
            DELETE FROM agent_sessions WHERE investigation_id = OLD.id;
        END
        """
    )


#: Ordered migrations. Index + 1 is the resulting schema version.
MIGRATIONS: tuple[Migration, ...] = (
    _001_initial_schema,
    _002_intelligence_tables,
    _003_agent_sessions,
)

#: The schema version this build expects.
SCHEMA_VERSION: int = len(MIGRATIONS)


def current_version(connection: sqlite3.Connection) -> int:
    """Return the schema version recorded in the database."""
    row = connection.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row else 0


def migrate(connection: sqlite3.Connection) -> int:
    """Apply any outstanding migrations and return the resulting version.

    A database created by a newer build is left untouched and reported, rather
    than being silently downgraded.
    """
    version = current_version(connection)

    if version > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"Database schema version {version} is newer than this build supports "
            f"({SCHEMA_VERSION}). Upgrade osint-profiler to open it."
        )

    for index in range(version, SCHEMA_VERSION):
        MIGRATIONS[index](connection)
        # PRAGMA does not accept bound parameters; the value is a validated int.
        connection.execute(f"PRAGMA user_version = {index + 1}")

    connection.commit()
    return SCHEMA_VERSION


class SchemaVersionError(RuntimeError):
    """Raised when the database was written by an incompatible build."""
