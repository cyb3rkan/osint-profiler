"""SQLite implementations of the domain repositories.

Two details are load-bearing here:

* ``PRAGMA foreign_keys`` is off by default in SQLite and is per-connection, so
  it is enabled on every connection. Without it the schema's cascades are
  decorative and an investigation can reference an engagement that never
  existed — which would let work run outside any authorization record.
* Each model is stored as a full JSON payload alongside queryable columns, so
  adding a field to a model cannot silently drop it on the way back out.
"""

from __future__ import annotations

import builtins
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from osint_profiler.core.investigation.agent_record import AgentSession
from osint_profiler.core.models import (
    DomainModel,
    Engagement,
    Entity,
    Evidence,
    Investigation,
    Relation,
)
from osint_profiler.core.storage.migrations import SCHEMA_VERSION, migrate

DEFAULT_DATABASE = "osint_profiler.db"


class StorageError(RuntimeError):
    """Raised when a persistence operation cannot be completed."""


class Database:
    """Owns the SQLite file and hands out correctly configured connections."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.path = Path(database_path or DEFAULT_DATABASE)
        if self.path.parent != Path():
            self.path.parent.mkdir(parents=True, exist_ok=True)

        with self.connect() as connection:
            migrate(connection)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection with foreign keys enforced.

        `sqlite3.connect` as a context manager commits or rolls back the
        transaction but does not close the connection, so closing is done here.
        """
        connection = sqlite3.connect(self.path)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    @property
    def schema_version(self) -> int:
        """Return the schema version recorded in the database."""
        with self.connect() as connection:
            row = connection.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0


def _load[ModelT: DomainModel](model: type[ModelT], payload: str) -> ModelT:
    """Rehydrate a stored payload into its model."""
    return model.model_validate(json.loads(payload))


def _dump(model: DomainModel) -> str:
    """Serialize a model for storage."""
    return json.dumps(model.model_dump(mode="json"))


class SQLiteEngagementRepository:
    """Engagement persistence."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def save(self, engagement: Engagement) -> None:
        with self._db.connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO engagements (
                    id, engagement_type, name, description,
                    client, authorization_reference, created_at, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    engagement.id,
                    engagement.engagement_type.value,
                    engagement.name,
                    engagement.description,
                    engagement.client,
                    engagement.authorization_reference,
                    engagement.created_at.isoformat(),
                    _dump(engagement),
                ),
            )

    def get(self, engagement_id: str) -> Engagement | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM engagements WHERE id = ?", (engagement_id,)
            ).fetchone()
        return _load(Engagement, row[0]) if row else None

    def list(self) -> list[Engagement]:
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM engagements ORDER BY created_at"
            ).fetchall()
        return [_load(Engagement, row[0]) for row in rows]

    def delete(self, engagement_id: str) -> bool:
        """Delete an engagement and everything recorded under it."""
        with self._db.connect() as connection:
            cursor = connection.execute("DELETE FROM engagements WHERE id = ?", (engagement_id,))
        return cursor.rowcount > 0


class SQLiteInvestigationRepository:
    """Investigation persistence."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def save(self, investigation: Investigation) -> None:
        try:
            with self._db.connect() as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO investigations (
                        id, engagement_id, title, status, depth, created_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        investigation.id,
                        investigation.engagement_id,
                        investigation.title,
                        investigation.status.value,
                        investigation.depth.value,
                        investigation.created_at.isoformat(),
                        _dump(investigation),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(
                f"Cannot store investigation {investigation.id}: "
                f"engagement {investigation.engagement_id!r} does not exist"
            ) from exc

    def get(self, investigation_id: str) -> Investigation | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM investigations WHERE id = ?", (investigation_id,)
            ).fetchone()
        return _load(Investigation, row[0]) if row else None

    def list(self, *, engagement_id: str | None = None) -> list[Investigation]:
        with self._db.connect() as connection:
            if engagement_id is None:
                rows = connection.execute(
                    "SELECT payload FROM investigations ORDER BY created_at"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT payload FROM investigations WHERE engagement_id = ? "
                    "ORDER BY created_at",
                    (engagement_id,),
                ).fetchall()
        return [_load(Investigation, row[0]) for row in rows]

    def delete(self, investigation_id: str) -> bool:
        with self._db.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM investigations WHERE id = ?", (investigation_id,)
            )
        return cursor.rowcount > 0


class SQLiteEvidenceRepository:
    """Evidence persistence, scoped to an investigation."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def save(self, investigation_id: str, evidence: Evidence) -> None:
        try:
            with self._db.connect() as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO evidence (
                        id, investigation_id, source_type, source_url, collector,
                        content_hash, data_type, source_reliability,
                        verification_state, collected_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evidence.id,
                        investigation_id,
                        evidence.source_type,
                        evidence.source_url,
                        evidence.collector,
                        evidence.content_hash,
                        evidence.data_type.value,
                        evidence.source_reliability.value,
                        evidence.verification_state.value,
                        evidence.collected_at.isoformat(),
                        _dump(evidence),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(
                f"Cannot store evidence {evidence.id}: "
                f"investigation {investigation_id!r} does not exist"
            ) from exc

    def get(self, evidence_id: str) -> Evidence | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM evidence WHERE id = ?", (evidence_id,)
            ).fetchone()
        return _load(Evidence, row[0]) if row else None

    def list(self, investigation_id: str) -> list[Evidence]:
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM evidence WHERE investigation_id = ? ORDER BY collected_at",
                (investigation_id,),
            ).fetchall()
        return [_load(Evidence, row[0]) for row in rows]

    def find_by_hash(self, investigation_id: str, content_hash: str) -> Evidence | None:
        """Return existing evidence with the same content hash, if any.

        This is the deduplication lookup: the same page fetched twice is one
        observation, not two independent corroborating sources.
        """
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM evidence WHERE investigation_id = ? AND content_hash = ? "
                "LIMIT 1",
                (investigation_id, content_hash),
            ).fetchone()
        return _load(Evidence, row[0]) if row else None

    def delete_for_investigation(self, investigation_id: str) -> int:
        with self._db.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM evidence WHERE investigation_id = ?", (investigation_id,)
            )
        return int(cursor.rowcount)


class SQLiteEntityRepository:
    """Entity persistence, scoped to an investigation."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def save(self, investigation_id: str, entity: Entity) -> None:
        try:
            with self._db.connect() as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO entities (
                        id, investigation_id, entity_type, name, created_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entity.id,
                        investigation_id,
                        entity.entity_type,
                        entity.name,
                        entity.created_at.isoformat(),
                        _dump(entity),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(
                f"Cannot store entity {entity.id}: "
                f"investigation {investigation_id!r} does not exist"
            ) from exc

    def get(self, entity_id: str) -> Entity | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM entities WHERE id = ?", (entity_id,)
            ).fetchone()
        return _load(Entity, row[0]) if row else None

    def list(self, investigation_id: str) -> list[Entity]:
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM entities WHERE investigation_id = ? ORDER BY created_at",
                (investigation_id,),
            ).fetchall()
        return [_load(Entity, row[0]) for row in rows]

    def delete_for_investigation(self, investigation_id: str) -> int:
        with self._db.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM entities WHERE investigation_id = ?", (investigation_id,)
            )
        return int(cursor.rowcount)


class SQLiteRelationRepository:
    """Relation persistence, scoped to an investigation."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def save(self, investigation_id: str, relation: Relation) -> None:
        try:
            with self._db.connect() as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO relations (
                        id, investigation_id, source, target,
                        relation_type, created_at, payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        relation.id,
                        investigation_id,
                        relation.source,
                        relation.target,
                        relation.relation_type,
                        relation.created_at.isoformat(),
                        _dump(relation),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StorageError(
                f"Cannot store relation {relation.id}: "
                f"investigation {investigation_id!r} does not exist"
            ) from exc

    def get(self, relation_id: str) -> Relation | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM relations WHERE id = ?", (relation_id,)
            ).fetchone()
        return _load(Relation, row[0]) if row else None

    def list(self, investigation_id: str) -> list[Relation]:
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM relations WHERE investigation_id = ? ORDER BY created_at",
                (investigation_id,),
            ).fetchall()
        return [_load(Relation, row[0]) for row in rows]

    def list_for_entity(
        self, investigation_id: str, entity_id: str
    ) -> builtins.list[Relation]:
        """Return every relation touching `entity_id`, in either direction."""
        with self._db.connect() as connection:
            rows = connection.execute(
                "SELECT payload FROM relations WHERE investigation_id = ? "
                "AND (source = ? OR target = ?) ORDER BY created_at",
                (investigation_id, entity_id, entity_id),
            ).fetchall()
        return [_load(Relation, row[0]) for row in rows]

    def delete_for_investigation(self, investigation_id: str) -> int:
        with self._db.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM relations WHERE investigation_id = ?", (investigation_id,)
            )
        return int(cursor.rowcount)


class SQLiteAgentSessionRepository:
    """What agent mode did on an investigation, and the leads it left."""

    def __init__(self, database: Database) -> None:
        self._db = database

    def save(self, session: AgentSession) -> None:
        with self._db.connect() as connection:
            # The condition stands in for the foreign key this table cannot
            # have; see the migration.
            cursor = connection.execute(
                "INSERT OR REPLACE INTO agent_sessions (investigation_id, payload) "
                "SELECT id, ? FROM investigations WHERE id = ?",
                (_dump(session), session.investigation_id),
            )
        if not cursor.rowcount:
            raise StorageError(
                f"Cannot store an agent session: investigation "
                f"{session.investigation_id!r} does not exist"
            )

    def get(self, investigation_id: str) -> AgentSession | None:
        with self._db.connect() as connection:
            row = connection.execute(
                "SELECT payload FROM agent_sessions WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchone()
        return _load(AgentSession, row[0]) if row else None


class SQLiteStore:
    """Convenience facade bundling every repository over one database.

    Services should depend on the individual repository protocols; this exists
    so the CLI has a single object to construct.
    """

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.database = Database(database_path)
        self.engagements = SQLiteEngagementRepository(self.database)
        self.investigations = SQLiteInvestigationRepository(self.database)
        self.evidence = SQLiteEvidenceRepository(self.database)
        self.entities = SQLiteEntityRepository(self.database)
        self.relations = SQLiteRelationRepository(self.database)
        self.agent_sessions = SQLiteAgentSessionRepository(self.database)

    @property
    def database_path(self) -> Path:
        return self.database.path

    @property
    def schema_version(self) -> int:
        return self.database.schema_version

    @property
    def expected_schema_version(self) -> int:
        return SCHEMA_VERSION

    # -- Backwards-compatible helpers -------------------------------------
    # The CLI predates the repository split; these keep it working.

    def save_engagement(self, engagement: Engagement) -> None:
        self.engagements.save(engagement)

    def get_engagement(self, engagement_id: str) -> Engagement | None:
        return self.engagements.get(engagement_id)

    def list_engagements(self) -> list[Engagement]:
        return self.engagements.list()

    def save_investigation(self, investigation: Investigation) -> None:
        """Persist an investigation and everything hanging from it.

        The child records are written here rather than left to the caller
        because the alternative produced two disagreeing sources of truth: a
        run would finish with twenty-eight observations on the investigation
        object and an empty evidence table, so `investigate` reported a full
        graph and every later command read a nearly empty one. Both halves
        were individually correct, which is why it stayed invisible.

        Writes are idempotent (`INSERT OR REPLACE` keyed by id), so saving the
        same investigation twice is a no-op rather than a duplication.
        """
        self.investigations.save(investigation)

        for evidence in investigation.evidence:
            self.evidence.save(investigation.id, evidence)
        for entity in investigation.entities:
            self.entities.save(investigation.id, entity)
        for relation in investigation.relations:
            self.relations.save(investigation.id, relation)

    def get_investigation(self, investigation_id: str) -> Investigation | None:
        return self.investigations.get(investigation_id)

    def list_investigations(self) -> list[Investigation]:
        return self.investigations.list()
