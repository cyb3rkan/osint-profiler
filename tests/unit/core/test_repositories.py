"""Repository tests — referential integrity, scoping, cascades, migrations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from osint_profiler.core.models import (
    Confidence,
    Engagement,
    EngagementType,
    Entity,
    Evidence,
    EvidenceType,
    Investigation,
    Relation,
)
from osint_profiler.core.storage.migrations import (
    MIGRATIONS,
    SCHEMA_VERSION,
    SchemaVersionError,
    migrate,
)
from osint_profiler.core.storage.sqlite import Database, SQLiteStore, StorageError


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStore:
    return SQLiteStore(tmp_path / "repo.db")


@pytest.fixture
def seeded(store: SQLiteStore) -> tuple[SQLiteStore, str, str]:
    """A store holding one engagement and one investigation."""
    engagement = Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Owner",
    )
    store.engagements.save(engagement)
    investigation = Investigation(id="inv-1", engagement_id="eng-1", title="Case")
    store.investigations.save(investigation)
    return store, engagement.id, investigation.id


def _evidence(evidence_id: str = "ev-1", content_hash: str = "hash-1") -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="website",
        source_url="https://example.com/about",
        collector="web",
        content_hash=content_hash,
        data_type=EvidenceType.WEBSITE,
        raw_value="About Erkan",
        normalized_value="about erkan",
        confidence=Confidence(score=0.8),
    )


class TestReferentialIntegrity:
    """Records must not exist outside the authorization chain."""

    def test_investigation_requires_existing_engagement(self, store: SQLiteStore) -> None:
        """Regression: an orphan investigation used to be accepted silently."""
        with pytest.raises(StorageError, match="does not exist"):
            store.investigations.save(
                Investigation(id="inv-ghost", engagement_id="eng-missing", title="Ghost")
            )

    def test_evidence_requires_existing_investigation(self, store: SQLiteStore) -> None:
        with pytest.raises(StorageError, match="does not exist"):
            store.evidence.save("inv-missing", _evidence())

    def test_entity_requires_existing_investigation(self, store: SQLiteStore) -> None:
        with pytest.raises(StorageError, match="does not exist"):
            store.entities.save(
                "inv-missing",
                Entity(id="e-1", entity_type="person", name="X", confidence=Confidence(score=0.5)),
            )

    def test_relation_requires_existing_investigation(self, store: SQLiteStore) -> None:
        with pytest.raises(StorageError, match="does not exist"):
            store.relations.save(
                "inv-missing",
                Relation(
                    id="r-1",
                    source="a",
                    target="b",
                    relation_type="uses_alias",
                    confidence=Confidence(score=0.5),
                ),
            )

    def test_foreign_keys_are_enabled_on_every_connection(self, store: SQLiteStore) -> None:
        """SQLite defaults this pragma to off, and it is per-connection."""
        with store.database.connect() as connection:
            assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


class TestCascadeDeletion:
    """Deleting a record must not leave intelligence data orphaned."""

    def test_deleting_investigation_removes_its_intelligence(
        self, seeded: tuple[SQLiteStore, str, str]
    ) -> None:
        store, _, investigation_id = seeded
        store.evidence.save(investigation_id, _evidence())
        store.entities.save(
            investigation_id,
            Entity(id="e-1", entity_type="person", name="X", confidence=Confidence(score=0.5)),
        )
        store.relations.save(
            investigation_id,
            Relation(
                id="r-1",
                source="e-1",
                target="e-2",
                relation_type="uses_alias",
                confidence=Confidence(score=0.5),
            ),
        )

        assert store.investigations.delete(investigation_id) is True

        assert store.evidence.list(investigation_id) == []
        assert store.entities.list(investigation_id) == []
        assert store.relations.list(investigation_id) == []

    def test_deleting_engagement_removes_its_investigations(
        self, seeded: tuple[SQLiteStore, str, str]
    ) -> None:
        store, engagement_id, investigation_id = seeded
        store.evidence.save(investigation_id, _evidence())

        assert store.engagements.delete(engagement_id) is True

        assert store.investigations.get(investigation_id) is None
        assert store.evidence.list(investigation_id) == []

    def test_delete_reports_false_when_absent(self, store: SQLiteStore) -> None:
        assert store.engagements.delete("nope") is False
        assert store.investigations.delete("nope") is False


class TestScoping:
    """Repositories must not leak data across investigations."""

    def test_evidence_is_scoped_to_its_investigation(
        self, seeded: tuple[SQLiteStore, str, str]
    ) -> None:
        store, engagement_id, first = seeded
        second = Investigation(id="inv-2", engagement_id=engagement_id, title="Other")
        store.investigations.save(second)

        store.evidence.save(first, _evidence("ev-a", "hash-a"))
        store.evidence.save(second.id, _evidence("ev-b", "hash-b"))

        assert [e.id for e in store.evidence.list(first)] == ["ev-a"]
        assert [e.id for e in store.evidence.list(second.id)] == ["ev-b"]

    def test_investigations_filter_by_engagement(self, store: SQLiteStore) -> None:
        for suffix in ("a", "b"):
            store.engagements.save(
                Engagement(
                    id=f"eng-{suffix}",
                    engagement_type=EngagementType.SELF_ASSESSMENT,
                    name=f"E{suffix}",
                )
            )
            store.investigations.save(
                Investigation(id=f"inv-{suffix}", engagement_id=f"eng-{suffix}", title=f"C{suffix}")
            )

        assert [i.id for i in store.investigations.list(engagement_id="eng-a")] == ["inv-a"]
        assert len(store.investigations.list()) == 2


class TestEvidenceRepository:
    def test_round_trip_preserves_provenance(self, seeded: tuple[SQLiteStore, str, str]) -> None:
        store, _, investigation_id = seeded
        store.evidence.save(investigation_id, _evidence())

        loaded = store.evidence.get("ev-1")
        assert loaded is not None
        assert loaded.source_url == "https://example.com/about"
        assert loaded.collector == "web"
        assert loaded.content_hash == "hash-1"

    def test_find_by_hash_locates_duplicate(self, seeded: tuple[SQLiteStore, str, str]) -> None:
        """The same content collected twice is one observation."""
        store, _, investigation_id = seeded
        store.evidence.save(investigation_id, _evidence("ev-1", "shared-hash"))

        found = store.evidence.find_by_hash(investigation_id, "shared-hash")
        assert found is not None and found.id == "ev-1"

    def test_find_by_hash_does_not_cross_investigations(
        self, seeded: tuple[SQLiteStore, str, str]
    ) -> None:
        store, engagement_id, first = seeded
        other = Investigation(id="inv-2", engagement_id=engagement_id, title="Other")
        store.investigations.save(other)

        store.evidence.save(first, _evidence("ev-1", "shared-hash"))
        assert store.evidence.find_by_hash(other.id, "shared-hash") is None

    def test_find_by_hash_returns_none_when_absent(
        self, seeded: tuple[SQLiteStore, str, str]
    ) -> None:
        store, _, investigation_id = seeded
        assert store.evidence.find_by_hash(investigation_id, "nope") is None


class TestRelationRepository:
    def test_list_for_entity_matches_both_directions(
        self, seeded: tuple[SQLiteStore, str, str]
    ) -> None:
        store, _, investigation_id = seeded
        store.relations.save(
            investigation_id,
            Relation(
                id="r-out",
                source="person-1",
                target="alias-1",
                relation_type="uses_alias",
                confidence=Confidence(score=0.7),
            ),
        )
        store.relations.save(
            investigation_id,
            Relation(
                id="r-in",
                source="org-1",
                target="person-1",
                relation_type="employs",
                confidence=Confidence(score=0.7),
            ),
        )

        ids = {r.id for r in store.relations.list_for_entity(investigation_id, "person-1")}
        assert ids == {"r-out", "r-in"}

    def test_relation_evidence_ids_survive_round_trip(
        self, seeded: tuple[SQLiteStore, str, str]
    ) -> None:
        """Provenance is the point of a relation; it must persist."""
        store, _, investigation_id = seeded
        store.relations.save(
            investigation_id,
            Relation(
                id="r-1",
                source="a",
                target="b",
                relation_type="studied_at",
                confidence=Confidence(score=0.9),
                evidence_ids=["ev-1", "ev-2"],
            ),
        )

        loaded = store.relations.get("r-1")
        assert loaded is not None
        assert loaded.evidence_ids == ["ev-1", "ev-2"]


class TestMigrations:
    def test_fresh_database_is_at_current_version(self, store: SQLiteStore) -> None:
        assert store.schema_version == SCHEMA_VERSION
        assert len(MIGRATIONS) == SCHEMA_VERSION

    def test_migration_is_idempotent(self, tmp_path: Path) -> None:
        path = tmp_path / "again.db"
        SQLiteStore(path)
        reopened = SQLiteStore(path)
        assert reopened.schema_version == SCHEMA_VERSION

    def test_existing_data_survives_reopen(self, tmp_path: Path) -> None:
        path = tmp_path / "persist.db"
        first = SQLiteStore(path)
        first.engagements.save(
            Engagement(
                id="eng-1",
                engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
                name="RT",
                authorization_reference="SOW-1",
            )
        )

        reopened = SQLiteStore(path)
        loaded = reopened.engagements.get("eng-1")
        assert loaded is not None
        assert loaded.authorization_reference == "SOW-1"

    def test_newer_schema_is_refused(self, tmp_path: Path) -> None:
        """A database from a future build must not be silently downgraded."""
        path = tmp_path / "future.db"
        SQLiteStore(path)

        connection = sqlite3.connect(path)
        try:
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 5}")
            connection.commit()
        finally:
            connection.close()

        with pytest.raises(SchemaVersionError, match="newer than this build"):
            Database(path)

    def test_migrate_returns_current_version(self, tmp_path: Path) -> None:
        connection = sqlite3.connect(tmp_path / "m.db")
        try:
            assert migrate(connection) == SCHEMA_VERSION
        finally:
            connection.close()


class TestDatabaseFile:
    def test_nested_directory_is_created(self, tmp_path: Path) -> None:
        store = SQLiteStore(tmp_path / "nested" / "deeper" / "db.sqlite")
        assert store.database_path.exists()

    def test_bare_filename_does_not_raise(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A relative filename has no parent directory to create."""
        monkeypatch.chdir(tmp_path)
        assert SQLiteStore("local.db").database_path.exists()
