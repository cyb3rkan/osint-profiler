"""Unit tests for the SQLite persistence store."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from osint_profiler.core.models import (
    Engagement,
    EngagementType,
    Investigation,
    InvestigationDepth,
)
from osint_profiler.core.storage.sqlite import SQLiteStore


def test_sqlite_store_persists_engagements_and_investigations(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.db")

    engagement = Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Self Assessment",
        description="Persisted engagement",
    )
    investigation = Investigation(id="inv-1", engagement_id=engagement.id, title="Persisted")

    store.save_engagement(engagement)
    store.save_investigation(investigation)

    persisted_engagements = store.list_engagements()
    persisted_investigations = store.list_investigations()

    assert len(persisted_engagements) == 1
    assert persisted_engagements[0].name == "Self Assessment"
    assert len(persisted_investigations) == 1
    assert persisted_investigations[0].title == "Persisted"
    assert store.get_investigation("inv-1") is not None


def test_authorization_survives_round_trip(tmp_path: Path) -> None:
    """Regression: authorization data must not be dropped on save.

    An earlier version persisted only a subset of columns, so a red-team
    engagement could not be read back at all — its authorization reference was
    lost and model validation then rejected it.
    """
    store = SQLiteStore(tmp_path / "authz.db")

    engagement = Engagement(
        id="eng-rt",
        engagement_type=EngagementType.AUTHORIZED_RED_TEAM,
        name="Client Assessment",
        client="Example Corp",
        authorization_reference="SOW-2026-014",
        allowed_sources=["example.com"],
        starts_at=datetime(2026, 1, 1, tzinfo=UTC),
        ends_at=datetime(2026, 12, 31, tzinfo=UTC),
    )
    store.save_engagement(engagement)

    loaded = store.get_engagement("eng-rt")
    assert loaded is not None
    assert loaded.authorization_reference == "SOW-2026-014"
    assert loaded.client == "Example Corp"
    assert loaded.allowed_sources == ["example.com"]
    assert loaded.starts_at == engagement.starts_at
    assert loaded.ends_at == engagement.ends_at


def test_get_engagement_returns_none_when_missing(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "empty.db")
    assert store.get_engagement("nope") is None


def test_investigation_depth_round_trips_as_enum(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "depth.db")
    store.save_engagement(
        Engagement(
            id="eng-1",
            engagement_type=EngagementType.SELF_ASSESSMENT,
            name="Owner",
        )
    )
    investigation = Investigation(
        id="inv-deep",
        engagement_id="eng-1",
        title="Deep run",
        depth=InvestigationDepth.DEEP,
    )
    store.save_investigation(investigation)

    loaded = store.get_investigation("inv-deep")
    assert loaded is not None
    assert loaded.depth is InvestigationDepth.DEEP
