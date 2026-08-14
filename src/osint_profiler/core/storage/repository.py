"""Repository interfaces for domain persistence.

These protocols are what the core services depend on. SQLite is one
implementation; swapping in PostgreSQL later means writing new classes that
satisfy these protocols, not touching the services.
"""

from __future__ import annotations

import builtins
from typing import Protocol

from osint_profiler.core.models import (
    Engagement,
    Entity,
    Evidence,
    Investigation,
    Relation,
)


class EngagementRepository(Protocol):
    """Storage for engagements — the authorization records."""

    def save(self, engagement: Engagement) -> None: ...

    def get(self, engagement_id: str) -> Engagement | None: ...

    def list(self) -> list[Engagement]: ...

    def delete(self, engagement_id: str) -> bool: ...


class InvestigationRepository(Protocol):
    """Storage for investigations and their lifecycle state."""

    def save(self, investigation: Investigation) -> None: ...

    def get(self, investigation_id: str) -> Investigation | None: ...

    def list(self, *, engagement_id: str | None = None) -> list[Investigation]: ...

    def delete(self, investigation_id: str) -> bool: ...


class EvidenceRepository(Protocol):
    """Storage for evidence collected during an investigation."""

    def save(self, investigation_id: str, evidence: Evidence) -> None: ...

    def get(self, evidence_id: str) -> Evidence | None: ...

    def list(self, investigation_id: str) -> list[Evidence]: ...

    def find_by_hash(self, investigation_id: str, content_hash: str) -> Evidence | None: ...

    def delete_for_investigation(self, investigation_id: str) -> int: ...


class EntityRepository(Protocol):
    """Storage for resolved entities."""

    def save(self, investigation_id: str, entity: Entity) -> None: ...

    def get(self, entity_id: str) -> Entity | None: ...

    def list(self, investigation_id: str) -> list[Entity]: ...

    def delete_for_investigation(self, investigation_id: str) -> int: ...


class RelationRepository(Protocol):
    """Storage for evidence-backed relations between entities."""

    def save(self, investigation_id: str, relation: Relation) -> None: ...

    def get(self, relation_id: str) -> Relation | None: ...

    def list(self, investigation_id: str) -> builtins.list[Relation]: ...

    def list_for_entity(
        self, investigation_id: str, entity_id: str
    ) -> builtins.list[Relation]: ...

    def delete_for_investigation(self, investigation_id: str) -> int: ...
