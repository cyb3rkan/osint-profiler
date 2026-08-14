"""Engagement service — creation, scope validation and lookup.

The engagement is the authorization boundary of the whole platform. Every
investigation runs inside one, and any target a collector is asked to touch is
checked against the engagement's scope before work begins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import ValidationError

from osint_profiler.core.models import Engagement, EngagementType


class EngagementError(ValueError):
    """Raised when an engagement request is invalid."""


class ScopeViolationError(EngagementError):
    """Raised when a target falls outside the engagement's authorized scope."""


@dataclass(slots=True)
class EngagementService:
    """In-memory service for engagement lifecycle operations.

    Persistence is layered on top by the repository (Phase 5); this service
    owns the rules, not the storage.
    """

    engagements: dict[str, Engagement] = field(default_factory=dict)

    def create_engagement(
        self,
        *,
        name: str,
        engagement_type: EngagementType,
        description: str | None = None,
        client: str | None = None,
        authorization_reference: str | None = None,
        allowed_sources: list[str] | None = None,
        starts_at: datetime | None = None,
        ends_at: datetime | None = None,
    ) -> Engagement:
        """Create a new engagement after validating input.

        Red-team engagements are refused without an authorization reference;
        the model enforces this, and the error is surfaced as EngagementError
        so callers deal with one exception type.
        """
        if not name.strip():
            raise EngagementError("Name is required")

        if engagement_type not in EngagementType:
            raise EngagementError("Unsupported engagement type")

        if starts_at and ends_at and ends_at < starts_at:
            raise EngagementError("Engagement window ends before it starts")

        normalized_sources = _normalize_sources(allowed_sources or [])

        try:
            engagement = Engagement(
                id=str(uuid4()),
                engagement_type=engagement_type,
                name=name.strip(),
                description=description.strip() if description and description.strip() else None,
                client=client.strip() if client and client.strip() else None,
                authorization_reference=(
                    authorization_reference.strip()
                    if authorization_reference and authorization_reference.strip()
                    else None
                ),
                allowed_sources=normalized_sources,
                starts_at=starts_at,
                ends_at=ends_at,
            )
        except ValidationError as exc:
            raise EngagementError(str(exc)) from exc

        self.engagements[engagement.id] = engagement
        return engagement

    def assert_in_scope(
        self,
        engagement: Engagement,
        target: str,
        *,
        now: datetime | None = None,
    ) -> None:
        """Raise if `target` may not be collected under this engagement.

        Two independent gates apply: the engagement must be active at `now`,
        and the target must match `allowed_sources`. An empty allowlist means
        "no source restriction declared" and is left permissive — the time
        window and engagement type still apply.
        """
        moment = now or datetime.now(UTC)

        if engagement.starts_at and moment < engagement.starts_at:
            raise ScopeViolationError(
                f"Engagement {engagement.id} has not started yet"
            )

        if engagement.ends_at and moment > engagement.ends_at:
            raise ScopeViolationError(
                f"Engagement {engagement.id} ended at {engagement.ends_at.isoformat()}"
            )

        if not engagement.allowed_sources:
            return

        if not _matches_any_source(target, engagement.allowed_sources):
            raise ScopeViolationError(
                f"Target {target!r} is not within the authorized scope of {engagement.id}"
            )

    def is_in_scope(
        self,
        engagement: Engagement,
        target: str,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Non-raising form of `assert_in_scope`."""
        try:
            self.assert_in_scope(engagement, target, now=now)
        except ScopeViolationError:
            return False
        return True

    def list_engagements(self) -> list[Engagement]:
        """Return all known engagements."""
        return list(self.engagements.values())

    def get_engagement(self, engagement_id: str) -> Engagement | None:
        """Return an engagement by identifier."""
        return self.engagements.get(engagement_id)


def _normalize_sources(sources: list[str]) -> list[str]:
    """Lowercase, strip and de-duplicate scope entries, preserving order."""
    seen: set[str] = set()
    normalized: list[str] = []
    for source in sources:
        cleaned = source.strip().lower().lstrip("*.")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


def _matches_any_source(target: str, allowed_sources: list[str]) -> bool:
    """Return True when `target` matches an allowed scope entry.

    A scope entry matches the host itself or any subdomain of it. Matching is
    done on label boundaries so that a lookalike host such as
    ``example.com.attacker.net`` is not treated as in-scope for
    ``example.com``.
    """
    host = _extract_host(target)
    if not host:
        return False

    return any(
        host == allowed or host.endswith(f".{allowed}")
        for allowed in allowed_sources
    )


def _extract_host(target: str) -> str:
    """Reduce a URL, email or bare host to a comparable hostname."""
    value = target.strip().lower()
    if not value:
        return ""

    if "://" in value:
        value = value.split("://", 1)[1]

    # Drop credentials, path, query and fragment.
    value = value.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in value:
        value = value.rsplit("@", 1)[1]

    # Drop the port, keeping bracketed IPv6 literals intact.
    if value.startswith("["):
        value = value.partition("]")[0].lstrip("[")
    elif ":" in value:
        value = value.split(":", 1)[0]

    return value.rstrip(".")
