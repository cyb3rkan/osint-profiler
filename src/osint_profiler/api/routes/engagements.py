"""Engagement routes.

§8: an investigation exists inside an authorization record or it does not
exist. That rule lives in `core.engagement.service`; this module converts it
into status codes.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from osint_profiler.api.deps import Store
from osint_profiler.api.schemas import CreateEngagement, EngagementOut
from osint_profiler.core.engagement.service import EngagementError, EngagementService
from osint_profiler.core.models import Engagement

router = APIRouter(prefix="/engagements", tags=["engagements"])


def _out(engagement: Engagement) -> EngagementOut:
    return EngagementOut(
        id=engagement.id,
        name=engagement.name,
        engagement_type=engagement.engagement_type,
        client=engagement.client,
        authorization_reference=engagement.authorization_reference,
        allowed_sources=list(engagement.allowed_sources),
        created_at=engagement.created_at,
    )


@router.post("", response_model=EngagementOut, status_code=status.HTTP_201_CREATED)
def create_engagement(body: CreateEngagement, store: Store) -> EngagementOut:
    """Open an engagement.

    A rejection here is a 422: the service validates the *content* of an
    authorization record, so a refusal means the client sent something that
    cannot be an engagement, not that the request was malformed HTTP.
    """
    try:
        engagement = EngagementService().create_engagement(
            name=body.name,
            engagement_type=body.engagement_type,
            description=body.description,
            client=body.client,
            authorization_reference=body.authorization_reference,
            allowed_sources=body.allowed_sources or None,
        )
    except EngagementError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    store.save_engagement(engagement)
    return _out(engagement)


@router.get("", response_model=list[EngagementOut])
def list_engagements(store: Store) -> list[EngagementOut]:
    return [_out(item) for item in store.list_engagements()]


@router.get("/{engagement_id}", response_model=EngagementOut)
def get_engagement(engagement_id: str, store: Store) -> EngagementOut:
    engagement = store.get_engagement(engagement_id)
    if engagement is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No engagement {engagement_id}",
        )
    return _out(engagement)
