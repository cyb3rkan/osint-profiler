"""Investigation, seed and gate routes.

The lifecycle rules are `core.investigation.service`'s; the seed rules are
`core.seed.service`'s; the gate is `core.scoring.seed_strength`'s. This module
decides only which status code each refusal becomes.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from osint_profiler.api.deps import CurrentInvestigation, Store
from osint_profiler.api.schemas import (
    AddSeed,
    CreateInvestigation,
    GateOut,
    InvestigationOut,
    SeedOut,
)
from osint_profiler.core.investigation.service import (
    InvestigationError,
    InvestigationService,
)
from osint_profiler.core.models import Investigation, Seed
from osint_profiler.core.scoring.seed_strength import SeedStrengthScorer
from osint_profiler.core.seed.service import SeedError, SeedService

router = APIRouter(prefix="/investigations", tags=["investigations"])


def _out(investigation: Investigation) -> InvestigationOut:
    return InvestigationOut(
        id=investigation.id,
        engagement_id=investigation.engagement_id,
        title=investigation.title,
        depth=investigation.depth,
        status=investigation.status,
        seed_count=len(investigation.seeds),
        created_at=investigation.created_at,
    )


def _seed_out(seed: Seed) -> SeedOut:
    return SeedOut(id=seed.id, seed_type=seed.seed_type, value=seed.value)


@router.post("", response_model=InvestigationOut, status_code=status.HTTP_201_CREATED)
def create_investigation(body: CreateInvestigation, store: Store) -> InvestigationOut:
    """Open an investigation inside an existing engagement.

    The service is given the set of real engagement ids rather than trusting
    the one in the body, so an investigation cannot be attached to an
    authorization record that was never created (§8).
    """
    known = {engagement.id for engagement in store.list_engagements()}
    try:
        investigation = InvestigationService(
            known_engagement_ids=known
        ).create_investigation(
            engagement_id=body.engagement_id,
            title=body.title,
            depth=body.depth,
        )
    except InvestigationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    store.save_investigation(investigation)
    return _out(investigation)


@router.get("", response_model=list[InvestigationOut])
def list_investigations(
    store: Store, engagement_id: str | None = None
) -> list[InvestigationOut]:
    items = store.list_investigations()
    if engagement_id is not None:
        items = [i for i in items if i.engagement_id == engagement_id]
    return [_out(item) for item in items]


@router.get("/{investigation_id}", response_model=InvestigationOut)
def get_investigation(investigation: CurrentInvestigation) -> InvestigationOut:
    return _out(investigation)


@router.get("/{investigation_id}/seeds", response_model=list[SeedOut])
def list_seeds(investigation: CurrentInvestigation) -> list[SeedOut]:
    return [_seed_out(seed) for seed in investigation.seeds]


@router.post(
    "/{investigation_id}/seeds",
    response_model=SeedOut,
    status_code=status.HTTP_201_CREATED,
)
def add_seed(
    body: AddSeed, investigation: CurrentInvestigation, store: Store
) -> SeedOut:
    """Add a seed, rejecting anything malformed for its type.

    The service normalises as well as validates — a URL and a bare handle are
    not stored as two different usernames — so the seed that comes back may
    not be byte-identical to the one sent. That is deliberate and is why the
    created resource is returned rather than an empty 201.
    """
    service = SeedService(seeds=list(investigation.seeds))
    try:
        seed = service.create_seed(seed_type=body.seed_type, value=body.value)
    except SeedError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    investigation.seeds.append(seed)
    store.save_investigation(investigation)
    return _seed_out(seed)


@router.get("/{investigation_id}/gate", response_model=GateOut)
def check_gate(investigation: CurrentInvestigation) -> GateOut:
    """Report whether these seeds are distinctive enough to search on (§12).

    A closed gate is a 200, not an error. The client asked a question and got
    a true answer; refusing the *run* is what the gate does, and that belongs
    to the run endpoint rather than to this one.
    """
    result = SeedStrengthScorer().score(list(investigation.seeds))

    return GateOut(
        opens_intelligence_mode=result.opens_intelligence_mode,
        score=round(result.score, 3),
        level=result.strength.value,
        explanation=" ".join(result.reasons),
        would_help=list(result.missing_useful_seeds),
    )
