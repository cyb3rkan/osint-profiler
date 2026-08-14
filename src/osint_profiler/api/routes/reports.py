"""Reporting routes: the export document, and where data goes.

Both are pure reads. Neither derives anything of its own — the export is the
same `export_investigation` the CLI calls, so a document fetched over HTTP and
one written by `osint-profiler export` are the same document.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, status

from osint_profiler.api.deps import CurrentInvestigation, Store
from osint_profiler.config import get_settings
from osint_profiler.core.collectors.factory import build_registry
from osint_profiler.core.privacy import describe_disclosures
from osint_profiler.core.providers.ai.factory import available_provider_names as ai_names
from osint_profiler.core.providers.search.factory import available_provider_names
from osint_profiler.core.reporting import (
    ExportOptions,
    MaskPolicy,
    build_dashboard,
    export_investigation,
)

router = APIRouter(tags=["reports"])


@router.get("/investigations/{investigation_id}/export")
def export(
    investigation: CurrentInvestigation,
    store: Store,
    mask: MaskPolicy = Query(
        default=MaskPolicy.NONE,
        description="Masking policy applied before the document leaves this process.",
    ),
) -> dict[str, Any]:
    """Return the investigation as the versioned export document.

    The masking policy is a query parameter with an explicit default rather
    than an implied one, because a caller who does not think about masking
    should get the same document the CLI gives them — and the document states
    its own policy either way, so a consumer never has to infer it.
    """
    evidence = store.evidence.list(investigation.id)
    entities = store.entities.list(investigation.id)
    relations = store.relations.list(investigation.id)

    dashboard = build_dashboard(
        investigation,
        evidence=evidence,
        entities=entities,
        relations=relations,
        known_collectors=build_registry(investigation.depth).names(),
    )

    return export_investigation(
        dashboard,
        evidence=evidence,
        entities=entities,
        relations=relations,
        options=ExportOptions(policy=mask),
    )


@router.get("/privacy/disclosures")
def disclosures() -> dict[str, Any]:
    """Report which third parties this configuration exposes data to (§52).

    Not scoped to an investigation: it describes the running process, and an
    operator deciding whether to start a run needs the answer before there is
    an investigation to ask about.
    """
    settings = get_settings()
    report = describe_disclosures(
        settings,
        search_ready=bool(available_provider_names()),
        ai_ready=bool(ai_names()),
    )

    return {
        "privacy_mode": report.mode.value,
        "mode_is_contradicted": report.mode_is_contradicted,
        "is_local_only": report.is_local_only,
        "summary": report.summary(),
        "caveat": report.caveat(),
        "disclosures": [
            {
                "destination": item.destination.value,
                "via": item.via,
                "what": item.what,
            }
            for item in report.disclosures
        ],
    }


@router.delete(
    "/investigations/{investigation_id}",
    status_code=status.HTTP_200_OK,
)
def delete_investigation(
    investigation: CurrentInvestigation,
    store: Store,
    purge: bool = Query(
        default=False,
        description="Rewrite the database so the bytes are unrecoverable.",
    ),
) -> dict[str, Any]:
    """Erase an investigation (§52).

    Exposed over HTTP because an operator who collected through this API needs
    to be able to destroy through it too — a platform whose deletion is only
    reachable from another interface is one where deletion does not happen.

    `purge` is opt-in and its guarantee is reported rather than assumed: a
    plain delete leaves the bytes in the file, and the response says so.
    """
    from osint_profiler.cli._context import database_path
    from osint_profiler.core.privacy import erase_investigation

    result = erase_investigation(
        store,
        investigation.id,
        purge=purge,
        database_path=database_path(get_settings().database_url) if purge else None,
    )

    if not result.found:
        # The dependency already answered 404 for a missing investigation, so
        # reaching here means it vanished between the two reads.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=result.describe()
        )

    return {
        "deleted": True,
        "purged": result.purged,
        "evidence": result.evidence,
        "entities": result.entities,
        "relations": result.relations,
        "detail": result.describe(),
    }
