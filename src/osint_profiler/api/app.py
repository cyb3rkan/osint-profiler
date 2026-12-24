"""The FastAPI application.

Three decisions are load-bearing, and all three are about a self-hosted tool
refusing to become an exposed one.

**It binds to loopback and says so.** This process holds one person's
investigation of another person. A default that listened on every interface
would put that on the operator's network the moment they started it, and
"it defaulted to that" is not a defence anyone can offer the subject.

**CORS is closed by default.** The web frontend (§57+) is served from this
same origin, so it needs no cross-origin grant. Opening CORS is therefore a
deliberate act by an operator who has a reason, configured through
`OSINT_API_ALLOWED_ORIGINS`, never a convenience left on.

**It answers only to its own names.** Neither of the above survives DNS
rebinding, where a hostile page makes its own domain resolve to this machine.
`HostGuard` refuses any Host that is not loopback or an allowed origin's.

**Unhandled exceptions do not describe themselves.** §55 established that a
traceback leaks the installation's own paths; over HTTP it would travel
further than a terminal. The client gets a request id, the operator gets the
detail in their own logs.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from osint_profiler import __version__
from osint_profiler.api.host_guard import HostGuard, hosts_of
from osint_profiler.api.routes import agent, engagements, investigations, reports
from osint_profiler.config import get_settings

logger = logging.getLogger("osint_profiler.api")

DESCRIPTION = """\
HTTP adapter over the OSINT Profiler core engine.

Every endpoint here is a thin wrapper: the investigation logic lives in the
core and is shared with the command line, so a result fetched over HTTP and
one printed by the CLI are produced by the same code.

This server is intended to run on the operator's own machine. It has no
authentication of its own and must not be exposed to a network without one.
"""


def create_app() -> FastAPI:
    """Build the application.

    A factory rather than a module-level instance so tests can construct an
    app against their own configuration without the import order deciding it
    for them.
    """
    settings = get_settings()

    app = FastAPI(
        title="OSINT Profiler",
        description=DESCRIPTION,
        version=__version__,
    )

    origins = _configured_origins(settings)
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type"],
        )
    # Added last so it runs first, before CORS answers a preflight.
    app.add_middleware(HostGuard, allowed=hosts_of(origins))

    app.include_router(engagements.router)
    app.include_router(investigations.router)
    app.include_router(agent.router)
    app.include_router(reports.router)

    _mount_frontend(app)

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, Any]:
        """Liveness, and the two facts an operator checks first."""
        return {
            "status": "ok",
            "version": __version__,
            "privacy_mode": settings.privacy_mode.value,
        }

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Answer 422 even when the rejected value cannot be written as JSON.

        The usual answer quotes the input. Python reads NaN from a request
        body and refuses to write it back, which turned a refusal into a 500.
        """
        try:
            return await request_validation_exception_handler(request, exc)
        except ValueError:
            errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
            return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        """Answer 500 without describing the failure to the caller.

        The request id is the join: the client can quote it, and the operator
        can find the traceback in their own log. Returning the exception text
        instead would put source paths and internal structure into a response
        that may be proxied, cached, or read by someone who is not the
        operator.
        """
        request_id = uuid.uuid4().hex[:12]
        logger.exception(
            "unhandled error %s on %s %s", request_id, request.method, request.url.path
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Internal error (request {request_id})"},
        )

    return app


def _mount_frontend(app: FastAPI) -> None:
    """Serve the browser interface from this same origin (§57).

    Same-origin is the point rather than a convenience: the page needs no CORS
    grant, so the API's allow-list can stay empty, and there is no second host
    an operator has to trust. The assets are plain files with no build step and
    no external references — nothing is fetched from a CDN, which would tell
    that CDN every time a case is opened.

    Missing assets are not an error. The API is usable on its own, and an
    operator who installed only the server should not have it refuse to start
    because a directory of HTML is absent.
    """
    static = Path(__file__).parent / "static"
    if not static.is_dir():  # pragma: no cover - only in a partial install
        return

    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static / "index.html")


def _configured_origins(settings: Any) -> list[str]:
    """Read the CORS allow-list, defaulting to nothing.

    Read defensively: the setting is new, and an older `.env` that predates it
    should start the server rather than fail to import.
    """
    raw = getattr(settings, "api_allowed_origins", "") or ""
    return [origin.strip() for origin in raw.split(",") if origin.strip()]
