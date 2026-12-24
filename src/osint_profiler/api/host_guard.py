"""Answering only to this server's own names.

Loopback binding and closed CORS both trust the browser's idea of an origin,
and DNS rebinding changes that idea: a hostile page points its own domain at
127.0.0.1, and the browser lets it talk to this server as itself. The Host
header is what still gives it away, because a page cannot set it.

So this is an allow-list, like the rest of the platform's network rules. The
loopback names are always on it, and an origin the operator put in
`OSINT_API_ALLOWED_ORIGINS` adds its host. Ports are not compared: a rebound
page is recognized by its name. A `*` there opens CORS and names no host, so
it opens nothing here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

#: A Host header in full: a bracketed IPv6 address or a name, then maybe a
#: port. Anything that needs more interpretation than this is refused.
_HOST = re.compile(r"(?:\[([0-9a-f:.]+)\]|([a-z0-9._-]+))(?::[0-9]{1,5})?", re.IGNORECASE)


def hosts_of(origins: Iterable[str]) -> frozenset[str]:
    """The host each origin names. One that is not a URL names none."""
    found = set()
    for origin in origins:
        try:
            host = urlsplit(origin).hostname
        except ValueError:
            continue
        if host and host != "*":
            found.add(host)
    return frozenset(found)


class HostGuard:
    """Refuses a request addressed to a name this server does not have."""

    def __init__(self, app: ASGIApp, *, allowed: frozenset[str] = frozenset()) -> None:
        self.app = app
        self.allowed = LOOPBACK_HOSTS | allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or self._is_ours(Headers(scope=scope)):
            await self.app(scope, receive, send)
            return
        refusal = JSONResponse(
            status_code=421,
            content={
                "detail": (
                    "This server does not answer to that host name. If it is yours, "
                    "add its origin to OSINT_API_ALLOWED_ORIGINS."
                )
            },
        )
        await refusal(scope, receive, send)

    def _is_ours(self, headers: Headers) -> bool:
        values = headers.getlist("host")
        match = _HOST.fullmatch(values[0]) if len(values) == 1 else None
        return match is not None and (match[1] or match[2]).lower() in self.allowed
