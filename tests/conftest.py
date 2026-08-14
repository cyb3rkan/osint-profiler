"""Suite-wide guards.

Unit tests must cost nothing and must not depend on the network, a real API
key, or anyone's live account. Both are easy to violate by accident — a
missing `respx.mock` decorator is enough — so they are enforced here rather
than left to reviewer attention.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import Any

import pytest

#: Credentials that must never leak from a developer's shell into the suite.
_PROVIDER_KEYS = (
    "BRAVE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
)


@pytest.fixture(autouse=True)
def no_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide real API keys from tests.

    A test that passes only because the developer happens to have a key
    configured is a test that fails in CI and on every other machine.
    """
    for name in _PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_outbound_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Fail loudly if a test tries to resolve or reach an external host.

    Hooked at name resolution rather than at `socket.connect`, because
    asyncio's own event loop opens loopback sockets for its internal wakeup
    pipe and blocking those breaks every async test.

    respx intercepts httpx above the transport, so mocked tests never get
    here. Anything that does has escaped its mock and would make a live
    request — slow, flaky, and in this project potentially aimed at a real
    person's data.
    """
    real_getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        if host in ("localhost", "127.0.0.1", "::1", None, ""):
            return real_getaddrinfo(host, port, *args, **kwargs)
        raise RuntimeError(
            f"Unit tests must not reach the network (attempted {host!r}:{port!r}). "
            "Mock the transport with respx, or move this to an integration test."
        )

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield
