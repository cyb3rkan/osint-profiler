"""Suite-wide guards.

Unit tests must cost nothing and must not depend on the network, a real API
key, or anyone's live account. Both are easy to violate by accident — a
missing `respx.mock` decorator is enough — so they are enforced here rather
than left to reviewer attention.
"""

from __future__ import annotations

import os
import socket
import sqlite3
from collections.abc import Iterator
from typing import Any

import pytest

#: Credentials that must never leak from a developer's shell into the suite.
_PROVIDER_KEYS = (
    "BRAVE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
)


#: Variables that make Rich emit ANSI escapes even when its output is not a
#: terminal. Modern terminals set these, and a great many CLI tests match on
#: rendered text — `Created engagement (\S+)` does not match once the id is
#: wrapped in colour codes.
_COLOUR_FORCING = ("FORCE_COLOR", "COLORTERM", "CLICOLOR_FORCE")


@pytest.fixture(autouse=True)
def no_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide real API keys from tests.

    A test that passes only because the developer happens to have a key
    configured is a test that fails in CI and on every other machine.
    """
    for name in _PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)


def pytest_configure(config: pytest.Config) -> None:
    """Keep the developer's terminal out of the assertions.

    Found while adding the deployment tests: the suite failed with 238 errors
    in one shell and passed in another, because that shell exported
    FORCE_COLOR=3. Rich honoured it, wrote ANSI escapes into captured output,
    and every CLI test matching on rendered text stopped matching.

    Nothing was wrong with the code, which is exactly the problem — a suite
    whose result depends on an ambient variable cannot be trusted to mean what
    it says, in either direction.

    This is a hook rather than a fixture because the CLI modules build their
    `Console` at import time, which happens during collection — before any
    fixture has run. Setting it here is the last point that is still early
    enough.
    """
    del config
    for name in _COLOUR_FORCING:
        os.environ.pop(name, None)
    # Honoured by Rich in the other direction, so the rendering is
    # deterministic regardless of what else the environment sets.
    os.environ["NO_COLOR"] = "1"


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


@pytest.fixture
def freed_pages_keep_their_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn `secure_delete` off, whatever this SQLite was built with.

    Ubuntu's build overwrites deleted rows by default and most others do not,
    so what a plain delete leaves behind is not the platform's to promise. A
    purge must work where the bytes do stay, and only there can a test show
    that it was the purge that removed them.
    """
    connect = sqlite3.connect

    def without_secure_delete(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = connect(*args, **kwargs)
        connection.execute("PRAGMA secure_delete = OFF")
        return connection

    monkeypatch.setattr(sqlite3, "connect", without_secure_delete)
