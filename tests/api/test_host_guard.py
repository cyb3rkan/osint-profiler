"""The API answers only to its own names (DNS rebinding).

A page the operator visits can point its own domain at 127.0.0.1. The browser
then treats this server as that page's origin, so neither CORS nor loopback
binding stops it reading a case or starting a paid agent run. What it cannot
do is change the Host header, which still carries the page's domain.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from osint_profiler.api import create_app

pytestmark = pytest.mark.security


@pytest.fixture(autouse=True)
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{tmp_path / 'host.db'}")
    monkeypatch.setenv(
        "OSINT_API_ALLOWED_ORIGINS", "https://ui.example:8443, http://192.168.1.5:8000, *, junk"
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), base_url="http://127.0.0.1:8000") as test_client:
        yield test_client


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "127.0.0.1:8000",
        "localhost:9999",
        "LocalHost",
        "[::1]:8000",
        "[::1]",
        "ui.example",
        "UI.example:8443",
        "192.168.1.5:8000",
    ],
)
def test_its_own_names_are_answered(client: TestClient, host: str) -> None:
    assert client.get("/health", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "evil.example:8000",
        "localhost.evil.example",
        "127.0.0.1.evil.example",
        "evil.example.localhost",
        "sub.ui.example",
        "192.168.1.6:8000",
        "0.0.0.0:8000",
        "localhost@evil.example",
        "localhost, evil.example",
        "[::1].evil.example",
        "[::1",
        "::1",
        "localhost:evil",
        "*",
        "junk",
        "",
    ],
)
def test_any_other_name_is_refused(client: TestClient, host: str) -> None:
    response = client.get("/health", headers={"Host": host})

    assert response.status_code == 421
    assert "OSINT_API_ALLOWED_ORIGINS" in response.text


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/"),
        ("GET", "/static/app.js"),
        ("GET", "/engagements"),
        ("POST", "/investigations/x/agent"),
        ("DELETE", "/investigations/x"),
        ("OPTIONS", "/engagements"),
        ("GET", "/no-such-page"),
    ],
)
def test_every_route_is_covered(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path, headers={"Host": "evil.example"})

    assert response.status_code == 421


def test_nothing_is_changed_by_a_refused_request(client: TestClient) -> None:
    client.post("/engagements", json={"name": "x"}, headers={"Host": "evil.example"})

    assert client.get("/engagements").json() == []


def test_two_host_headers_are_refused(client: TestClient) -> None:
    """Which of the two a proxy believed is not something to guess about."""
    response = client.get("/health", headers=[("Host", "localhost"), ("Host", "evil.example")])

    assert response.status_code == 421
