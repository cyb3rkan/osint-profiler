"""The HTTP adapter (§56).

Two kinds of test here, and the second matters more than the first.

The ordinary kind checks that each route maps requests onto the core services
and turns their refusals into the right status codes.

The kind that justifies this phase checks that the adapter is *thin*. §1 makes
that immutable: business logic lives in `core/`, and CLI and web are both
adapters over it. The strongest available evidence is that the two interfaces
produce identical output from identical state — so `test_the_cli_and_the_api
_export_the_same_document` is the load-bearing test in this file. If it ever
fails, logic has leaked into an adapter.

The rest are about a self-hosted tool refusing to become an exposed one: no
CORS unless asked, no traceback in a response body, no database path handed to
a client.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from osint_profiler.api import create_app
from osint_profiler.cli.main import app as cli_app

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "api.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    yield database


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), base_url="http://127.0.0.1") as test_client:
        yield test_client


@pytest.fixture
def engagement_id(client: TestClient) -> str:
    response = client.post("/engagements", json={"name": "API test"})
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def investigation_id(client: TestClient, engagement_id: str) -> str:
    response = client.post(
        "/investigations",
        json={"engagement_id": engagement_id, "title": "Case"},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


@pytest.fixture
def seeded(client: TestClient, investigation_id: str) -> str:
    for seed_type, value in (
        ("full_name", "Erkan Şahin"),
        ("username", "erkanx99"),
        ("domain", "erkan.example"),
    ):
        response = client.post(
            f"/investigations/{investigation_id}/seeds",
            json={"seed_type": seed_type, "value": value},
        )
        assert response.status_code == 201, response.text
    return investigation_id


class TestTheAdapterIsThin:
    """§1, checked rather than asserted in a docstring."""

    def test_the_cli_and_the_api_export_the_same_document(
        self, client: TestClient, seeded: str
    ) -> None:
        """The whole architectural claim of this phase in one assertion.

        Both interfaces call `export_investigation` over the same store. If
        these documents ever diverge, one of the adapters has started deciding
        something, and §1 has been broken silently.
        """
        over_http = client.get(f"/investigations/{seeded}/export").json()

        result = CliRunner().invoke(cli_app, ["export", "-i", seeded])
        assert result.exit_code == 0, result.output
        from_cli = json.loads(result.stdout)

        # Only the timestamp may differ: the two exports ran seconds apart.
        over_http.pop("exported_at", None)
        from_cli.pop("exported_at", None)

        assert over_http == from_cli

    def test_the_api_holds_no_investigation_logic(self) -> None:
        """A structural check, so the rule survives someone in a hurry.

        Routes may call core services and shape responses. A route that
        imports an engine directly is doing analysis in the adapter.
        """
        import osint_profiler.api.routes.investigations as module

        source = Path(module.__file__).read_text(encoding="utf-8")

        for forbidden in ("ContradictionEngine", "GapEngine", "ExpansionEngine"):
            assert forbidden not in source, forbidden


class TestEngagementsGateInvestigations:
    """§8: work happens inside an authorization record or not at all."""

    def test_an_engagement_can_be_created_and_read_back(
        self, client: TestClient, engagement_id: str
    ) -> None:
        response = client.get(f"/engagements/{engagement_id}")

        assert response.status_code == 200
        assert response.json()["name"] == "API test"

    def test_an_investigation_needs_a_real_engagement(
        self, client: TestClient
    ) -> None:
        """The rule the core enforces, surfaced as 422 rather than accepted."""
        response = client.post(
            "/investigations",
            json={"engagement_id": "does-not-exist", "title": "Case"},
        )

        assert response.status_code == 422
        assert "detail" in response.json()

    def test_a_nameless_engagement_is_refused(self, client: TestClient) -> None:
        response = client.post("/engagements", json={"name": ""})

        assert response.status_code == 422

    def test_a_missing_engagement_is_404(self, client: TestClient) -> None:
        assert client.get("/engagements/nope").status_code == 404


class TestSeedsAndTheGate:
    def test_a_seed_is_normalised_by_the_core(
        self, client: TestClient, investigation_id: str
    ) -> None:
        """A profile URL and a bare handle are not two different usernames.

        The created resource is returned precisely because the stored value
        may differ from the submitted one.
        """
        response = client.post(
            f"/investigations/{investigation_id}/seeds",
            json={"seed_type": "username", "value": "  ErkanX99  "},
        )

        assert response.status_code == 201
        assert response.json()["value"] == "erkanx99"

    def test_a_malformed_seed_is_refused(
        self, client: TestClient, investigation_id: str
    ) -> None:
        response = client.post(
            f"/investigations/{investigation_id}/seeds",
            json={"seed_type": "email", "value": "not-an-email"},
        )

        assert response.status_code == 422

    def test_a_placeholder_is_refused_and_not_stored(
        self, client: TestClient, investigation_id: str
    ) -> None:
        path = f"/investigations/{investigation_id}/seeds"

        response = client.post(path, json={"seed_type": "city", "value": "<şehrin>"})

        assert response.status_code == 422
        assert "placeholder" in response.json()["detail"]
        assert client.get(path).json() == []

    def test_an_unknown_seed_type_is_refused(
        self, client: TestClient, investigation_id: str
    ) -> None:
        response = client.post(
            f"/investigations/{investigation_id}/seeds",
            json={"seed_type": "blood_type", "value": "O+"},
        )

        assert response.status_code == 422

    def test_seeds_are_listed_back(self, client: TestClient, seeded: str) -> None:
        response = client.get(f"/investigations/{seeded}/seeds")

        assert response.status_code == 200
        assert len(response.json()) == 3

    def test_a_strong_seed_set_opens_the_gate(
        self, client: TestClient, seeded: str
    ) -> None:
        body = client.get(f"/investigations/{seeded}/gate").json()

        assert body["opens_intelligence_mode"] is True
        assert body["explanation"]

    def test_a_weak_seed_set_closes_it_without_erroring(
        self, client: TestClient, investigation_id: str
    ) -> None:
        """A closed gate is a true answer to the question asked, not a fault.

        Returning 4xx here would make a client treat "these seeds identify too
        many people" as a broken request and retry it.
        """
        client.post(
            f"/investigations/{investigation_id}/seeds",
            json={"seed_type": "full_name", "value": "Mehmet Yılmaz"},
        )

        response = client.get(f"/investigations/{investigation_id}/gate")

        assert response.status_code == 200
        assert response.json()["opens_intelligence_mode"] is False

    def test_the_gate_says_what_would_help(
        self, client: TestClient, investigation_id: str
    ) -> None:
        assert client.get(f"/investigations/{investigation_id}/gate").json()[
            "would_help"
        ]


class TestMissingResources:
    @pytest.mark.parametrize(
        "path",
        [
            "/investigations/nope",
            "/investigations/nope/seeds",
            "/investigations/nope/gate",
            "/investigations/nope/export",
        ],
    )
    def test_an_unknown_investigation_is_404_everywhere(
        self, client: TestClient, path: str
    ) -> None:
        """Answered by one dependency, so a route added later cannot drift."""
        response = client.get(path)

        assert response.status_code == 404
        assert "detail" in response.json()


class TestExportOverHttp:
    def test_the_document_is_versioned(
        self, client: TestClient, seeded: str
    ) -> None:
        body = client.get(f"/investigations/{seeded}/export").json()

        assert body["kind"] == "osint-profiler.investigation"
        assert body["schema_version"]

    def test_masking_is_applied_when_asked(
        self, client: TestClient, seeded: str
    ) -> None:
        body = client.get(
            f"/investigations/{seeded}/export", params={"mask": "strict"}
        ).json()

        assert body["masking"]["policy"] == "strict"

    def test_the_document_states_its_masking_even_unmasked(
        self, client: TestClient, seeded: str
    ) -> None:
        """A consumer must never have to infer whether it holds masked data."""
        body = client.get(f"/investigations/{seeded}/export").json()

        assert body["masking"]["policy"] == "none"


class TestPrivacyOverHttp:
    def test_the_developer_promise_is_stated(self, client: TestClient) -> None:
        body = client.get("/privacy/disclosures").json()

        assert "sends nothing to its developers" in body["caveat"]

    def test_a_search_key_does_not_contradict_strict_local(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "test-key-not-real")

        body = client.get("/privacy/disclosures").json()

        assert body["privacy_mode"] == "strict_local"
        assert body["mode_is_contradicted"] is False
        assert "refuses cloud AI models" in body["summary"]

    def test_deleting_reports_what_it_removed(
        self, client: TestClient, seeded: str
    ) -> None:
        response = client.delete(f"/investigations/{seeded}")

        assert response.status_code == 200
        assert response.json()["deleted"] is True

    def test_a_plain_delete_does_not_claim_to_have_purged(
        self, client: TestClient, seeded: str
    ) -> None:
        """§52: rows leaving a query is not bytes leaving a file."""
        body = client.delete(f"/investigations/{seeded}").json()

        assert body["purged"] is False
        assert "may remain" in body["detail"]

    def test_a_purge_reports_the_stronger_guarantee(
        self, client: TestClient, seeded: str, isolated_database: Path
    ) -> None:
        body = client.delete(
            f"/investigations/{seeded}", params={"purge": "true"}
        ).json()

        assert body["purged"] is True
        assert b"erkanx99" not in isolated_database.read_bytes()

    def test_a_deleted_investigation_is_gone(
        self, client: TestClient, seeded: str
    ) -> None:
        client.delete(f"/investigations/{seeded}")

        assert client.get(f"/investigations/{seeded}").status_code == 404


class TestTheServerDoesNotExposeItself:
    """A local-first tool must not become a networked one by default."""

    def test_no_cors_headers_without_configuration(
        self, client: TestClient
    ) -> None:
        """The bundled frontend is same-origin and needs no grant. This server
        has no authentication, so an open CORS default would let any page a
        browser visits read the operator's investigations."""
        response = client.get(
            "/health", headers={"Origin": "https://evil.example"}
        )

        assert "access-control-allow-origin" not in response.headers

    def test_a_configured_origin_is_honoured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Opening CORS must remain possible — it just must be deliberate."""
        monkeypatch.setenv("OSINT_API_ALLOWED_ORIGINS", "https://ui.local")

        with TestClient(create_app(), base_url="http://127.0.0.1") as configured:
            response = configured.get(
                "/health", headers={"Origin": "https://ui.local"}
            )

        assert response.headers.get("access-control-allow-origin") == "https://ui.local"

    def test_health_reports_the_privacy_mode(self, client: TestClient) -> None:
        """The first thing an operator checks, without an investigation."""
        body = client.get("/health").json()

        assert body["status"] == "ok"
        assert body["privacy_mode"]


class TestFailuresDoNotDescribeThemselves:
    """§55 established that a traceback leaks the installation's own paths.
    Over HTTP the response travels further than a terminal does."""

    def test_an_unhandled_error_returns_a_reference_not_a_traceback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        application = create_app()

        @application.get("/boom")
        def boom() -> None:
            raise RuntimeError("secret internal detail")

        with TestClient(
            application, base_url="http://127.0.0.1", raise_server_exceptions=False
        ) as broken:
            response = broken.get("/boom")

        assert response.status_code == 500
        detail = response.json()["detail"]
        assert "secret internal detail" not in detail
        assert re.search(r"request [0-9a-f]{12}", detail)

    def test_an_unopenable_database_does_not_leak_its_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unlike the CLI, whose reader configured the path themselves."""
        corrupt = tmp_path / "corrupt.db"
        corrupt.write_bytes(b"not a database")
        monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{corrupt}")

        with TestClient(
            create_app(), base_url="http://127.0.0.1", raise_server_exceptions=False
        ) as broken:
            response = broken.get("/engagements")

        assert response.status_code == 503
        assert str(corrupt) not in response.text


class TestTheServeCommandDefaultsToLoopback:
    """The binding default is a security decision, not a convenience.

    This process holds one person's investigation of another and has no
    authentication of its own, so the default must be unreachable from the
    network — and an operator who overrides it must be told what they did.
    """

    def test_the_default_host_is_loopback(self) -> None:
        from osint_profiler.cli.serve import DEFAULT_HOST

        assert DEFAULT_HOST == "127.0.0.1"

    def test_the_help_states_the_server_is_unauthenticated(self) -> None:
        """An operator deciding where to bind needs this before they decide."""
        result = CliRunner().invoke(cli_app, ["serve", "--help"])
        output = " ".join(result.output.split())

        assert result.exit_code == 0
        assert "no login" in output
        assert "anyone who can reach the port" in output.lower()

    def test_binding_to_every_interface_warns_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not refused — an operator may have a reason — but never quiet."""
        started: dict[str, object] = {}

        def fake_run(_app: str, **kwargs: object) -> None:
            started.update(kwargs)

        import uvicorn

        monkeypatch.setattr(uvicorn, "run", fake_run)

        result = CliRunner().invoke(cli_app, ["serve", "--host", "0.0.0.0"])
        output = " ".join(result.output.split())

        assert "any interface" in output
        assert "no authentication" in output
        assert "add its origin to OSINT_API_ALLOWED_ORIGINS" in output
        assert started["host"] == "0.0.0.0"

    def test_the_default_binding_does_not_warn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A warning that fires on the safe path stops being read."""
        import uvicorn

        monkeypatch.setattr(uvicorn, "run", lambda _app, **kwargs: None)

        result = CliRunner().invoke(cli_app, ["serve"])

        assert "any interface" not in " ".join(result.output.split())
        assert "OSINT_API_ALLOWED_ORIGINS" not in result.output
