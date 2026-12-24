"""Agent mode over HTTP: start, read the trace, decide on leads, resume.

The rules themselves are tested through the command line, which runs the same
code. What is tested here is that this interface offers no way around them.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import respx
from fastapi.testclient import TestClient

from osint_profiler.api import create_app
from osint_profiler.core.investigation import agent_session
from osint_profiler.core.providers.ai.conversation import ConverseResponse
from osint_profiler.core.providers.ai.mock import MockAIProvider
from osint_profiler.core.storage.sqlite import SQLiteStore
from tests.unit._agent_run import Overreaching, fetched, stubbed_github

pytestmark = pytest.mark.integration

SEEDS = (("full_name", "Erkan Şahin"), ("username", "erkanx99"), ("domain", "erkan.example"))


@pytest.fixture(autouse=True)
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "agent.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{path}")
    for name in ("OSINT_PRIVACY_MODE", "OSINT_AI_PROVIDER", "OSINT_MAX_COST"):
        monkeypatch.delenv(name, raising=False)
    return path


@pytest.fixture(autouse=True)
def github(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    with stubbed_github(monkeypatch) as router:
        yield router


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), base_url="http://127.0.0.1") as test_client:
        yield test_client


@pytest.fixture
def case(client: TestClient) -> str:
    engagement = client.post("/engagements", json={"name": "Agent"}).json()["id"]
    created = client.post("/investigations", json={"engagement_id": engagement, "title": "Case"})
    path = f"/investigations/{created.json()['id']}"
    for seed_type, value in SEEDS:
        assert client.post(
            f"{path}/seeds", json={"seed_type": seed_type, "value": value}
        ).is_success
    return path


def start(client: TestClient, case: str, **body: Any) -> dict[str, Any]:
    response = client.post(f"{case}/agent", json={"provider": "mock", **body})
    assert response.status_code == 200, response.text
    session: dict[str, Any] = response.json()
    return session


def lead(session: dict[str, Any], target: str) -> dict[str, Any]:
    (found,) = [item for item in session["leads"] if item["target"] == target]
    return dict(found)


class TestAModelThatNeverReports:
    def test_the_case_stays_paused_and_its_text_is_not_returned(
        self, client: TestClient, case: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        prose = ConverseResponse(text="UNCHECKED")
        monkeypatch.setattr(
            agent_session, "build_provider", lambda name: MockAIProvider(script=[prose, prose])
        )

        session = start(client, case)

        (run,) = session["runs"]
        assert session["status"] == run["ended_in"] == "paused"
        assert run["stop"] == "no_conclusion"
        assert "nothing was reported" in run["error"]
        assert run["summary"] == ""
        assert "UNCHECKED" not in str(session)


class TestARun:
    def test_it_returns_the_trace_and_the_cited_findings(
        self, client: TestClient, case: str, github: respx.MockRouter
    ) -> None:
        session = start(client, case)

        (run,) = session["runs"]
        assert run["stop"] == "completed"
        assert run["rounds"][0]["actions"][0]["tool"] == "github"
        assert run["rounds"][0]["evidence_added"] > 0
        assert run["critic"]
        assert run["cost"] == 0
        (finding,) = run["findings"]
        (cited,) = finding["evidence"]
        assert cited["id"]
        assert cited["value"]
        assert session["status"] == "paused"
        assert fetched(github) == {"erkanx99"}

    def test_a_faulted_claim_carries_the_part_that_lacks_support(
        self, client: TestClient, case: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(agent_session, "build_provider", lambda name: Overreaching())

        (run,) = start(client, case)["runs"]

        (critique,) = run["critiques"]
        assert critique.endswith(f": no cited evidence for: {Overreaching.PART}")
        assert len(run["findings"]) == 1, "marked, not removed"
        (exported,) = client.get(f"{case}/export").json()["critic"]["critiques"]
        assert exported["reason"] == f"no cited evidence for: {Overreaching.PART}"

    def test_a_lead_shows_what_proposed_it_and_what_approving_allows(
        self, client: TestClient, case: str
    ) -> None:
        found = lead(start(client, case), "bobsmith")

        assert found["status"] == "pending"
        assert found["grants"] == "github account bobsmith"
        assert "@bobsmith" in found["evidence"][0]["value"]

    @pytest.mark.parametrize(
        ("depth", "used"), [("quick", "standard"), ("standard", "standard"), ("deep", "deep")]
    )
    def test_a_quick_case_runs_with_standard_limits(
        self, client: TestClient, case: str, database: Path, depth: str, used: str
    ) -> None:
        """Quick allows no AI tokens, and this interface has no `--depth`."""
        engagement = client.get("/engagements").json()[0]["id"]
        created = client.post(
            "/investigations",
            json={"engagement_id": engagement, "title": "Other", "depth": depth},
        ).json()["id"]
        for seed_type, value in SEEDS:
            client.post(
                f"/investigations/{created}/seeds", json={"seed_type": seed_type, "value": value}
            )

        start(client, f"/investigations/{created}")

        session = SQLiteStore(database).agent_sessions.get(created)
        assert session is not None
        assert session.depth.value == used
        assert client.get(f"/investigations/{created}").json()["depth"] == depth

    def test_the_session_can_be_read_again(self, client: TestClient, case: str) -> None:
        assert client.get(f"{case}/agent").json() is None

        session = start(client, case)

        assert client.get(f"{case}/agent").json() == session


class TestDecidingOnLeads:
    def test_approving_resumes_and_reads_that_subject_only(
        self, client: TestClient, case: str, github: respx.MockRouter
    ) -> None:
        session = start(client, case)

        response = client.post(
            f"{case}/agent/resume", json={"approve": [lead(session, "bobsmith")["id"]]}
        )

        assert response.status_code == 200, response.text
        assert fetched(github) == {"erkanx99", "bobsmith"}
        assert lead(response.json(), "bobsmith")["status"] == "approved"
        assert lead(response.json(), "carol")["status"] == "pending"
        assert len(response.json()["runs"]) == 2
        assert len(client.get(f"{case}/seeds").json()) == len(SEEDS)

    def test_rejecting_runs_nothing(
        self, client: TestClient, case: str, github: respx.MockRouter
    ) -> None:
        session = start(client, case)
        before = github.calls.call_count

        response = client.post(f"{case}/agent/leads/{lead(session, 'carol')['id']}/reject")

        assert response.status_code == 200, response.text
        assert lead(response.json(), "carol")["status"] == "rejected"
        assert len(response.json()["runs"]) == 1
        assert github.calls.call_count == before

    def test_a_rejected_lead_cannot_then_be_approved(
        self, client: TestClient, case: str, github: respx.MockRouter
    ) -> None:
        carol = lead(start(client, case), "carol")["id"]
        client.post(f"{case}/agent/leads/{carol}/reject")

        response = client.post(f"{case}/agent/resume", json={"approve": [carol]})

        assert response.status_code == 422
        assert "carol" not in fetched(github)

    @pytest.mark.parametrize(
        "extra",
        [
            {"max_cost": 100},
            {"max_rounds": 50},
            {"depth": "deep"},
            {"provider": "groq"},
            {"allowed_sources": ["*"]},
            {"subjects": ["carol"]},
        ],
    )
    def test_an_approval_cannot_carry_anything_else(
        self, client: TestClient, case: str, github: respx.MockRouter, extra: dict[str, Any]
    ) -> None:
        session = start(client, case)

        response = client.post(
            f"{case}/agent/resume",
            json={"approve": [lead(session, "bobsmith")["id"]], **extra},
        )

        assert response.status_code == 422
        assert fetched(github) == {"erkanx99"}

    def test_a_resume_keeps_the_limits_of_the_run_it_continues(
        self, client: TestClient, case: str
    ) -> None:
        session = start(client, case, max_cost=0.5)

        resumed = client.post(
            f"{case}/agent/resume", json={"approve": [lead(session, "bobsmith")["id"]]}
        ).json()

        assert [run["max_cost"] for run in resumed["runs"]] == [0.5, 0.5]

    @pytest.mark.parametrize("ceiling", ["0.1", "9"])
    def test_a_resume_runs_under_the_ceiling_configured_now(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient, case: str, ceiling: str
    ) -> None:
        start(client, case)
        monkeypatch.setenv("OSINT_MAX_COST", ceiling)

        resumed = client.post(f"{case}/agent/resume", json={}).json()

        assert [run["max_cost"] for run in resumed["runs"]] == [5.0, float(ceiling)]


class TestRefusals:
    @pytest.mark.parametrize("provider", ["anthropic", "groq"])
    def test_a_cloud_provider_is_refused_in_strict_local(
        self,
        monkeypatch: pytest.MonkeyPatch,
        client: TestClient,
        case: str,
        github: respx.MockRouter,
        provider: str,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.setenv("GROQ_API_KEY", "k")

        response = client.post(f"{case}/agent", json={"provider": provider})

        assert response.status_code == 422
        assert "strict_local" in response.json()["detail"]
        assert not github.calls
        assert client.get(f"{case}/agent").json() is None

    def test_the_configured_cost_ceiling_cannot_be_raised(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient, case: str
    ) -> None:
        monkeypatch.setenv("OSINT_MAX_COST", "0.10")

        assert client.post(
            f"{case}/agent", json={"provider": "mock", "max_cost": 5}
        ).status_code == 422
        assert start(client, case)["runs"][0]["max_cost"] == 0.10

    @pytest.mark.parametrize("cost", ["NaN", "Infinity", "-Infinity", "-1", "1e999"])
    @pytest.mark.parametrize("rest", ['"provider": "mock"', '"provider": "x"', '"max_rounds": 2'])
    def test_a_ceiling_must_be_a_real_amount(
        self, client: TestClient, case: str, github: respx.MockRouter, cost: str, rest: str
    ) -> None:
        """JSON has no NaN, but Python's parser reads one."""
        response = client.post(
            f"{case}/agent",
            content=f'{{{rest}, "max_cost": {cost}}}',
            headers={"Content-Type": "application/json"},
        )

        assert response.status_code == 422
        assert "max_cost" in str(response.json()["detail"])
        assert not github.calls

    def test_resuming_and_rejecting_need_a_run_to_have_paused(
        self, client: TestClient, case: str
    ) -> None:
        assert client.post(f"{case}/agent/resume", json={}).status_code == 409
        assert client.post(f"{case}/agent/leads/x/reject").status_code == 409

    def test_one_run_at_a_time(
        self, monkeypatch: pytest.MonkeyPatch, client: TestClient, case: str
    ) -> None:
        session = start(client, case)
        monkeypatch.setattr(agent_session, "_running", {case.rsplit("/", 1)[-1]})

        assert client.post(f"{case}/agent/resume", json={}).status_code == 409
        carol = lead(session, "carol")["id"]
        assert client.post(f"{case}/agent/leads/{carol}/reject").status_code == 409

    def test_an_unknown_investigation_is_404(self, client: TestClient) -> None:
        assert client.get("/investigations/nope/agent").status_code == 404
        assert client.post(
            "/investigations/nope/agent", json={"provider": "mock"}
        ).status_code == 404
