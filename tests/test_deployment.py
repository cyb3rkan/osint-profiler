"""The container's security posture (§62).

Docker files are configuration, and configuration is where a security property
gets removed by someone who did not know it was load-bearing. These tests read
the files as data and pin the decisions that matter, so a change to any of them
is a deliberate act with a failing test attached.

They do not build an image — that belongs to CI, and a build here would make
the suite depend on a running daemon. What they check is what the files *say*,
which is exactly where the three failure modes live: a published port that
reaches the network, a container running as root, and an investigation
database baked into an image layer.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE = ROOT / "docker-compose.yml"
DOCKERIGNORE = ROOT / ".dockerignore"


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def service(compose: dict) -> dict:
    return compose["services"]["osint-profiler"]


class TestThePublishedPortDoesNotReachTheNetwork:
    """The single most consequential line in these files.

    `"8000:8000"` publishes on every interface, and Docker's port publishing
    bypasses the host firewall on most setups — so the usual "my firewall
    blocks it" assumption does not hold. The server has no authentication, so
    anyone who could reach the port could read every investigation.
    """

    def test_every_published_port_is_bound_to_loopback(
        self, service: dict
    ) -> None:
        published = service["ports"]

        assert published, "no ports declared"
        for mapping in published:
            assert str(mapping).startswith("127.0.0.1:"), mapping


class TestTheContainerIsNotRoot:
    def test_a_user_is_created_and_switched_to(self, dockerfile: str) -> None:
        assert "useradd" in dockerfile
        assert "\nUSER osint" in dockerfile

    def test_the_user_switch_comes_before_the_command(
        self, dockerfile: str
    ) -> None:
        """A USER after CMD would document an intention the runtime ignores."""
        assert dockerfile.index("\nUSER osint") < dockerfile.index("\nCMD")

    def test_privileges_cannot_be_regained(self, service: dict) -> None:
        assert "no-new-privileges:true" in service["security_opt"]

    def test_all_capabilities_are_dropped(self, service: dict) -> None:
        assert service["cap_drop"] == ["ALL"]


class TestTheDatabaseIsNotPartOfTheImage:
    """Data baked into a layer travels with every copy of that image."""

    def test_the_data_directory_is_a_volume(self, dockerfile: str) -> None:
        assert 'VOLUME ["/data"]' in dockerfile

    def test_the_database_url_points_at_that_volume(
        self, dockerfile: str
    ) -> None:
        assert "OSINT_DATABASE_URL=sqlite:////data/" in dockerfile

    def test_compose_mounts_a_named_volume(
        self, service: dict, compose: dict
    ) -> None:
        assert "osint-data:/data" in service["volumes"]
        assert "osint-data" in compose["volumes"]

    def test_the_filesystem_is_read_only_apart_from_that(
        self, service: dict
    ) -> None:
        assert service["read_only"] is True
        # The container needs one writable scratch path; naming it here is a
        # reference to the compose file, not this process using /tmp.
        assert "/tmp" in service["tmpfs"]  # noqa: S108


class TestSecretsAndDataStayOutOfTheBuildContext:
    """A .env holds the operator's provider keys; a .db holds one person's
    data about another. Either copied into an image would be invisible from
    the outside and would travel with every copy."""

    @pytest.mark.parametrize(
        "pattern", ["*.db", ".env", "*.pem", "*.key", ".git", ".venv"]
    )
    def test_the_pattern_is_excluded(self, pattern: str) -> None:
        lines = {
            line.strip()
            for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }

        assert pattern in lines

    def test_the_example_env_is_not_excluded_by_name(self) -> None:
        """`.env.example` carries no secrets and documents the settings. It is
        excluded from the image only incidentally, and nothing should add an
        explicit rule that implies it is sensitive."""
        text = DOCKERIGNORE.read_text(encoding="utf-8")

        assert ".env.example" not in text


class TestTheImageShipsOnlyWhatItNeeds:
    def test_it_is_a_multi_stage_build(self, dockerfile: str) -> None:
        """Build tools and the test suite stay in the builder."""
        assert dockerfile.count("FROM ") >= 2
        assert "AS builder" in dockerfile
        assert "AS runtime" in dockerfile

    def test_the_ai_extra_is_not_installed(self, dockerfile: str) -> None:
        """§5 is BYOK. Baking a vendor SDK into every image serves the
        minority who configure one."""
        assert "[api]" in dockerfile
        assert "[ai]" not in dockerfile
        assert "[api,ai]" not in dockerfile

    def test_keys_come_from_the_operators_env_not_the_image(
        self, service: dict, dockerfile: str
    ) -> None:
        env_file = service["env_file"]

        assert env_file, "no env_file declared"
        # Optional: the platform runs with no keys at all, and a missing .env
        # must not stop the container from starting.
        assert any(entry.get("required") is False for entry in env_file)

        for secret in ("API_KEY", "ANTHROPIC", "BRAVE"):
            assert secret not in dockerfile


class TestTheContainerReportsItsOwnHealth:
    def test_a_healthcheck_is_declared(self, dockerfile: str) -> None:
        """A container with no healthcheck is "running" while it is failing."""
        assert "HEALTHCHECK" in dockerfile
        assert "/health" in dockerfile

    def test_it_uses_no_tooling_the_slim_image_lacks(
        self, dockerfile: str
    ) -> None:
        """curl and wget are absent from python:*-slim, so a healthcheck using
        either would fail permanently and look like an unhealthy app."""
        healthcheck = dockerfile[dockerfile.index("HEALTHCHECK") :]
        healthcheck = healthcheck[: healthcheck.index("\nCMD")]

        assert "curl" not in healthcheck
        assert "wget" not in healthcheck
        assert "python -c" in healthcheck
