"""CLI tests for privacy disclosure and erasure (§52).

The disclosure command exists because an operator trusted a label. These tests
protect the correction: that the screen tells them where their subject's data
actually goes, and says so most loudly in the case where their configuration
and their belief have come apart.

The delete command's tests care about one thing above the rest — that a
destructive action confirms first, and that the guarantee it reports is the one
it actually provides.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
    VerificationState,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

runner = CliRunner()

TRACER = "TRACER-STRING-9911"


def flat(text: str) -> str:
    """Rich wraps at the terminal width; joins make assertions readable."""
    return " ".join(text.split())


@pytest.fixture(autouse=True)
def isolated_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    database = tmp_path / "cli.db"
    monkeypatch.setenv("OSINT_DATABASE_URL", f"sqlite:///{database}")
    return database


@pytest.fixture
def investigation_id() -> str:
    engagement = runner.invoke(
        app, ["engagement", "create", "--name", "Privacy host"]
    )
    match = re.search(r"Created engagement\s+(\S+)", engagement.output)
    assert match, engagement.output

    created = runner.invoke(
        app,
        [
            "investigation",
            "create",
            "--engagement",
            match.group(1),
            "--title",
            "Case",
        ],
    )
    found = re.search(r"Created investigation\s+(\S+)", created.output)
    assert found, created.output
    return found.group(1)


def _add_evidence(investigation_id: str, database: Path) -> None:
    """Store one observation carrying a recognisable byte string."""
    SQLiteStore(database).evidence.save(
        investigation_id,
        Evidence(
            id="ev-1",
            source_type="github",
            source_url="https://github.com/x",
            collector="github",
            data_type=EvidenceType.PROFILE,
            raw_value=TRACER,
            normalized_value="x",
            confidence=Confidence(score=0.6),
            source_reliability=SourceReliability.HIGH,
            verification_state=VerificationState.VERIFIED,
        ),
    )


@pytest.fixture
def every_provider_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything strict_local has to refuse, set up at once."""
    monkeypatch.setenv("OSINT_PRIVACY_MODE", "strict_local")
    for name in ("BRAVE_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(name, "test-key-not-real")
    monkeypatch.setenv("OSINT_AI_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://192.168.1.10:11434")


class TestDisclosures:
    def test_a_run_with_no_providers_says_nothing_leaves(self) -> None:
        result = runner.invoke(app, ["privacy", "disclosures"])

        output = flat(result.output)
        assert result.exit_code == 0
        # Sites still see fetches; what must be absent is a configured vendor.
        assert "Search provider" not in output
        assert "AI provider" not in output

    def test_the_developer_promise_is_always_stated(self) -> None:
        result = runner.invoke(app, ["privacy", "disclosures"])

        assert "sends nothing to its developers" in flat(result.output)

    def test_a_configured_search_key_appears_as_a_disclosure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "test-key-not-real")
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")

        result = runner.invoke(app, ["privacy", "disclosures"])

        assert "Search provider" in flat(result.output)

    def test_strict_local_refuses_every_configured_provider(
        self, every_provider_configured: None
    ) -> None:
        """Keys are set and none of them is a disclosure, because none is used."""
        result = runner.invoke(app, ["privacy", "disclosures"])

        output = flat(result.output.replace("│", ""))
        assert "refuses cloud AI models, search providers and a remote Ollama" in output
        assert "Search provider" not in output
        assert "AI provider" not in output
        assert "not enforced" not in output

    def test_a_contradicted_mode_is_called_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The guard makes this unreachable, so reaching it is a fault to report
        and not a state to describe calmly."""
        monkeypatch.setattr(
            "osint_profiler.cli.privacy.available_provider_names", lambda: ["leaky"]
        )

        result = runner.invoke(app, ["privacy", "disclosures"])

        output = flat(result.output)
        assert "is not being enforced" in output
        assert "Unset the provider keys" in output

    def test_the_dns_resolver_is_named(self) -> None:
        """It learns which domains an investigation is interested in."""
        result = runner.invoke(app, ["privacy", "disclosures"])

        assert "DNS resolver" in flat(result.output)


class TestStatusSaysWhatTheModeDoes:
    def test_strict_local_is_enforced_whatever_is_configured(
        self, every_provider_configured: None
    ) -> None:
        output = flat(runner.invoke(app, ["status"]).output)

        assert "strict_local (enforced)" in output
        assert "cloud AI, search and remote Ollama are refused" in output
        assert "not enforced" not in output
        assert "(ready)" not in output

    def test_it_does_not_claim_that_collectors_stay_home(self) -> None:
        output = flat(runner.invoke(app, ["status"]).output)

        assert "collectors still query public sites" in output
        assert "privacy disclosures" in output

    def test_a_refused_search_key_is_not_reported_as_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "test-key-not-real")
        monkeypatch.setenv("OSINT_SEARCH_PROVIDER", "brave")

        output = flat(runner.invoke(app, ["status"]).output)

        assert "strict_local refuses search providers" in output
        assert "no API key" not in output

    def test_a_refused_ollama_names_its_address_as_the_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OSINT_AI_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://192.168.1.10:11434")

        output = flat(runner.invoke(app, ["status"]).output)

        assert "point OLLAMA_BASE_URL at localhost" in output

    def test_a_provider_that_got_past_the_guard_is_called_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "osint_profiler.cli.main.available_provider_names", lambda: ["leaky"]
        )

        assert "strict_local (not enforced)" in flat(
            runner.invoke(app, ["status"]).output
        )


class TestDeletion:
    def test_an_unknown_investigation_is_refused(self) -> None:
        result = runner.invoke(app, ["privacy", "delete", "-i", "nope", "--yes"])

        assert result.exit_code == 1
        assert "No investigation" in flat(result.output)

    def test_deletion_removes_the_investigation(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["privacy", "delete", "-i", investigation_id, "--yes"]
        )

        assert result.exit_code == 0
        assert SQLiteStore(isolated_database).investigations.get(
            investigation_id
        ) is None

    def test_what_was_removed_is_reported(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["privacy", "delete", "-i", investigation_id, "--yes"]
        )

        assert "1 evidence" in flat(result.output)

    def test_a_destructive_command_confirms_first(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """Declining must leave the investigation intact."""
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["privacy", "delete", "-i", investigation_id], input="n\n"
        )

        assert "Nothing was deleted" in flat(result.output)
        assert SQLiteStore(isolated_database).investigations.get(
            investigation_id
        ) is not None

    def test_the_prompt_states_what_will_be_lost(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """An operator confirming against an identifier cannot weigh it."""
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["privacy", "delete", "-i", investigation_id], input="n\n"
        )

        assert "1 evidence record" in flat(result.output)


@pytest.mark.usefixtures("freed_pages_keep_their_bytes")
class TestPurge:
    def test_a_plain_delete_admits_the_bytes_may_remain(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """Rows leaving a query is not bytes leaving a file, and only the
        operator can decide whether the difference matters to them."""
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["privacy", "delete", "-i", investigation_id, "--yes"]
        )

        output = flat(result.output)
        assert "may remain" in output
        assert "--purge" in output

    def test_a_plain_delete_can_leave_the_bytes(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        _add_evidence(investigation_id, isolated_database)

        runner.invoke(app, ["privacy", "delete", "-i", investigation_id, "--yes"])

        assert TRACER.encode() in isolated_database.read_bytes()

    def test_purge_removes_the_bytes(
        self, investigation_id: str, isolated_database: Path
    ) -> None:
        """The assertion that makes the stronger promise real."""
        _add_evidence(investigation_id, isolated_database)

        result = runner.invoke(
            app, ["privacy", "delete", "-i", investigation_id, "--yes", "--purge"]
        )

        assert result.exit_code == 0
        assert TRACER.encode() not in isolated_database.read_bytes()
        assert "rewritten" in flat(result.output)
