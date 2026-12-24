"""Privacy disclosure and erasure (§6, §52).

Two properties, both about the gap between what the platform says and what it
does.

**Disclosure must be computed, never claimed.** `privacy_mode` was printed on
the status screen and read by nothing: an operator saw `strict_local`,
concluded their work stayed local, and was wrong the moment a search key was
configured. A privacy control that only describes itself turns caution into
false confidence, so these tests pin disclosure to what is configured to run.

**Deletion must mean what an operator hears.** Rows disappearing from a query
is not the same as bytes disappearing from a file, and the difference matters
exactly once — when someone has undertaken to destroy what they collected about
a person. So `--purge` is tested against the file itself rather than against a
row count, because a row count cannot fail the way that promise can.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from osint_profiler.config import AppSettings, PrivacyMode
from osint_profiler.core.models import (
    Confidence,
    Engagement,
    EngagementType,
    Entity,
    Evidence,
    EvidenceType,
    Investigation,
    Relation,
)
from osint_profiler.core.privacy import (
    Destination,
    describe_disclosures,
    erase_investigation,
)
from osint_profiler.core.storage.sqlite import SQLiteStore

# ---------------------------------------------------------------------------
# Disclosure
# ---------------------------------------------------------------------------


def settings(
    *,
    mode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    doh: str = "https://cloudflare-dns.com/dns-query",
) -> AppSettings:
    return AppSettings(privacy_mode=mode, doh_endpoint=doh)


class TestNothingReachesTheDeveloper:
    """§6's actual promise, which no configuration changes."""

    def test_the_caveat_states_it(self) -> None:
        report = describe_disclosures(settings(), search_ready=True, ai_ready=True)

        assert "sends nothing to its developers" in report.caveat()

    def test_no_destination_is_the_developer(self) -> None:
        report = describe_disclosures(settings(), search_ready=True, ai_ready=True)

        assert all(
            item.destination
            in {
                Destination.LOCAL,
                Destination.SEARCH_PROVIDER,
                Destination.AI_PROVIDER,
                Destination.DNS_RESOLVER,
                Destination.FETCHED_SITES,
            }
            for item in report.disclosures
        )


class TestDisclosureFollowsConfigurationNotTheLabel:
    def test_a_configured_search_provider_is_disclosed(self) -> None:
        report = describe_disclosures(settings(), search_ready=True)

        assert any(
            item.destination is Destination.SEARCH_PROVIDER
            for item in report.disclosures
        )

    def test_an_unready_provider_is_not_disclosed(self) -> None:
        """A provider named in settings but missing its key does not run, and
        listing it would teach an operator to skim the list."""
        report = describe_disclosures(settings(), search_ready=False)

        assert not any(
            item.destination is Destination.SEARCH_PROVIDER
            for item in report.disclosures
        )

    def test_a_configured_model_is_disclosed_as_seeing_evidence(self) -> None:
        report = describe_disclosures(settings(), ai_ready=True)

        ai = next(
            item
            for item in report.disclosures
            if item.destination is Destination.AI_PROVIDER
        )
        assert "evidence" in ai.what

    def test_a_remote_resolver_is_disclosed(self) -> None:
        """It learns which domains an investigation is interested in."""
        report = describe_disclosures(settings())

        assert any(
            item.destination is Destination.DNS_RESOLVER
            for item in report.disclosures
        )

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://127.0.0.1/dns-query",
            # A non-default port is the common case for a self-hosted resolver,
            # and reading the port as part of the host made it look remote.
            "https://127.0.0.1:5353/dns-query",
            "https://localhost:8443/dns-query",
            "https://[::1]/dns-query",
            "https://[::1]:5353/dns-query",
        ],
    )
    def test_a_loopback_resolver_is_not_a_disclosure(self, endpoint: str) -> None:
        report = describe_disclosures(settings(doh=endpoint))

        assert not any(
            item.destination is Destination.DNS_RESOLVER
            for item in report.disclosures
        )

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://cloudflare-dns.com/dns-query",
            "https://dns.google:443/dns-query",
            # On the operator's LAN, but still not their own machine.
            "https://192.168.1.10:5353/dns-query",
        ],
    )
    def test_any_resolver_off_this_machine_is_a_disclosure(
        self, endpoint: str
    ) -> None:
        report = describe_disclosures(settings(doh=endpoint))

        assert any(
            item.destination is Destination.DNS_RESOLVER
            for item in report.disclosures
        )

    def test_a_run_that_fetches_nothing_discloses_nothing(self) -> None:
        report = describe_disclosures(settings(), will_fetch=False)

        assert report.is_local_only is True
        assert "leaves this machine" in report.summary()


class TestTheModeIsNotAllowedToReassure:
    """The specific failure: a label that outranks the wiring in an operator's
    head while having no authority over it."""

    def test_strict_local_with_a_search_key_is_reported_as_contradicted(
        self,
    ) -> None:
        report = describe_disclosures(settings(), search_ready=True)

        assert report.mode_is_contradicted is True

    def test_the_contradiction_is_stated_in_the_summary(self) -> None:
        """Where an operator will actually read it."""
        report = describe_disclosures(settings(), search_ready=True)

        assert "should have refused" in report.summary()
        assert "refuses cloud AI" not in report.summary()

    def test_what_strict_local_refuses_is_stated(self) -> None:
        summary = describe_disclosures(settings()).summary()

        for refused in ("cloud AI models", "search providers", "remote Ollama"):
            assert refused in summary

    def test_what_strict_local_does_not_cover_is_stated_with_it(self) -> None:
        """Collectors still ask public sites about the subject. A summary that
        only listed refusals would read as "nothing leaves"."""
        report = describe_disclosures(settings())

        assert not report.is_local_only
        assert "2 third parties will see" in report.summary()
        assert "Collectors still" in report.summary()

    def test_cloud_assisted_claims_no_refusals(self) -> None:
        report = describe_disclosures(settings(mode=PrivacyMode.CLOUD_ASSISTED))

        assert "refuses" not in report.summary()

    def test_a_local_model_is_neither_a_disclosure_nor_a_contradiction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It is the one model strict_local allows, because it is not elsewhere."""
        monkeypatch.setenv("OSINT_AI_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

        report = describe_disclosures(settings(), ai_ready=True)

        assert report.mode_is_contradicted is False
        assert Destination.AI_PROVIDER not in {d.destination for d in report.disclosures}

    def test_a_remote_ollama_is_a_disclosure_where_it_is_allowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OSINT_PRIVACY_MODE", "cloud_assisted")
        monkeypatch.setenv("OSINT_AI_PROVIDER", "ollama")
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://192.168.1.10:11434")

        report = describe_disclosures(
            settings(mode=PrivacyMode.CLOUD_ASSISTED), ai_ready=True
        )

        (ai,) = [
            d for d in report.disclosures if d.destination is Destination.AI_PROVIDER
        ]
        assert ai.via == "ollama"

    def test_fetching_public_pages_does_not_contradict_local_mode(self) -> None:
        """Fetching is inherent to OSINT. Calling it a contradiction would make
        the warning fire on every run and stop being read."""
        report = describe_disclosures(settings(doh="https://127.0.0.1/dns-query"))

        assert report.mode_is_contradicted is False

    def test_cloud_assisted_mode_is_never_contradicted(self) -> None:
        """The operator already said they expect data to leave."""
        report = describe_disclosures(
            settings(mode=PrivacyMode.CLOUD_ASSISTED),
            search_ready=True,
            ai_ready=True,
        )

        assert report.mode_is_contradicted is False

    def test_third_parties_are_counted(self) -> None:
        report = describe_disclosures(settings(), search_ready=True, ai_ready=True)

        # search + AI + DNS + fetched sites
        assert len(report) == 4


# ---------------------------------------------------------------------------
# Erasure
# ---------------------------------------------------------------------------

TRACER = "TRACER-STRING-9911"


@pytest.fixture
def populated(tmp_path: Path) -> tuple[SQLiteStore, str]:
    """A store holding one investigation with a recognisable byte string."""
    database = tmp_path / "erase.db"
    store = SQLiteStore(database)

    store.engagements.save(
        Engagement(
            id="e1", engagement_type=EngagementType.SELF_ASSESSMENT, name="X"
        )
    )
    store.investigations.save(
        Investigation(id="i1", engagement_id="e1", title="Case")
    )
    store.evidence.save(
        "i1",
        Evidence(
            id="ev1",
            source_type="github",
            collector="github",
            data_type=EvidenceType.PROFILE,
            raw_value=TRACER,
            normalized_value="x",
            confidence=Confidence(score=0.5),
        ),
    )
    store.entities.save(
        "i1",
        Entity(
            id="en1",
            entity_type="person",
            name="Someone",
            confidence=Confidence(score=0.5),
            evidence_ids=["ev1"],
        ),
    )
    store.entities.save(
        "i1",
        Entity(
            id="en2",
            entity_type="organization",
            name="Example Ltd",
            confidence=Confidence(score=0.5),
            evidence_ids=["ev1"],
        ),
    )
    store.relations.save(
        "i1",
        Relation(
            id="r1",
            source="en1",
            target="en2",
            relation_type="claims_employer",
            confidence=Confidence(score=0.5),
            evidence_ids=["ev1"],
        ),
    )

    return store, str(database)


class TestDeletionRemovesEverythingHangingOffIt:
    def test_the_investigation_is_gone(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        store, _ = populated

        erase_investigation(store, "i1")

        assert store.investigations.get("i1") is None

    def test_evidence_entities_and_relations_go_with_it(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        """Via ON DELETE CASCADE. Deleting child tables by hand would work
        today and silently stop covering any table added later."""
        store, _ = populated

        erase_investigation(store, "i1")

        assert store.evidence.list("i1") == []
        assert store.entities.list("i1") == []
        assert store.relations.list("i1") == []

    def test_what_was_removed_is_counted(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        """Cascades do not report downstream deletions, so a caller reading
        rowcount would say '1 record' for an investigation that took five."""
        store, _ = populated

        result = erase_investigation(store, "i1")

        assert result.evidence == 1
        assert result.entities == 2
        assert result.relations == 1
        assert result.total == 4

    def test_an_unknown_investigation_is_reported_not_raised(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        store, _ = populated

        result = erase_investigation(store, "nope")

        assert result.found is False
        assert "No investigation" in result.describe()

    def test_other_investigations_are_untouched(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        store, _ = populated
        store.investigations.save(
            Investigation(id="i2", engagement_id="e1", title="Keep")
        )

        erase_investigation(store, "i1")

        assert store.investigations.get("i2") is not None


@pytest.mark.usefixtures("freed_pages_keep_their_bytes")
class TestPurgeMeansUnrecoverable:
    """Rows leaving a query is not bytes leaving a file, and the difference is
    the whole of what an operator destroying an engagement is promised."""

    def test_a_plain_delete_can_leave_the_bytes_in_the_file(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        """Not a bug — SQLite frees the page for reuse. It is a bug only if the
        platform calls it destruction, which is why the message does not.

        Also what gives the purge test below its meaning: there is something
        there to remove."""
        store, path = populated

        result = erase_investigation(store, "i1")

        assert TRACER.encode() in Path(path).read_bytes()
        assert result.purged is False

    def test_a_plain_delete_says_the_bytes_may_remain(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        store, _ = populated

        result = erase_investigation(store, "i1")

        assert "may remain" in result.describe()
        assert "purge" in result.describe()

    def test_purge_removes_the_bytes(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        """The assertion that makes the promise real."""
        store, path = populated

        result = erase_investigation(store, "i1", purge=True, database_path=path)

        assert TRACER.encode() not in Path(path).read_bytes()
        assert result.purged is True

    def test_purge_leaves_the_database_usable(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        """A rewrite that corrupted the file would be a worse outcome than
        leaving the pages readable."""
        store, path = populated
        store.investigations.save(
            Investigation(id="i2", engagement_id="e1", title="Keep")
        )

        erase_investigation(store, "i1", purge=True, database_path=path)

        assert store.investigations.get("i2") is not None
        assert store.engagements.get("e1") is not None

    def test_purge_without_a_path_does_not_claim_to_have_purged(
        self, populated: tuple[SQLiteStore, str]
    ) -> None:
        """Better to under-claim than to report a guarantee that did not run."""
        store, _ = populated

        result = erase_investigation(store, "i1", purge=True, database_path=None)

        assert result.purged is False
