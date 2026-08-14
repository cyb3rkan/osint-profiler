"""Username intelligence collector tests.

The properties that matter most here are about what the collector refuses to
claim. Finding a handle is easy; the failure modes are asserting ownership it
did not establish, and reporting "could not check" as "not there".
"""

from __future__ import annotations

import asyncio

import pytest

from osint_profiler.core.collectors.base import CollectorContext
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.collectors.username.collector import (
    PLATFORM_LIMIT_BY_DEPTH,
    ProfileStatus,
    UsernameCollector,
)
from osint_profiler.core.collectors.username.platforms import (
    DEFAULT_PLATFORMS,
    Platform,
    PlatformRegistry,
)
from osint_profiler.core.engagement.service import EngagementService
from osint_profiler.core.evidence.service import EvidenceService
from osint_profiler.core.models import (
    Engagement,
    EngagementType,
    EvidenceType,
    InvestigationDepth,
    Seed,
    SeedType,
    SourceReliability,
)
from osint_profiler.core.reliability.service import SourceKind
from osint_profiler.core.security.http_client import HttpClientError

pytestmark = pytest.mark.asyncio


class FakeResponse:
    """Stands in for a FetchResult without any network involved."""

    def __init__(self, status_code: int, body: str = "") -> None:
        self.status_code = status_code
        self.content = body.encode("utf-8")


class FakeHttp:
    """Records requests and answers them from a scripted table."""

    def __init__(
        self,
        responses: dict[str, FakeResponse | BaseException] | None = None,
        *,
        default: FakeResponse | BaseException | None = None,
    ) -> None:
        self.responses = responses or {}
        self.default = default if default is not None else FakeResponse(404)
        self.requested: list[str] = []

    async def get(self, url: str, *, use_cache: bool = True) -> FakeResponse:
        self.requested.append(url)
        answer = self.responses.get(url, self.default)
        # BaseException, not Exception: CancelledError is not an Exception
        # subclass, and this fake has to be able to raise it.
        if isinstance(answer, BaseException):
            raise answer
        return answer


def make_platform(
    name: str = "testsite",
    *,
    url_template: str = "https://testsite.example/{username}",
    source_kind: SourceKind = SourceKind.PLATFORM_PROFILE,
    absence_markers: tuple[str, ...] = (),
    presence_markers: tuple[str, ...] = (),
    max_username_length: int = 39,
    allowed_chars: str = "abcdefghijklmnopqrstuvwxyz0123456789-_.",
) -> Platform:
    return Platform(
        name=name,
        display_name=name.title(),
        url_template=url_template,
        source_kind=source_kind,
        absence_markers=absence_markers,
        presence_markers=presence_markers,
        max_username_length=max_username_length,
        allowed_chars=allowed_chars,
    )


def make_context(
    *,
    seeds: list[Seed] | None = None,
    http: FakeHttp | None = None,
    allowed_sources: list[str] | None = None,
    depth: InvestigationDepth = InvestigationDepth.STANDARD,
    evidence: EvidenceService | None = None,
) -> CollectorContext:
    return CollectorContext(
        investigation_id="inv-1",
        engagement=Engagement(
            id="eng-1",
            engagement_type=EngagementType.SELF_ASSESSMENT,
            name="Test engagement",
            allowed_sources=allowed_sources or [],
        ),
        seeds=seeds if seeds is not None else [username_seed("erkan")],
        depth=depth,
        http=http,  # type: ignore[arg-type] - structural stand-in
        evidence=evidence or EvidenceService(),
        engagements=EngagementService(),
    )


def username_seed(value: str, seed_id: str = "s1") -> Seed:
    return Seed(id=seed_id, seed_type=SeedType.USERNAME, value=value)


def single_platform_collector(platform: Platform | None = None) -> UsernameCollector:
    return UsernameCollector(
        registry=PlatformRegistry(platforms=[platform or make_platform()])
    )


class TestOwnershipIsNotClaimed:
    """A handle existing is not the target owning it."""

    async def test_found_profile_is_recorded_as_identity_uncertain(self) -> None:
        """The whole point: a name collision must not read as a confirmed account."""
        http = FakeHttp({"https://testsite.example/erkan": FakeResponse(200)})
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        assert len(result.evidence) == 1
        # identity_uncertain caps the source below MEDIUM in the reliability
        # service, so a match can never enter the graph as a strong signal.
        assert result.evidence[0].source_reliability is SourceReliability.LOW

    async def test_confidence_explanation_states_ownership_is_unestablished(
        self,
    ) -> None:
        http = FakeHttp({"https://testsite.example/erkan": FakeResponse(200)})
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        explanation = result.evidence[0].confidence.explanation.lower()
        assert "not established" in explanation

    async def test_even_a_high_baseline_platform_stays_low(self) -> None:
        """Code hosting scores well on its own; an unconfirmed subject does not."""
        platform = make_platform(source_kind=SourceKind.CODE_HOSTING)
        http = FakeHttp({"https://testsite.example/erkan": FakeResponse(200)})
        context = make_context(http=http)

        result = await single_platform_collector(platform).collect(context)

        assert result.evidence[0].source_reliability is SourceReliability.LOW

    async def test_evidence_records_the_profile_url_as_provenance(self) -> None:
        http = FakeHttp({"https://testsite.example/erkan": FakeResponse(200)})
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        evidence = result.evidence[0]
        assert evidence.source_url == "https://testsite.example/erkan"
        assert evidence.collector == "username"
        assert evidence.data_type is EvidenceType.PROFILE


class TestAbsenceVersusFailure:
    """'Could not check' must never be reported as 'is not there'."""

    async def test_404_is_not_found(self) -> None:
        http = FakeHttp(default=FakeResponse(404))
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        assert result.metadata["counts"] == {"found": 0, "not_found": 1, "unknown": 0}
        assert result.evidence == []

    @pytest.mark.parametrize("status", [401, 403, 429])
    async def test_walls_and_rate_limits_are_unknown_not_absent(
        self, status: int
    ) -> None:
        http = FakeHttp(default=FakeResponse(status))
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        counts = result.metadata["counts"]
        assert counts == {"found": 0, "not_found": 0, "unknown": 1}

    async def test_request_failure_is_unknown(self) -> None:
        http = FakeHttp(default=HttpClientError("connection reset"))
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        assert result.metadata["counts"]["unknown"] == 1
        assert result.metadata["counts"]["not_found"] == 0

    async def test_unexpected_exception_is_unknown_not_a_crash(self) -> None:
        http = FakeHttp(default=ValueError("weird parse"))
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        assert result.metadata["counts"]["unknown"] == 1

    async def test_server_error_is_unknown(self) -> None:
        http = FakeHttp(default=FakeResponse(500))
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        assert result.metadata["counts"]["unknown"] == 1

    async def test_unknown_results_carry_a_reason(self) -> None:
        """An operator must be able to see why a check produced nothing."""
        http = FakeHttp(default=FakeResponse(403))
        context = make_context(http=http)

        result = await single_platform_collector().collect(context)

        unknown = result.metadata["unknown"]
        assert unknown[0]["platform"] == "testsite"
        assert "403" in unknown[0]["reason"]

    async def test_one_failing_platform_does_not_lose_the_others(self) -> None:
        good = make_platform("good", url_template="https://good.example/{username}")
        bad = make_platform("bad", url_template="https://bad.example/{username}")
        http = FakeHttp(
            {
                "https://good.example/erkan": FakeResponse(200),
                "https://bad.example/erkan": HttpClientError("down"),
            }
        )
        collector = UsernameCollector(registry=PlatformRegistry(platforms=[good, bad]))

        result = await collector.collect(make_context(http=http))

        assert len(result.evidence) == 1
        assert result.metadata["counts"] == {"found": 1, "not_found": 0, "unknown": 1}


class TestSoft404Handling:
    """Many sites answer an unknown handle with 200 and a 'not found' page."""

    async def test_absence_marker_on_a_200_is_not_found(self) -> None:
        platform = make_platform(absence_markers=("No such user.",))
        http = FakeHttp(
            {"https://testsite.example/erkan": FakeResponse(200, "<p>No such user.</p>")}
        )

        result = await single_platform_collector(platform).collect(
            make_context(http=http)
        )

        assert result.metadata["counts"]["not_found"] == 1
        assert result.evidence == []

    async def test_absence_marker_matching_is_case_insensitive(self) -> None:
        platform = make_platform(absence_markers=("No Such User",))
        http = FakeHttp(
            {"https://testsite.example/erkan": FakeResponse(200, "NO SUCH USER")}
        )

        result = await single_platform_collector(platform).collect(
            make_context(http=http)
        )

        assert result.metadata["counts"]["not_found"] == 1

    async def test_missing_presence_marker_is_unknown_not_found(self) -> None:
        """An interstitial is not a profile, but it is not proof of absence either."""
        platform = make_platform(presence_markers=("/followers",))
        http = FakeHttp(
            {"https://testsite.example/erkan": FakeResponse(200, "please enable js")}
        )

        result = await single_platform_collector(platform).collect(
            make_context(http=http)
        )

        assert result.metadata["counts"] == {"found": 0, "not_found": 0, "unknown": 1}

    async def test_presence_marker_present_is_found(self) -> None:
        platform = make_platform(presence_markers=("/followers",))
        http = FakeHttp(
            {
                "https://testsite.example/erkan": FakeResponse(
                    200, '<a href="/erkan/followers">120</a>'
                )
            }
        )

        result = await single_platform_collector(platform).collect(
            make_context(http=http)
        )

        assert result.metadata["counts"]["found"] == 1

    async def test_a_plain_200_without_configured_markers_is_found(self) -> None:
        http = FakeHttp({"https://testsite.example/erkan": FakeResponse(200, "hello")})

        result = await single_platform_collector().collect(make_context(http=http))

        assert result.metadata["counts"]["found"] == 1


class TestNoHandleGuessing:
    """Guessed handles belong to whoever registered them, not to the target."""

    async def test_only_supplied_handles_are_checked(self) -> None:
        http = FakeHttp(default=FakeResponse(404))
        context = make_context(seeds=[username_seed("erkan")], http=http)

        await single_platform_collector().collect(context)

        assert http.requested == ["https://testsite.example/erkan"]

    async def test_known_aliases_are_checked_too(self) -> None:
        http = FakeHttp(default=FakeResponse(404))
        context = make_context(
            seeds=[
                username_seed("erkan"),
                Seed(id="s2", seed_type=SeedType.KNOWN_ALIAS, value="esahin"),
            ],
            http=http,
        )

        await single_platform_collector().collect(context)

        assert sorted(http.requested) == [
            "https://testsite.example/erkan",
            "https://testsite.example/esahin",
        ]

    async def test_duplicate_handles_are_checked_once(self) -> None:
        http = FakeHttp(default=FakeResponse(404))
        context = make_context(
            seeds=[
                username_seed("erkan", "s1"),
                Seed(id="s2", seed_type=SeedType.KNOWN_ALIAS, value="ERKAN"),
            ],
            http=http,
        )

        await single_platform_collector().collect(context)

        assert len(http.requested) == 1

    async def test_non_username_seeds_do_not_produce_checks(self) -> None:
        http = FakeHttp(default=FakeResponse(404))
        context = make_context(
            seeds=[Seed(id="s1", seed_type=SeedType.CITY, value="Elazığ")], http=http
        )

        result = await single_platform_collector().collect(context)

        assert result.was_skipped is True
        assert http.requested == []


class TestScopeEnforcement:
    """A platform outside the engagement is not contacted at all."""

    async def test_out_of_scope_platform_is_never_requested(self) -> None:
        allowed = make_platform("allowed", url_template="https://allowed.example/{username}")
        refused = make_platform("refused", url_template="https://refused.example/{username}")
        http = FakeHttp(default=FakeResponse(200))
        collector = UsernameCollector(
            registry=PlatformRegistry(platforms=[allowed, refused])
        )

        await collector.collect(
            make_context(http=http, allowed_sources=["allowed.example"])
        )

        assert http.requested == ["https://allowed.example/erkan"]

    async def test_scoped_run_still_reports_what_it_did_check(self) -> None:
        allowed = make_platform("allowed", url_template="https://allowed.example/{username}")
        refused = make_platform("refused", url_template="https://refused.example/{username}")
        http = FakeHttp(default=FakeResponse(200))
        collector = UsernameCollector(
            registry=PlatformRegistry(platforms=[allowed, refused])
        )

        result = await collector.collect(
            make_context(http=http, allowed_sources=["allowed.example"])
        )

        assert result.metadata["platforms_checked"] == 1


class TestPlatformApplicability:
    """A handle the platform could never issue is not worth a request."""

    async def test_overlong_handle_is_not_requested(self) -> None:
        platform = make_platform(max_username_length=5)
        http = FakeHttp(default=FakeResponse(200))
        context = make_context(seeds=[username_seed("erkansahin")], http=http)

        await single_platform_collector(platform).collect(context)

        assert http.requested == []

    async def test_handle_with_disallowed_characters_is_not_requested(self) -> None:
        platform = make_platform(allowed_chars="abcdefghijklmnopqrstuvwxyz")
        http = FakeHttp(default=FakeResponse(200))
        context = make_context(seeds=[username_seed("erkan_99")], http=http)

        await single_platform_collector(platform).collect(context)

        assert http.requested == []

    async def test_applicable_handle_is_requested(self) -> None:
        http = FakeHttp(default=FakeResponse(404))
        context = make_context(seeds=[username_seed("erkan")], http=http)

        await single_platform_collector().collect(context)

        assert len(http.requested) == 1


class TestDepthBudget:
    """QUICK is meant to be cheap; spending the full roster would break that."""

    async def test_quick_checks_fewer_platforms_than_standard(self) -> None:
        platforms = [
            make_platform(f"p{i}", url_template=f"https://p{i}.example/{{username}}")
            for i in range(8)
        ]
        collector = UsernameCollector(registry=PlatformRegistry(platforms=platforms))

        quick_http = FakeHttp(default=FakeResponse(404))
        await collector.collect(
            make_context(http=quick_http, depth=InvestigationDepth.QUICK)
        )

        standard_http = FakeHttp(default=FakeResponse(404))
        await collector.collect(
            make_context(http=standard_http, depth=InvestigationDepth.STANDARD)
        )

        assert len(quick_http.requested) == PLATFORM_LIMIT_BY_DEPTH[
            InvestigationDepth.QUICK
        ]
        assert len(standard_http.requested) == 8

    async def test_deep_checks_the_whole_roster(self) -> None:
        platforms = [
            make_platform(f"p{i}", url_template=f"https://p{i}.example/{{username}}")
            for i in range(8)
        ]
        collector = UsernameCollector(registry=PlatformRegistry(platforms=platforms))
        http = FakeHttp(default=FakeResponse(404))

        await collector.collect(make_context(http=http, depth=InvestigationDepth.DEEP))

        assert len(http.requested) == 8


class TestDeduplication:
    """The same profile seen twice is one observation, not two agreeing sources."""

    async def test_the_same_profile_is_recorded_once(self) -> None:
        http = FakeHttp(default=FakeResponse(200))
        evidence = EvidenceService()
        collector = single_platform_collector()

        first = await collector.collect(make_context(http=http, evidence=evidence))
        second = await collector.collect(make_context(http=http, evidence=evidence))

        assert len(first.evidence) == 1
        # Already known, so it is not re-reported as a fresh observation.
        assert second.evidence == []
        assert len(evidence.evidence_items) == 1


class TestApplicabilityAndSkips:
    async def test_collector_without_an_http_client_is_skipped(self) -> None:
        context = make_context(http=None)

        result = await single_platform_collector().collect(context)

        assert result.was_skipped is True
        assert "HTTP client" in (result.skipped_reason or "")

    async def test_supports_requires_a_username_or_alias_seed(self) -> None:
        collector = single_platform_collector()

        assert collector.supports(make_context(seeds=[username_seed("erkan")])) is True
        assert (
            collector.supports(
                make_context(seeds=[Seed(id="s", seed_type=SeedType.CITY, value="Elazığ")])
            )
            is False
        )

    async def test_empty_seed_list_is_skipped_not_failed(self) -> None:
        http = FakeHttp()
        result = await single_platform_collector().collect(
            make_context(seeds=[], http=http)
        )

        assert result.was_skipped is True
        assert result.error is None


class TestRegistryIntegration:
    """The collector must behave under the framework that runs it."""

    async def test_runs_through_the_collector_registry(self) -> None:
        http = FakeHttp(default=FakeResponse(200))
        registry = CollectorRegistry()
        registry.register(single_platform_collector())

        run = await registry.run(make_context(http=http))

        assert len(run.succeeded) == 1
        assert len(run.evidence) == 1

    async def test_cancellation_propagates_through_the_collector(self) -> None:
        http = FakeHttp(default=asyncio.CancelledError())
        context = make_context(http=http)

        with pytest.raises(asyncio.CancelledError):
            await single_platform_collector().collect(context)


class TestDefaultRoster:
    """Sanity checks on the shipped platform list."""

    async def test_every_platform_template_has_a_username_placeholder(self) -> None:
        for platform in DEFAULT_PLATFORMS:
            assert "{username}" in platform.url_template

    async def test_platform_names_are_unique(self) -> None:
        names = [p.name for p in DEFAULT_PLATFORMS]
        assert len(names) == len(set(names))

    async def test_every_platform_uses_https(self) -> None:
        """Plaintext would expose which handles are being investigated."""
        for platform in DEFAULT_PLATFORMS:
            assert platform.url_template.startswith("https://")

    async def test_registry_can_replace_a_platform_by_name(self) -> None:
        registry = PlatformRegistry()
        before = len(registry)
        registry.add(make_platform("github", url_template="https://x.example/{username}"))

        replaced = registry.get("github")

        assert len(registry) == before
        assert replaced is not None
        assert replaced.url_template == "https://x.example/{username}"

    async def test_registry_filters_by_handle_shape(self) -> None:
        registry = PlatformRegistry()

        # A 20-character handle is longer than Hacker News or Keybase allow.
        applicable = registry.for_username("a" * 20)

        assert "hackernews" not in [p.name for p in applicable]

    async def test_url_for_builds_the_profile_url(self) -> None:
        platform = make_platform()

        assert platform.url_for("erkan") == "https://testsite.example/erkan"


class TestProfileStatusModel:
    async def test_the_three_outcomes_stay_distinct(self) -> None:
        """Collapsing UNKNOWN into NOT_FOUND is the failure this guards."""
        assert ProfileStatus.FOUND != ProfileStatus.NOT_FOUND
        assert ProfileStatus.NOT_FOUND != ProfileStatus.UNKNOWN
