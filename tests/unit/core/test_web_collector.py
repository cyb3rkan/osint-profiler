"""Public web collector tests.

The properties under test are about restraint: the collector reads what it was
pointed at, follows only first-party identity claims, stays inside the
engagement, and never lets a page it does not own be scored as if the target
wrote it.
"""

from __future__ import annotations

import asyncio

import pytest

from osint_profiler.core.collectors.base import CollectorContext
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.collectors.web.collector import (
    FOLLOW_DEPTH_BY_LEVEL,
    MAX_PAGES_BY_LEVEL,
    WebsiteCollector,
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
from osint_profiler.core.security.http_client import HttpClientError

pytestmark = pytest.mark.asyncio

SEED_URL = "https://erkan.example/about"


class FakeResponse:
    """Stands in for a FetchResult without any network involved."""

    def __init__(
        self,
        body: str = "",
        *,
        status_code: int = 200,
        content_type: str | None = "text/html; charset=utf-8",
        final_url: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.content = body.encode("utf-8")
        self.headers = {} if content_type is None else {"content-type": content_type}
        self.final_url = final_url


class FakeHttp:
    """Answers requests from a scripted table, recording what was asked."""

    def __init__(
        self,
        responses: dict[str, FakeResponse | BaseException] | None = None,
        *,
        default: FakeResponse | BaseException | None = None,
    ) -> None:
        self.responses = responses or {}
        self.default = default if default is not None else FakeResponse("<html></html>")
        self.requested: list[str] = []

    async def get(self, url: str, *, use_cache: bool = True) -> FakeResponse:
        self.requested.append(url)
        answer = self.responses.get(url, self.default)
        # BaseException, not Exception: CancelledError is not an Exception.
        if isinstance(answer, BaseException):
            raise answer
        return answer


def html(
    *,
    title: str = "Erkan Şahin",
    meta: str = "",
    links: str = "",
) -> str:
    return (
        f"<html><head><title>{title}</title>{meta}{links}</head>"
        "<body></body></html>"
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
        seeds=seeds if seeds is not None else [website_seed(SEED_URL)],
        depth=depth,
        http=http,  # type: ignore[arg-type] - structural stand-in
        evidence=evidence or EvidenceService(),
        engagements=EngagementService(),
    )


def website_seed(url: str, seed_id: str = "s1") -> Seed:
    return Seed(id=seed_id, seed_type=SeedType.WEBSITE, value=url)


class TestOwnershipDistinction:
    """A page the target owns and a page they linked to are not the same."""

    async def test_a_seed_page_is_treated_as_target_owned(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse(html())})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert result.metadata["pages_read"][0]["target_owned"] is True

    async def test_a_followed_page_is_not_target_owned(self) -> None:
        """The target linking somewhere says nothing about who wrote it."""
        linked = "https://elsewhere.example/profile"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(
                    html(links=f'<link rel="me" href="{linked}">')
                ),
                linked: FakeResponse(html(title="Someone")),
            }
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        followed = next(
            p for p in result.metadata["pages_read"] if p["url"] == linked
        )
        assert followed["target_owned"] is False

    async def test_evidence_from_a_followed_page_stays_low(self) -> None:
        """Identity is unconfirmed there, which caps it below MEDIUM."""
        linked = "https://elsewhere.example/profile"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{linked}">')),
                linked: FakeResponse(html(title="Someone Else")),
            }
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        from_followed = [e for e in result.evidence if e.source_url == linked]
        assert from_followed
        assert all(
            e.source_reliability is SourceReliability.LOW for e in from_followed
        )

    async def test_evidence_from_the_seed_page_is_high(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse(html())})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert all(
            e.source_reliability is SourceReliability.HIGH for e in result.evidence
        )


class TestIdentityLinks:
    """rel="me" is followed and recorded; an ordinary anchor is neither."""

    async def test_a_rel_me_link_is_followed(self) -> None:
        linked = "https://github.example/erkan"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{linked}">')),
                linked: FakeResponse(html(title="gh")),
            }
        )

        await WebsiteCollector().collect(make_context(http=http))

        assert linked in http.requested

    async def test_an_ordinary_anchor_is_not_followed(self) -> None:
        """Following arbitrary links is how a collector wanders onto other people."""
        body = (
            "<html><head><title>x</title></head>"
            '<body><a href="https://elsewhere.example/x">a link</a></body></html>'
        )
        http = FakeHttp({SEED_URL: FakeResponse(body)})

        await WebsiteCollector().collect(make_context(http=http))

        assert http.requested == [SEED_URL]

    async def test_a_rel_me_link_is_recorded_as_a_relation(self) -> None:
        linked = "https://github.example/erkan"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{linked}">')),
                linked: FakeResponse(html()),
            }
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        relations = [e for e in result.evidence if e.data_type is EvidenceType.RELATION]
        assert any(e.normalized_value == linked for e in relations)

    async def test_a_first_party_claim_is_labelled_as_such(self) -> None:
        linked = "https://github.example/erkan"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{linked}">')),
                linked: FakeResponse(html()),
            }
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        claim = next(
            e
            for e in result.evidence
            if e.data_type is EvidenceType.RELATION and e.source_url == SEED_URL
        )
        assert "first-party" in claim.confidence.explanation

    async def test_a_third_party_claim_is_marked_uncertain(self) -> None:
        """A page the target does not own asserting an identity is not proof."""
        second = "https://elsewhere.example/profile"
        third = "https://claimed.example/someone"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{second}">')),
                second: FakeResponse(html(links=f'<link rel="me" href="{third}">')),
                third: FakeResponse(html()),
            }
        )

        result = await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.DEEP)
        )

        claim = next(
            e
            for e in result.evidence
            if e.data_type is EvidenceType.RELATION and e.source_url == second
        )
        assert "does not demonstrably own" in claim.confidence.explanation
        assert claim.source_reliability is SourceReliability.LOW


class TestDepthBounds:
    """This is not a crawler. Every hop away from a seed weakens the claim."""

    async def test_quick_depth_reads_only_the_supplied_pages(self) -> None:
        linked = "https://elsewhere.example/profile"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{linked}">')),
                linked: FakeResponse(html()),
            }
        )

        await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.QUICK)
        )

        assert FOLLOW_DEPTH_BY_LEVEL[InvestigationDepth.QUICK] == 0
        assert http.requested == [SEED_URL]

    async def test_standard_depth_follows_one_hop_but_not_two(self) -> None:
        second = "https://second.example/p"
        third = "https://third.example/p"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{second}">')),
                second: FakeResponse(html(links=f'<link rel="me" href="{third}">')),
                third: FakeResponse(html()),
            }
        )

        await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.STANDARD)
        )

        assert second in http.requested
        assert third not in http.requested

    async def test_deep_depth_follows_two_hops(self) -> None:
        second = "https://second.example/p"
        third = "https://third.example/p"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{second}">')),
                second: FakeResponse(html(links=f'<link rel="me" href="{third}">')),
                third: FakeResponse(html()),
            }
        )

        await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.DEEP)
        )

        assert third in http.requested

    async def test_the_page_budget_caps_a_link_farm(self) -> None:
        """Fifty rel="me" links must not become fifty fetches."""
        links = "".join(
            f'<link rel="me" href="https://p{i}.example/x">' for i in range(80)
        )
        http = FakeHttp(
            {SEED_URL: FakeResponse(html(links=links))},
            default=FakeResponse(html()),
        )

        await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.STANDARD)
        )

        assert len(http.requested) <= MAX_PAGES_BY_LEVEL[InvestigationDepth.STANDARD]

    async def test_a_page_is_never_fetched_twice(self) -> None:
        """A cycle between two pages must terminate."""
        other = "https://other.example/p"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{other}">')),
                other: FakeResponse(html(links=f'<link rel="me" href="{SEED_URL}">')),
            }
        )

        await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.DEEP)
        )

        assert len(http.requested) == len(set(http.requested))


class TestScopeEnforcement:
    async def test_an_out_of_scope_link_is_never_fetched(self) -> None:
        outside = "https://unrelated.org/p"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{outside}">')),
            }
        )

        await WebsiteCollector().collect(
            make_context(http=http, allowed_sources=["erkan.example"])
        )

        assert http.requested == [SEED_URL]

    async def test_an_in_scope_link_is_still_followed(self) -> None:
        inside = "https://blog.erkan.example/p"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{inside}">')),
                inside: FakeResponse(html()),
            }
        )

        await WebsiteCollector().collect(
            make_context(http=http, allowed_sources=["erkan.example"])
        )

        assert inside in http.requested


class TestFailureHandling:
    async def test_a_failed_fetch_is_recorded_not_raised(self) -> None:
        http = FakeHttp({SEED_URL: HttpClientError("connection reset")})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert result.error is None
        assert result.metadata["counts"]["failed"] == 1

    async def test_one_bad_page_does_not_lose_the_others(self) -> None:
        second = "https://second.example/p"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(html(links=f'<link rel="me" href="{second}">')),
                second: HttpClientError("timeout"),
            }
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        assert result.metadata["counts"]["read"] == 1
        assert result.metadata["counts"]["failed"] == 1

    async def test_a_non_success_status_is_a_failure_not_a_page(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse("", status_code=404)})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert result.metadata["counts"]["read"] == 0
        assert result.evidence == []

    async def test_a_non_html_response_is_left_to_another_collector(self) -> None:
        http = FakeHttp(
            {SEED_URL: FakeResponse("%PDF-1.4", content_type="application/pdf")}
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        assert result.metadata["counts"]["read"] == 0
        assert "document collector" in result.metadata["failures"][0]["reason"]

    async def test_a_missing_content_type_is_still_parsed(self) -> None:
        """Small personal sites routinely omit it; parsing is bounded anyway."""
        http = FakeHttp({SEED_URL: FakeResponse(html(), content_type=None)})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert result.metadata["counts"]["read"] == 1

    async def test_failures_carry_a_reason(self) -> None:
        http = FakeHttp({SEED_URL: HttpClientError("connection reset")})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert "connection reset" in result.metadata["failures"][0]["reason"]

    async def test_cancellation_propagates(self) -> None:
        http = FakeHttp(default=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            await WebsiteCollector().collect(make_context(http=http))


class TestRedirects:
    async def test_links_resolve_against_the_final_url(self) -> None:
        """After a redirect, a relative link belongs to where the page landed."""
        final = "https://www.erkan.example/about"
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(
                    html(links='<link rel="me" href="/profile">'),
                    final_url=final,
                ),
                "https://www.erkan.example/profile": FakeResponse(html()),
            }
        )

        await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.DEEP)
        )

        assert "https://www.erkan.example/profile" in http.requested


class TestEvidenceOutput:
    async def test_the_page_itself_is_recorded(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse(html())})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert any(
            e.data_type is EvidenceType.WEBSITE and e.normalized_value == SEED_URL
            for e in result.evidence
        )

    async def test_the_title_is_recorded(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse(html(title="Erkan Şahin"))})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert any("Erkan Şahin" in e.normalized_value for e in result.evidence)

    async def test_identity_metadata_is_recorded(self) -> None:
        http = FakeHttp(
            {
                SEED_URL: FakeResponse(
                    html(meta='<meta name="author" content="Erkan Şahin">')
                )
            }
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        assert any("author: Erkan Şahin" in e.normalized_value for e in result.evidence)

    async def test_unremarkable_metadata_is_not_recorded(self) -> None:
        """Recording every meta tag would bury the identity signal in noise."""
        http = FakeHttp(
            {SEED_URL: FakeResponse(html(meta='<meta name="viewport" content="x">'))}
        )

        result = await WebsiteCollector().collect(make_context(http=http))

        assert not any("viewport" in e.normalized_value for e in result.evidence)

    async def test_every_record_carries_its_source_url(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse(html())})

        result = await WebsiteCollector().collect(make_context(http=http))

        assert all(e.source_url == SEED_URL for e in result.evidence)
        assert all(e.collector == "website" for e in result.evidence)

    async def test_the_same_page_read_twice_yields_one_observation(self) -> None:
        evidence = EvidenceService()
        http = FakeHttp({SEED_URL: FakeResponse(html())})

        first = await WebsiteCollector().collect(
            make_context(http=http, evidence=evidence)
        )
        second = await WebsiteCollector().collect(
            make_context(http=http, evidence=evidence)
        )

        assert first.evidence
        assert second.evidence == []

    async def test_truncation_is_surfaced_in_metadata(self) -> None:
        """A bounded read must be visible as bounded."""
        links = "".join(f'<a rel="me" href="https://x.example/{i}">l</a>' for i in range(600))
        http = FakeHttp(
            {SEED_URL: FakeResponse(f"<html><body>{links}</body></html>")},
            default=FakeResponse(html()),
        )

        result = await WebsiteCollector().collect(
            make_context(http=http, depth=InvestigationDepth.QUICK)
        )

        assert "links" in result.metadata["truncated"]


class TestApplicability:
    async def test_without_an_http_client_it_is_skipped(self) -> None:
        result = await WebsiteCollector().collect(make_context(http=None))

        assert result.was_skipped is True

    async def test_without_website_seeds_it_is_skipped(self) -> None:
        context = make_context(
            seeds=[Seed(id="s", seed_type=SeedType.CITY, value="Elazığ")],
            http=FakeHttp(),
        )

        result = await WebsiteCollector().collect(context)

        assert result.was_skipped is True

    async def test_a_social_profile_seed_is_accepted(self) -> None:
        url = "https://social.example/erkan"
        http = FakeHttp({url: FakeResponse(html())})
        context = make_context(
            seeds=[Seed(id="s", seed_type=SeedType.PUBLIC_SOCIAL_PROFILE, value=url)],
            http=http,
        )

        result = await WebsiteCollector().collect(context)

        assert result.metadata["counts"]["read"] == 1

    async def test_duplicate_seed_urls_are_read_once(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse(html())})
        context = make_context(
            seeds=[website_seed(SEED_URL, "s1"), website_seed(SEED_URL, "s2")],
            http=http,
        )

        await WebsiteCollector().collect(context)

        assert http.requested == [SEED_URL]

    async def test_supports_requires_a_page_seed(self) -> None:
        collector = WebsiteCollector()

        assert collector.supports(make_context()) is True
        assert (
            collector.supports(
                make_context(seeds=[Seed(id="s", seed_type=SeedType.CITY, value="x")])
            )
            is False
        )


class TestRegistryIntegration:
    async def test_runs_under_the_collector_registry(self) -> None:
        http = FakeHttp({SEED_URL: FakeResponse(html())})
        registry = CollectorRegistry()
        registry.register(WebsiteCollector())

        run = await registry.run(make_context(http=http))

        assert len(run.succeeded) == 1
        assert run.evidence
