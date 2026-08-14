"""Reading the public pages an investigation was pointed at.

The collector fetches pages, extracts identity-relevant structure, and turns
what it finds into evidence. Two distinctions carry most of the weight.

**Who vouches for the page.** A site the operator supplied as a WEBSITE seed
is the target's own — a first-party claim. A page reached by following a link
off that site is not: it is somewhere the target linked to, which says nothing
about who wrote it. The two are scored differently, and the difference is not
cosmetic. Treating a linked-to page as target-owned is how one person's blog
post becomes another person's biography.

**What a link claims.** ``rel="me"`` is the web's standard first-party
identity assertion: the site is saying "that profile is also me". An ordinary
anchor asserts nothing. Only the former is recorded as an ownership signal.

Depth is bounded and small. This is not a crawler: it reads the pages it was
given and, at greater depth, the identity links those pages declare. It does
not walk a site. Unbounded traversal is what turns an investigation into the
"dıdısının dıdısı" problem the platform exists to avoid.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.web.parser import (
    IDENTITY_META_NAMES,
    PageLink,
    ParsedPage,
    clean_text,
    parse_page,
)
from osint_profiler.core.models import EvidenceType, InvestigationDepth, SeedType
from osint_profiler.core.reliability.service import SourceContext, SourceKind
from osint_profiler.core.security.http_client import HttpClientError

#: How many pages may be fetched at once.
DEFAULT_MAX_CONCURRENCY = 3

#: How far from the supplied pages this collector will follow identity links.
#: Zero means "read only what was given". Even at DEEP this stays small: each
#: hop away from a supplied seed weakens the claim that the page is about the
#: right person.
FOLLOW_DEPTH_BY_LEVEL: dict[InvestigationDepth, int] = {
    InvestigationDepth.QUICK: 0,
    InvestigationDepth.STANDARD: 1,
    InvestigationDepth.DEEP: 2,
}

#: Ceiling on total pages per run, whatever the depth. A page that declares
#: fifty rel="me" links must not turn into fifty fetches.
MAX_PAGES_BY_LEVEL: dict[InvestigationDepth, int] = {
    InvestigationDepth.QUICK: 5,
    InvestigationDepth.STANDARD: 15,
    InvestigationDepth.DEEP: 40,
}

#: Content types worth parsing as HTML. Anything else is fetched by a
#: collector that understands it, not guessed at here.
_HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")


@dataclass(frozen=True, slots=True)
class PageVisit:
    """One page that was read, and how far from a seed it was."""

    url: str
    page: ParsedPage
    #: 0 for a supplied page, 1 for one it linked to, and so on.
    hops: int
    #: Whether the target demonstrably controls this page.
    target_owned: bool


@dataclass(slots=True)
class WebsiteCollector(Collector):
    """Reads supplied public pages and the identity links they declare."""

    name: str = "website"
    required_seed_types: frozenset[SeedType] = frozenset(
        {SeedType.WEBSITE, SeedType.PUBLIC_SOCIAL_PROFILE}
    )

    max_concurrency: int = DEFAULT_MAX_CONCURRENCY

    async def collect(self, context: CollectorContext) -> CollectorResult:
        """Fetch the supplied pages, then their identity links within depth."""
        result = CollectorResult(collector_name=self.name)

        if context.http is None:
            return CollectorResult.skipped(
                self.name, "no HTTP client available to fetch pages"
            )

        seeds = self._seed_urls(context)
        if not seeds:
            return CollectorResult.skipped(self.name, "no website seeds supplied")

        visits, failures = await self._walk(context, seeds)

        for visit in visits:
            self._record(context, result, visit)

        result.metadata.update(self._summarize(seeds, visits, failures))
        return result

    def _seed_urls(self, context: CollectorContext) -> list[str]:
        """Return the distinct supplied page URLs, in the order given."""
        seen: set[str] = set()
        ordered: list[str] = []
        for value in context.seed_values(
            SeedType.WEBSITE, SeedType.PUBLIC_SOCIAL_PROFILE
        ):
            url = value.strip()
            if url and url not in seen:
                seen.add(url)
                ordered.append(url)
        return ordered

    async def _walk(
        self, context: CollectorContext, seeds: list[str]
    ) -> tuple[list[PageVisit], list[dict[str, str]]]:
        """Read the seed pages, then follow identity links breadth-first.

        Breadth-first rather than depth-first on purpose: when the page budget
        runs out, what has been read is everything close to the seeds, which
        is the material most likely to be about the right person.
        """
        max_hops = FOLLOW_DEPTH_BY_LEVEL.get(context.depth, 1)
        max_pages = MAX_PAGES_BY_LEVEL.get(context.depth, 15)

        semaphore = asyncio.Semaphore(self.max_concurrency)
        visited: set[str] = set()
        visits: list[PageVisit] = []
        failures: list[dict[str, str]] = []

        # Seed pages are target-owned; anything reached from them is not.
        frontier: list[tuple[str, int, bool]] = [(url, 0, True) for url in seeds]

        while frontier and len(visits) < max_pages:
            # Filter first, then take what the page budget still allows, so a
            # run of already-seen or out-of-scope URLs cannot consume the
            # budget and starve the pages behind them.
            eligible = [
                (url, hops, owned)
                for url, hops, owned in frontier
                if self._should_visit(context, url, visited)
            ]
            batch = eligible[: max_pages - len(visits)]
            frontier = []
            if not batch:
                break

            for url, _, _ in batch:
                visited.add(url)

            fetched = await asyncio.gather(
                *(
                    self._fetch(context, url, hops, owned, semaphore)
                    for url, hops, owned in batch
                )
            )

            for outcome in fetched:
                if isinstance(outcome, PageVisit):
                    visits.append(outcome)
                    if outcome.hops < max_hops:
                        frontier.extend(self._next_hops(context, outcome, visited))
                else:
                    failures.append(outcome)

        return visits, failures

    def _should_visit(
        self, context: CollectorContext, url: str, visited: set[str]
    ) -> bool:
        """Whether this URL is new and authorized."""
        return url not in visited and context.in_scope(url)

    @staticmethod
    def _next_hops(
        context: CollectorContext, visit: PageVisit, visited: set[str]
    ) -> list[tuple[str, int, bool]]:
        """Return the identity links worth following from this page.

        Only ``rel="me"`` links. Ordinary anchors are recorded as evidence
        where relevant but never followed: following them is how a collector
        wanders off into pages about other people.
        """
        candidates: list[tuple[str, int, bool]] = []
        for link in visit.page.identity_links:
            if link.url in visited or not context.in_scope(link.url):
                continue
            # A rel="me" from a page the target owns is an ownership claim the
            # target made. From a page they merely linked to, it is someone
            # else's claim, and ownership does not carry across.
            candidates.append((link.url, visit.hops + 1, False))
        return candidates

    async def _fetch(
        self,
        context: CollectorContext,
        url: str,
        hops: int,
        target_owned: bool,
        semaphore: asyncio.Semaphore,
    ) -> PageVisit | dict[str, str]:
        """Fetch and parse one page, returning a failure record rather than raising."""
        assert context.http is not None

        async with semaphore:
            try:
                response = await context.http.get(url)
            except HttpClientError as exc:
                return {"url": url, "reason": f"fetch failed: {exc}"}
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # one bad page, not a dead investigation
                return {"url": url, "reason": f"{type(exc).__name__}: {exc}"}

        status = getattr(response, "status_code", None)
        if status is None or not (200 <= int(status) < 300):
            return {"url": url, "reason": f"unusable response status {status}"}

        if not self._is_html(response):
            return {
                "url": url,
                "reason": "not an HTML page; a document collector handles this",
            }

        # The final URL after redirects is what was actually read, and is what
        # links on the page resolve against.
        final_url = getattr(response, "final_url", url) or url
        page = parse_page(self._text_of(response), url=final_url)

        return PageVisit(url=final_url, page=page, hops=hops, target_owned=target_owned)

    @staticmethod
    def _is_html(response: object) -> bool:
        """Whether the response declares itself as HTML."""
        headers = getattr(response, "headers", {}) or {}
        content_type = ""
        for key, value in headers.items():
            if key.lower() == "content-type":
                content_type = str(value).lower()
                break
        # An absent Content-Type is common on small personal sites; parsing is
        # bounded and safe, so it is attempted rather than refused.
        if not content_type:
            return True
        return any(kind in content_type for kind in _HTML_CONTENT_TYPES)

    @staticmethod
    def _text_of(response: object) -> str:
        content = getattr(response, "content", b"")
        if isinstance(content, bytes):
            return content.decode("utf-8", errors="replace")
        return str(getattr(response, "text", ""))

    # -- evidence ---------------------------------------------------------

    def _record(
        self, context: CollectorContext, result: CollectorResult, visit: PageVisit
    ) -> None:
        """Turn one page into evidence records."""
        source_context = self._source_context_for(visit)
        source_kind = (
            SourceKind.TARGET_OWNED if visit.target_owned else SourceKind.UNKNOWN
        )

        def submit(
            raw: str, data_type: EvidenceType, *, note: str, normalized: str | None = None
        ) -> None:
            intake = context.evidence.submit(
                source_type="website",
                collector=self.name,
                raw_value=raw,
                normalized_value=normalized or raw,
                data_type=data_type,
                source_url=visit.url,
                source_kind=source_kind,
                source_context=source_context,
                confidence_explanation=note,
            )
            if not intake.is_duplicate:
                result.evidence.append(intake.evidence)

        page = visit.page
        origin = "target-owned page" if visit.target_owned else f"page {visit.hops} hop(s) away"

        submit(
            visit.url,
            EvidenceType.WEBSITE,
            note=f"{origin} was reachable and parsed",
        )

        if page.title:
            submit(
                page.title,
                EvidenceType.OBSERVATION,
                note=f"page title on {origin}",
            )

        for name in sorted(IDENTITY_META_NAMES & page.meta.keys()):
            value = page.meta[name]
            if value:
                submit(
                    f"{name}: {value}",
                    EvidenceType.OBSERVATION,
                    note=f"{name} metadata on {origin}",
                )

        for link in page.identity_links:
            self._record_identity_link(context, result, visit, link)

    @staticmethod
    def _record_identity_link(
        context: CollectorContext,
        result: CollectorResult,
        visit: PageVisit,
        link: PageLink,
    ) -> None:
        """Record a rel="me" link as the ownership claim it is.

        Recorded as a claim by the page, not as a fact. When the page is one
        the target owns, that claim is first-party and worth something. When
        it is not, it is a third party asserting an identity, which is exactly
        the kind of statement that must not be promoted to a confirmed link.
        """
        intake = context.evidence.submit(
            source_type="website",
            collector="website",
            raw_value=link.url,
            normalized_value=link.url,
            data_type=EvidenceType.RELATION,
            source_url=visit.url,
            source_kind=(
                SourceKind.TARGET_OWNED if visit.target_owned else SourceKind.UNKNOWN
            ),
            source_context=SourceContext(
                target_controlled=visit.target_owned,
                primary_source=visit.target_owned,
                # A page the target does not own claiming an identity is not a
                # confirmed link, however plainly it is stated.
                identity_uncertain=not visit.target_owned,
            ),
            confidence_explanation=(
                f'rel="me" link declared by {visit.url}'
                + (
                    "; a first-party ownership claim"
                    if visit.target_owned
                    else "; claimed by a page the target does not demonstrably own"
                )
            ),
        )
        if not intake.is_duplicate:
            result.evidence.append(intake.evidence)

    @staticmethod
    def _source_context_for(visit: PageVisit) -> SourceContext:
        """Describe what was established about this page.

        Everything here is something the collector actually determined. Nothing
        is assumed flattering: a page found by following a link is marked
        identity-uncertain, which caps it below MEDIUM.
        """
        page = visit.page
        return SourceContext(
            target_controlled=visit.target_owned,
            primary_source=visit.target_owned,
            attributed=bool(page.meta_value("author", "og:site_name")),
            dated=bool(
                page.meta_value(
                    "article:published_time", "date", "datepublished", "og:updated_time"
                )
            ),
            identity_uncertain=not visit.target_owned,
        )

    @staticmethod
    def _summarize(
        seeds: list[str],
        visits: list[PageVisit],
        failures: list[dict[str, str]],
    ) -> dict[str, object]:
        """Report what was read, what was skipped, and what could not be read."""
        truncated = sorted({item for v in visits for item in v.page.truncated})
        return {
            "seed_pages": seeds,
            "pages_read": [
                {
                    "url": v.url,
                    "hops": v.hops,
                    "target_owned": v.target_owned,
                    "title": clean_text(v.page.title, limit=120),
                    "identity_links": len(v.page.identity_links),
                }
                for v in visits
            ],
            "failures": failures,
            "counts": {
                "read": len(visits),
                "failed": len(failures),
                "identity_links": sum(len(v.page.identity_links) for v in visits),
            },
            # Surfaced so a bounded read is never mistaken for a complete one.
            "truncated": truncated,
        }
