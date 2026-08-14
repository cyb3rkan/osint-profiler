"""Finding where a handle exists — and refusing to overclaim what that means.

The mechanic is simple: build a profile URL per platform, fetch it, decide
whether a profile is there. The discipline is in what gets recorded.

A handle existing on a platform is evidence that *the handle* exists. It is not
evidence that the target owns it. `erkan` on GitHub and `erkan` on Medium may
be two unrelated people, and treating the match as identity is precisely the
failure this platform calls critical. So every observation here is recorded
with `identity_uncertain=True`, which caps its reliability below MEDIUM in the
reliability service. Entity resolution decides ownership later, from
corroborating signals; this collector only supplies candidates.

Three outcomes are kept apart, because collapsing them loses information:

* **FOUND** — a profile is there.
* **NOT_FOUND** — the platform answered, and said no such handle.
* **UNKNOWN** — the platform did not give a usable answer (blocked, rate
  limited, timed out). Recording that as NOT_FOUND would turn "we could not
  look" into "it is not there", a false negative that reads as a fact.

Only FOUND produces evidence. The rest is reported as metadata so an operator
can see the difference between a clean absence and a failed check.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.username.platforms import (
    Platform,
    PlatformRegistry,
)
from osint_profiler.core.models import EvidenceType, InvestigationDepth, SeedType
from osint_profiler.core.reliability.service import SourceContext
from osint_profiler.core.security.http_client import HttpClientError

#: How many platform checks run at once. The HTTP client already spaces
#: requests per host, and each check here is a different host, so this bounds
#: the total rather than protecting any one site.
DEFAULT_MAX_CONCURRENCY = 4

#: How many platforms each depth level is willing to check per handle. QUICK
#: exists to be cheap; spending the whole roster on it would make the setting
#: meaningless.
PLATFORM_LIMIT_BY_DEPTH: dict[InvestigationDepth, int | None] = {
    InvestigationDepth.QUICK: 4,
    InvestigationDepth.STANDARD: None,
    InvestigationDepth.DEEP: None,
}

#: Bytes of a profile page worth inspecting for markers. Markers appear in the
#: head or early body; reading further only feeds a slow-drip response.
MARKER_SCAN_BYTES = 200_000


class ProfileStatus(StrEnum):
    """What a single platform check established."""

    FOUND = "found"
    NOT_FOUND = "not_found"
    #: The platform did not give a usable answer. Distinct from NOT_FOUND on
    #: purpose: "could not check" is not "is not there".
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ProfileCheck:
    """The outcome of checking one handle on one platform.

    Carries the `Platform` record itself rather than only its name, so that
    recording evidence does not have to look the platform up again — and so a
    test roster is honoured instead of being silently replaced by the default.
    """

    platform: Platform
    username: str
    url: str
    status: ProfileStatus
    status_code: int | None = None
    reason: str = ""

    @property
    def platform_name(self) -> str:
        return self.platform.name

    @property
    def found(self) -> bool:
        return self.status is ProfileStatus.FOUND


@dataclass(slots=True)
class UsernameCollector(Collector):
    """Checks supplied handles against a roster of public profile pages.

    Works only from handles the operator already gave — USERNAME and
    KNOWN_ALIAS seeds. It does not invent variants ("erkan1", "erkan_dev"):
    guessed handles belong to whoever registered them, and checking them
    produces candidates for people who are not the target.
    """

    name: str = "username"
    required_seed_types: frozenset[SeedType] = frozenset(
        {SeedType.USERNAME, SeedType.KNOWN_ALIAS}
    )

    registry: PlatformRegistry = field(default_factory=PlatformRegistry)
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY

    async def collect(self, context: CollectorContext) -> CollectorResult:
        """Check every supplied handle across the applicable platforms."""
        result = CollectorResult(collector_name=self.name)

        if context.http is None:
            return CollectorResult.skipped(
                self.name, "no HTTP client available to check profiles"
            )

        usernames = self._usernames(context)
        if not usernames:
            return CollectorResult.skipped(self.name, "no username seeds supplied")

        checks = await self._run_checks(context, usernames)

        for check in checks:
            if check.found:
                self._record(context, result, check)

        result.metadata.update(self._summarize(usernames, checks))
        return result

    def _usernames(self, context: CollectorContext) -> list[str]:
        """Return the distinct handles to check, in the order supplied."""
        seen: set[str] = set()
        ordered: list[str] = []
        for value in context.seed_values(SeedType.USERNAME, SeedType.KNOWN_ALIAS):
            handle = value.strip().lower()
            if handle and handle not in seen:
                seen.add(handle)
                ordered.append(handle)
        return ordered

    def _platforms_for(
        self, context: CollectorContext, username: str
    ) -> list[Platform]:
        """Return the platforms to check for this handle, within depth limits."""
        candidates = self.registry.for_username(username)
        limit = PLATFORM_LIMIT_BY_DEPTH.get(context.depth)
        return candidates if limit is None else candidates[:limit]

    async def _run_checks(
        self, context: CollectorContext, usernames: list[str]
    ) -> list[ProfileCheck]:
        """Check every (handle, platform) pair, bounded and in scope."""
        semaphore = asyncio.Semaphore(self.max_concurrency)
        tasks = []

        for username in usernames:
            for platform in self._platforms_for(context, username):
                url = platform.url_for(username)
                # Scope is authorization, so an unauthorized platform is not
                # checked at all rather than checked and filtered afterwards.
                if not context.in_scope(url):
                    continue
                tasks.append(self._check(context, platform, username, semaphore))

        if not tasks:
            return []
        return list(await asyncio.gather(*tasks))

    async def _check(
        self,
        context: CollectorContext,
        platform: Platform,
        username: str,
        semaphore: asyncio.Semaphore,
    ) -> ProfileCheck:
        """Check one handle on one platform, never raising."""
        url = platform.url_for(username)
        assert context.http is not None

        async with semaphore:
            try:
                response = await context.http.get(url)
            except HttpClientError as exc:
                return ProfileCheck(
                    platform=platform,
                    username=username,
                    url=url,
                    status=ProfileStatus.UNKNOWN,
                    reason=f"request failed: {exc}",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # one bad site, not a dead investigation
                return ProfileCheck(
                    platform=platform,
                    username=username,
                    url=url,
                    status=ProfileStatus.UNKNOWN,
                    reason=f"{type(exc).__name__}: {exc}",
                )

        return self._classify(platform, username, url, response)

    @staticmethod
    def _classify(
        platform: Platform,
        username: str,
        url: str,
        response: object,
    ) -> ProfileCheck:
        """Decide what a response says about the handle's existence."""
        status_code = getattr(response, "status_code", None)

        def outcome(status: ProfileStatus, reason: str) -> ProfileCheck:
            return ProfileCheck(
                platform=platform,
                username=username,
                url=url,
                status=status,
                status_code=status_code,
                reason=reason,
            )

        if status_code in {404, 410}:
            return outcome(ProfileStatus.NOT_FOUND, f"platform answered {status_code}")

        if status_code in {401, 403, 429}:
            # A wall or a rate limit says nothing about the handle. Reading it
            # either way would be inventing a result.
            return outcome(
                ProfileStatus.UNKNOWN,
                f"platform answered {status_code}; existence not established",
            )

        if status_code is None or not (200 <= int(status_code) < 300):
            return outcome(
                ProfileStatus.UNKNOWN, f"unusable response status {status_code}"
            )

        body = UsernameCollector._body(response)

        for marker in platform.absence_markers:
            if marker.lower() in body:
                return outcome(
                    ProfileStatus.NOT_FOUND, f"page carries absence marker {marker!r}"
                )

        if platform.presence_markers and not any(
            marker.lower() in body for marker in platform.presence_markers
        ):
            # 200 without the markers a real profile carries usually means an
            # interstitial or a soft-404, not a profile.
            return outcome(
                ProfileStatus.UNKNOWN,
                "200 response lacked the markers a real profile carries",
            )

        return outcome(ProfileStatus.FOUND, f"profile page returned {status_code}")

    @staticmethod
    def _body(response: object) -> str:
        """Return a bounded, lowercased slice of the response body."""
        content = getattr(response, "content", b"")
        if not isinstance(content, bytes):
            return ""
        return content[:MARKER_SCAN_BYTES].decode("utf-8", errors="replace").lower()

    @staticmethod
    def _record(
        context: CollectorContext, result: CollectorResult, check: ProfileCheck
    ) -> None:
        """Store a found profile as evidence, with ownership left open.

        `identity_uncertain=True` is the point of this method. The handle was
        observed; that the target owns it was not. The reliability service
        turns that into a sub-MEDIUM score, so nothing downstream can treat a
        name collision as a confirmed account.
        """
        platform = check.platform
        intake = context.evidence.submit(
            source_type=f"{platform.name}_profile",
            collector="username",
            raw_value=check.url,
            normalized_value=check.url,
            data_type=EvidenceType.PROFILE,
            source_url=check.url,
            source_kind=platform.source_kind,
            source_context=SourceContext(
                primary_source=True,
                # Never assume the handle belongs to the target. Entity
                # resolution establishes that from corroborating signals.
                identity_uncertain=True,
            ),
            confidence_explanation=(
                f"handle {check.username!r} has a public profile on "
                f"{platform.display_name}; ownership by the target is not established"
            ),
        )
        if not intake.is_duplicate:
            result.evidence.append(intake.evidence)

    @staticmethod
    def _summarize(
        usernames: list[str], checks: list[ProfileCheck]
    ) -> dict[str, object]:
        """Report what was checked and how each check turned out."""
        found = [c for c in checks if c.status is ProfileStatus.FOUND]
        not_found = [c for c in checks if c.status is ProfileStatus.NOT_FOUND]
        unknown = [c for c in checks if c.status is ProfileStatus.UNKNOWN]

        return {
            "usernames_checked": usernames,
            "platforms_checked": len(checks),
            "found": [{"platform": c.platform_name, "url": c.url} for c in found],
            "not_found": [c.platform_name for c in not_found],
            "unknown": [
                {"platform": c.platform_name, "reason": c.reason} for c in unknown
            ],
            "counts": {
                "found": len(found),
                "not_found": len(not_found),
                "unknown": len(unknown),
            },
        }
