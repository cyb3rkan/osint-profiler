"""Public GitHub intelligence.

GitHub is unusually productive for this kind of work: an account states a name,
a company, a location, a personal site and a Twitter handle in one place, and
the repositories around it describe what the person actually builds. All of it
is public and readable without authentication.

That density is also the risk. The same handle on GitHub and elsewhere is not
one person, and an account rich in detail is easy to over-trust. So the
collector keeps two things straight.

**Where the account came from.** A GitHub profile the operator supplied — as a
seed URL, or as an explicitly given account — is the target's. A profile found
by taking a USERNAME seed and assuming the same handle on GitHub is a
*candidate*: the handle matched, nothing else did. Candidates are recorded
identity-uncertain, which caps them below MEDIUM, and entity resolution decides
later whether the account is really theirs.

**What GitHub says versus what is true.** A profile's `company` and `location`
are free text the account owner typed. They are recorded as claims made on the
profile, not as established employment or residence.

The collector runs unauthenticated, against GitHub's 60-requests-an-hour
public quota. That is why depth caps how many accounts are read and why QUICK
reads the profile alone. Authenticated access — a token raises the quota to
5000 without unlocking anything private — needs per-request headers, which the
shared HTTP client does not yet carry; until it does, rate limiting is handled
by staying within the public quota and reporting honestly when it is hit.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.github.api import (
    DEFAULT_API_ROOT,
    GitHubAccount,
    GitHubApiError,
    GitHubNotFoundError,
    GitHubProfile,
    GitHubRateLimitedError,
    classify_status,
    decode_json,
    organizations_endpoint,
    parse_organizations,
    parse_profile,
    parse_repositories,
    profile_endpoint,
    repositories_endpoint,
)
from osint_profiler.core.models import EvidenceType, InvestigationDepth, SeedType
from osint_profiler.core.reliability.service import SourceContext, SourceKind
from osint_profiler.core.security.http_client import HttpClientError

#: Handles GitHub will actually issue: alphanumeric with single hyphens,
#: 39 characters at most. Checking locally avoids a request that could only
#: have come back empty.
_LOGIN_RE = re.compile(r"^[a-z\d](?:[a-z\d]|-(?=[a-z\d])){0,38}$", re.IGNORECASE)

#: Recognizes a GitHub profile URL and extracts the account from it.
_PROFILE_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/(?P<login>[^/?#]+)/?$", re.IGNORECASE
)

#: Paths that look like accounts but are GitHub's own pages.
_RESERVED_LOGINS = frozenset(
    {
        "about", "blog", "contact", "enterprise", "explore", "features",
        "login", "marketplace", "new", "orgs", "pricing", "pulls", "search",
        "settings", "signup", "sponsors", "topics", "trending", "issues",
        "notifications", "codespaces", "collections", "events", "security",
    }
)

#: How many accounts one run will read, by depth. Each account costs up to
#: three API calls against a 60-per-hour unauthenticated quota.
MAX_ACCOUNTS_BY_DEPTH: dict[InvestigationDepth, int] = {
    InvestigationDepth.QUICK: 1,
    InvestigationDepth.STANDARD: 3,
    InvestigationDepth.DEEP: 8,
}

#: Whether repositories and organizations are read, by depth. QUICK reads the
#: profile alone — it is one request instead of three.
FETCH_DETAIL_BY_DEPTH: dict[InvestigationDepth, bool] = {
    InvestigationDepth.QUICK: False,
    InvestigationDepth.STANDARD: True,
    InvestigationDepth.DEEP: True,
}

#: Languages worth recording per account. The long tail is noise.
MAX_LANGUAGES_RECORDED = 10

#: Repositories worth recording individually.
MAX_REPOS_RECORDED = 25

#: Signature of the evidence-submitting closure the recording helpers are
#: handed. Named so those helpers stay statically checked rather than falling
#: back to an untyped callback.
Submit = Callable[..., None]


@dataclass(frozen=True, slots=True)
class AccountCandidate:
    """One account to read, and why it is being read."""

    login: str
    #: True when the operator supplied this account rather than the collector
    #: deriving it from a bare handle.
    supplied: bool
    origin: str


@dataclass(slots=True)
class GitHubCollector(Collector):
    """Reads public GitHub accounts named by, or derived from, the seeds."""

    name: str = "github"
    required_seed_types: frozenset[SeedType] = frozenset(
        {
            SeedType.USERNAME,
            SeedType.KNOWN_ALIAS,
            SeedType.WEBSITE,
            SeedType.PUBLIC_SOCIAL_PROFILE,
        }
    )

    api_root: str = DEFAULT_API_ROOT
    max_concurrency: int = 2

    async def collect(self, context: CollectorContext) -> CollectorResult:
        """Read the candidate accounts and record what they publicly state."""
        result = CollectorResult(collector_name=self.name)

        if context.http is None:
            return CollectorResult.skipped(
                self.name, "no HTTP client available to reach GitHub"
            )

        candidates = self._candidates(context)
        if not candidates:
            return CollectorResult.skipped(
                self.name, "no seeds naming or implying a GitHub account"
            )

        accounts, failures = await self._read_all(context, candidates)

        for candidate, account in accounts:
            self._record(context, result, candidate, account)

        result.metadata.update(self._summarize(candidates, accounts, failures))
        return result

    # -- candidate selection ---------------------------------------------

    def _candidates(self, context: CollectorContext) -> list[AccountCandidate]:
        """Work out which accounts to read, and how strong each claim is.

        Supplied profile URLs come first: they are the operator's assertion
        that this is the target's account. Bare handles follow as candidates.
        """
        limit = MAX_ACCOUNTS_BY_DEPTH.get(context.depth, 3)
        seen: set[str] = set()
        supplied: list[AccountCandidate] = []
        derived: list[AccountCandidate] = []

        for url in context.seed_values(
            SeedType.WEBSITE, SeedType.PUBLIC_SOCIAL_PROFILE
        ):
            login = self._login_from_url(url)
            if login and login.lower() not in seen:
                seen.add(login.lower())
                supplied.append(
                    AccountCandidate(login=login, supplied=True, origin=url)
                )

        for handle in context.seed_values(SeedType.USERNAME, SeedType.KNOWN_ALIAS):
            login = handle.strip()
            if not self._is_plausible_login(login) or login.lower() in seen:
                continue
            seen.add(login.lower())
            derived.append(
                AccountCandidate(
                    login=login,
                    supplied=False,
                    origin=f"handle {login!r} supplied as a seed",
                )
            )

        return (supplied + derived)[:limit]

    @staticmethod
    def _login_from_url(url: str) -> str | None:
        """Extract an account from a GitHub profile URL, if it is one."""
        match = _PROFILE_URL_RE.match(url.strip())
        if not match:
            return None
        login = match.group("login")
        if login.lower() in _RESERVED_LOGINS or not _LOGIN_RE.match(login):
            return None
        return login

    @staticmethod
    def _is_plausible_login(handle: str) -> bool:
        """Whether GitHub could ever have issued this handle."""
        return bool(_LOGIN_RE.match(handle)) and handle.lower() not in _RESERVED_LOGINS

    # -- reading ----------------------------------------------------------

    async def _read_all(
        self, context: CollectorContext, candidates: list[AccountCandidate]
    ) -> tuple[list[tuple[AccountCandidate, GitHubAccount]], list[dict[str, str]]]:
        """Read every candidate, keeping failures out of the results."""
        semaphore = asyncio.Semaphore(self.max_concurrency)
        outcomes = await asyncio.gather(
            *(self._read_one(context, c, semaphore) for c in candidates)
        )

        accounts: list[tuple[AccountCandidate, GitHubAccount]] = []
        failures: list[dict[str, str]] = []
        for candidate, outcome in zip(candidates, outcomes, strict=True):
            if isinstance(outcome, GitHubAccount):
                accounts.append((candidate, outcome))
            else:
                failures.append(outcome)
        return accounts, failures

    async def _read_one(
        self,
        context: CollectorContext,
        candidate: AccountCandidate,
        semaphore: asyncio.Semaphore,
    ) -> GitHubAccount | dict[str, str]:
        """Read one account, returning a failure record rather than raising."""
        async with semaphore:
            try:
                profile_payload = await self._get(
                    context, profile_endpoint(candidate.login, api_root=self.api_root)
                )
            except GitHubNotFoundError:
                return {
                    "login": candidate.login,
                    "outcome": "not_found",
                    "reason": "GitHub reports no such account",
                }
            except GitHubRateLimitedError as exc:
                # Explicitly not absence. Without a token the quota is 60/hour,
                # and treating exhaustion as "no account" would be a fabricated
                # negative finding.
                return {
                    "login": candidate.login,
                    "outcome": "rate_limited",
                    "reason": str(exc),
                }
            except (GitHubApiError, HttpClientError) as exc:
                return {
                    "login": candidate.login,
                    "outcome": "error",
                    "reason": str(exc),
                }
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # one bad account, not a dead run
                return {
                    "login": candidate.login,
                    "outcome": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                }

            profile = parse_profile(profile_payload)
            if profile is None:
                return {
                    "login": candidate.login,
                    "outcome": "error",
                    "reason": "GitHub returned an unrecognized profile shape",
                }

            account = GitHubAccount(profile=profile)

            if FETCH_DETAIL_BY_DEPTH.get(context.depth, True):
                await self._read_detail(context, account)

            return account

    async def _read_detail(
        self, context: CollectorContext, account: GitHubAccount
    ) -> None:
        """Add repositories and organizations, tolerating either failing.

        Detail is supplementary: the profile is already recorded, so a failure
        here reduces what is known rather than discarding the account.
        """
        login = account.profile.login

        try:
            payload = await self._get(
                context, repositories_endpoint(login, api_root=self.api_root)
            )
        except (GitHubApiError, HttpClientError):
            account.truncated.append("repositories")
        else:
            repositories, capped = parse_repositories(payload)
            account.repositories = repositories
            if capped:
                account.truncated.append("repositories")

        try:
            payload = await self._get(
                context, organizations_endpoint(login, api_root=self.api_root)
            )
        except (GitHubApiError, HttpClientError):
            account.truncated.append("organizations")
        else:
            organizations, capped = parse_organizations(payload)
            account.organizations = organizations
            if capped:
                account.truncated.append("organizations")

    async def _get(self, context: CollectorContext, url: str) -> object:
        """Fetch and decode one API response."""
        assert context.http is not None
        context.check_scope(url)

        response = await context.http.get(url)
        classify_status(
            getattr(response, "status_code", None), getattr(response, "headers", None)
        )
        return decode_json(getattr(response, "content", b""))

    # -- evidence ---------------------------------------------------------

    def _record(
        self,
        context: CollectorContext,
        result: CollectorResult,
        candidate: AccountCandidate,
        account: GitHubAccount,
    ) -> None:
        """Record what this account publicly states."""
        profile = account.profile
        source_url = profile.profile_url
        supplied = candidate.supplied

        # A supplied account is the target's; a derived one shares a handle and
        # nothing more. That difference is what stops a name collision from
        # becoming a confirmed technical footprint.
        source_context = SourceContext(
            target_controlled=supplied,
            primary_source=True,
            attributed=bool(profile.name),
            dated=profile.created_at is not None,
            identity_uncertain=not supplied,
        )
        origin = (
            "account supplied as a seed"
            if supplied
            else "account matched by handle only; ownership unestablished"
        )

        def submit(
            raw: str,
            data_type: EvidenceType,
            *,
            note: str,
            url: str | None = None,
        ) -> None:
            intake = context.evidence.submit(
                source_type="github",
                collector=self.name,
                raw_value=raw,
                normalized_value=raw,
                data_type=data_type,
                source_url=url or source_url,
                source_kind=SourceKind.CODE_HOSTING,
                source_context=source_context,
                observed_at=profile.updated_at,
                confidence_explanation=f"{note}; {origin}",
            )
            if not intake.is_duplicate:
                result.evidence.append(intake.evidence)

        submit(
            source_url,
            EvidenceType.PROFILE,
            note=f"public GitHub account {profile.login!r}",
        )

        self._record_profile_claims(profile, submit)
        self._record_repositories(account, submit)
        self._record_organizations(account, submit)

    @staticmethod
    def _record_profile_claims(profile: GitHubProfile, submit: Submit) -> None:
        """Record the free-text fields as claims the account makes.

        Phrased as claims throughout. `company` and `location` are strings the
        account owner typed; they are a lead worth corroborating, not an
        established employer or residence.

        Each value is prefixed with the kind of thing it is. The note beside it
        says the same in prose, but only the prefix is machine-readable: the
        claims layer reads `"<kind>: <value>"` and falls back to OTHER without
        it, and OTHER never becomes a graph node. Before the prefixes, a real
        name and a stated city were collected correctly and then vanished — the
        evidence held them, nothing downstream could see them, and the exposure
        score reported both as never examined.
        """
        claims = [
            (profile.name, "display_name", "display name on the profile"),
            # No prefix: a bio is prose, and labelling it as any one kind of
            # claim would assert a structure it does not have.
            (profile.bio, "", "bio text on the profile"),
            (
                profile.company,
                "affiliation",
                "employer claimed on the profile, not independently confirmed",
            ),
            (
                profile.location,
                "location",
                "location claimed on the profile, not independently confirmed",
            ),
            (
                profile.email,
                "email",
                "contact address the account chose to publish",
            ),
        ]
        for value, prefix, note in claims:
            if value:
                labelled = f"{prefix}: {value}" if prefix else value
                submit(labelled, EvidenceType.OBSERVATION, note=note)

        if profile.blog:
            # A personal site linked from a profile is an ownership claim the
            # account makes, which is why it is a relation rather than a note.
            submit(
                profile.blog,
                EvidenceType.RELATION,
                note="website linked from the GitHub profile",
            )

        if profile.twitter_username:
            submit(
                f"twitter:{profile.twitter_username}",
                EvidenceType.RELATION,
                note="Twitter/X handle declared on the GitHub profile",
            )

    @staticmethod
    def _record_repositories(account: GitHubAccount, submit: Submit) -> None:
        """Record original repositories and the languages behind them."""
        originals = account.original_repositories

        for repo in originals[:MAX_REPOS_RECORDED]:
            submit(
                repo.url or repo.full_name,
                EvidenceType.WEBSITE,
                note=f"public repository {repo.full_name!r}",
                url=repo.url or None,
            )
            if repo.description:
                submit(
                    f"{repo.name}: {repo.description}",
                    EvidenceType.OBSERVATION,
                    note=f"description of repository {repo.full_name!r}",
                    url=repo.url or None,
                )

        for language in account.languages[:MAX_LANGUAGES_RECORDED]:
            submit(
                language,
                EvidenceType.OBSERVATION,
                note="language used across the account's public repositories",
            )

    @staticmethod
    def _record_organizations(account: GitHubAccount, submit: Submit) -> None:
        """Record publicly visible organization memberships."""
        for org in account.organizations:
            submit(
                org.url,
                EvidenceType.RELATION,
                note=f"publicly visible membership of organization {org.login!r}",
                url=org.url,
            )

    @staticmethod
    def _summarize(
        candidates: list[AccountCandidate],
        accounts: list[tuple[AccountCandidate, GitHubAccount]],
        failures: list[dict[str, str]],
    ) -> dict[str, object]:
        """Report what was read and — separately — what could not be."""
        rate_limited = [f for f in failures if f["outcome"] == "rate_limited"]
        return {
            "candidates": [
                {"login": c.login, "supplied": c.supplied, "origin": c.origin}
                for c in candidates
            ],
            "accounts_read": [
                {
                    "login": account.profile.login,
                    "supplied": candidate.supplied,
                    "repositories": len(account.original_repositories),
                    "organizations": len(account.organizations),
                    "languages": account.languages[:MAX_LANGUAGES_RECORDED],
                    "truncated": account.truncated,
                }
                for candidate, account in accounts
            ],
            "failures": failures,
            "counts": {
                "read": len(accounts),
                "not_found": len([f for f in failures if f["outcome"] == "not_found"]),
                "rate_limited": len(rate_limited),
                "errors": len([f for f in failures if f["outcome"] == "error"]),
            },
            # Surfaced because a rate-limited run has gaps that are not
            # absence, and an operator must be able to tell the difference.
            "incomplete_due_to_rate_limit": bool(rate_limited),
        }
