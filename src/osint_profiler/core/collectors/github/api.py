"""Speaking GitHub's public REST dialect.

Separated from the collector so that one module knows GitHub's JSON shape and
the other makes intelligence decisions. When GitHub changes a field name, only
this file moves.

Three properties hold throughout.

**Public endpoints only.** Everything here is readable without authentication.
A token, when supplied, raises the rate limit from 60 requests an hour to 5000
— it does not unlock anything private, and it must not. Reaching data that
requires authorization is a different activity from public OSINT.

**A changed response degrades, never crashes.** Every field is read
defensively. An investigation that dies because an upstream API added a field
is worse than one that records slightly less.

**GitHub's own text is untrusted.** A bio, a repository description and a
profile name are all attacker-controlled free text that later reaches a model.
They are bounded and flattened here, at the point of entry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from osint_profiler.core.collectors.web.parser import clean_text

#: GitHub's public API root. Configurable so a test never guesses at a host
#: and an enterprise deployment can point elsewhere.
DEFAULT_API_ROOT = "https://api.github.com"

#: Ceilings on what one account may contribute. A profile with 2000
#: repositories is real; reading all of them is not proportionate to the
#: intelligence gained.
MAX_REPOSITORIES = 100
MAX_ORGANIZATIONS = 30
MAX_TEXT_LENGTH = 1_000

#: Bytes of an API response worth decoding. The HTTP client caps this too;
#: this is the parser refusing to be handed something absurd.
MAX_RESPONSE_BYTES = 1_000_000


class GitHubApiError(RuntimeError):
    """Raised when GitHub could not be read."""


class GitHubNotFoundError(GitHubApiError):
    """Raised when the account does not exist.

    Distinct from every other failure: this one is an answer. A rate limit or
    a network error is not evidence of absence.
    """


class GitHubRateLimitedError(GitHubApiError):
    """Raised when GitHub declined to answer because of rate limiting.

    Never absence. Recording a rate limit as "no such account" would turn a
    quota problem into a false intelligence finding.
    """


@dataclass(frozen=True, slots=True)
class GitHubProfile:
    """A public GitHub account, as GitHub reports it."""

    login: str
    profile_url: str
    api_url: str
    name: str = ""
    bio: str = ""
    company: str = ""
    location: str = ""
    blog: str = ""
    email: str = ""
    twitter_username: str = ""
    account_type: str = "User"
    public_repos: int = 0
    followers: int = 0
    following: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def is_organization(self) -> bool:
        """Whether this account is an organization rather than a person."""
        return self.account_type.lower() == "organization"


@dataclass(frozen=True, slots=True)
class GitHubRepository:
    """One public repository."""

    name: str
    full_name: str
    url: str
    description: str = ""
    language: str = ""
    homepage: str = ""
    topics: tuple[str, ...] = ()
    is_fork: bool = False
    stars: int = 0
    created_at: datetime | None = None
    pushed_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class GitHubOrganization:
    """One organization the account publicly belongs to."""

    login: str
    url: str
    description: str = ""


@dataclass(slots=True)
class GitHubAccount:
    """Everything read about one account."""

    profile: GitHubProfile
    repositories: list[GitHubRepository] = field(default_factory=list)
    organizations: list[GitHubOrganization] = field(default_factory=list)
    #: Set when a limit was reached, so a partial read is never mistaken for
    #: a complete one.
    truncated: list[str] = field(default_factory=list)

    @property
    def languages(self) -> list[str]:
        """Distinct languages across the repositories, most frequent first."""
        counts: dict[str, int] = {}
        for repo in self.repositories:
            if repo.language:
                counts[repo.language] = counts.get(repo.language, 0) + 1
        return sorted(counts, key=lambda name: (-counts[name], name))

    @property
    def original_repositories(self) -> list[GitHubRepository]:
        """Repositories the account created rather than forked.

        A fork says the account clicked a button. An original repository is
        where the technical signal is.
        """
        return [repo for repo in self.repositories if not repo.is_fork]


def _text(value: object, *, limit: int = MAX_TEXT_LENGTH) -> str:
    """Return `value` as bounded single-line text.

    Applied to every free-text field GitHub returns: bios and descriptions are
    written by whoever owns the account, and they eventually reach a model.
    """
    if not isinstance(value, str):
        return ""
    return clean_text(value, limit=limit)


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _timestamp(value: object) -> datetime | None:
    """Parse one of GitHub's ISO timestamps, if it is usable."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    # A timestamp in the future is not usable provenance; the evidence layer
    # would reject it anyway, so it is dropped where it is parsed.
    return None if parsed > datetime.now(UTC) else parsed


def parse_profile(payload: object) -> GitHubProfile | None:
    """Build a profile from GitHub's user response."""
    if not isinstance(payload, dict):
        return None

    login = payload.get("login")
    if not isinstance(login, str) or not login.strip():
        return None

    handle = login.strip()
    return GitHubProfile(
        login=handle,
        profile_url=_text(payload.get("html_url")) or f"https://github.com/{handle}",
        api_url=_text(payload.get("url")),
        name=_text(payload.get("name"), limit=200),
        bio=_text(payload.get("bio")),
        company=_text(payload.get("company"), limit=200),
        location=_text(payload.get("location"), limit=200),
        blog=_text(payload.get("blog"), limit=500),
        email=_text(payload.get("email"), limit=254),
        twitter_username=_text(payload.get("twitter_username"), limit=100),
        account_type=_text(payload.get("type"), limit=50) or "User",
        public_repos=_int(payload.get("public_repos")),
        followers=_int(payload.get("followers")),
        following=_int(payload.get("following")),
        created_at=_timestamp(payload.get("created_at")),
        updated_at=_timestamp(payload.get("updated_at")),
    )


def parse_repositories(payload: object) -> tuple[list[GitHubRepository], bool]:
    """Build repositories from GitHub's repo list, reporting truncation."""
    if not isinstance(payload, list):
        return [], False

    repositories: list[GitHubRepository] = []
    for entry in payload[:MAX_REPOSITORIES]:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            continue

        raw_topics = entry.get("topics")
        topics = (
            tuple(_text(t, limit=100) for t in raw_topics[:20] if isinstance(t, str))
            if isinstance(raw_topics, list)
            else ()
        )

        repositories.append(
            GitHubRepository(
                name=_text(name, limit=200),
                full_name=_text(entry.get("full_name"), limit=300),
                url=_text(entry.get("html_url"), limit=500),
                description=_text(entry.get("description")),
                language=_text(entry.get("language"), limit=100),
                homepage=_text(entry.get("homepage"), limit=500),
                topics=topics,
                is_fork=bool(entry.get("fork")),
                stars=_int(entry.get("stargazers_count")),
                created_at=_timestamp(entry.get("created_at")),
                pushed_at=_timestamp(entry.get("pushed_at")),
            )
        )

    return repositories, len(payload) > MAX_REPOSITORIES


def parse_organizations(payload: object) -> tuple[list[GitHubOrganization], bool]:
    """Build organizations from GitHub's org list, reporting truncation.

    Only publicly visible memberships appear here. A private membership is not
    something this tool tries to reach.
    """
    if not isinstance(payload, list):
        return [], False

    organizations: list[GitHubOrganization] = []
    for entry in payload[:MAX_ORGANIZATIONS]:
        if not isinstance(entry, dict):
            continue
        login = entry.get("login")
        if not isinstance(login, str) or not login.strip():
            continue

        handle = login.strip()
        organizations.append(
            GitHubOrganization(
                login=_text(handle, limit=200),
                url=_text(entry.get("html_url"), limit=500)
                or f"https://github.com/{handle}",
                description=_text(entry.get("description")),
            )
        )

    return organizations, len(payload) > MAX_ORGANIZATIONS


def decode_json(content: bytes | str) -> object:
    """Decode an API response body, refusing anything oversized or malformed."""
    raw = content if isinstance(content, bytes) else content.encode("utf-8")
    if len(raw) > MAX_RESPONSE_BYTES:
        raise GitHubApiError("GitHub response exceeded the size limit")

    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError) as exc:
        raise GitHubApiError("GitHub returned a malformed JSON body") from exc


def classify_status(status: int | None, headers: dict[str, Any] | None = None) -> None:
    """Raise the error matching an unsuccessful response status.

    A 403 or 429 from GitHub is usually the rate limit rather than a
    permission problem, and the remaining-quota header distinguishes them.
    Either way it is not absence.
    """
    if status is None:
        raise GitHubApiError("GitHub gave no usable response status")
    if 200 <= status < 300:
        return
    if status == 404:
        raise GitHubNotFoundError("GitHub reports no such account")
    if status in (403, 429):
        raise GitHubRateLimitedError(
            f"GitHub declined the request ({status}); rate limited"
            + _rate_limit_hint(headers)
        )
    if status == 401:
        raise GitHubApiError("GitHub rejected the token; check GITHUB_TOKEN")
    raise GitHubApiError(f"GitHub returned HTTP {status}")


def _rate_limit_hint(headers: dict[str, Any] | None) -> str:
    """Append when the quota resets, if GitHub said."""
    if not headers:
        return ""
    for key, value in headers.items():
        if key.lower() == "x-ratelimit-reset":
            return f"; quota resets at {value}"
    return ""


def profile_endpoint(login: str, *, api_root: str = DEFAULT_API_ROOT) -> str:
    return f"{api_root.rstrip('/')}/users/{login}"


def repositories_endpoint(
    login: str, *, api_root: str = DEFAULT_API_ROOT, per_page: int = MAX_REPOSITORIES
) -> str:
    # Sorted by most recently pushed: when the list is capped, what remains is
    # the account's current work rather than an arbitrary slice.
    return (
        f"{api_root.rstrip('/')}/users/{login}/repos"
        f"?per_page={min(per_page, MAX_REPOSITORIES)}&sort=pushed&type=owner"
    )


def organizations_endpoint(login: str, *, api_root: str = DEFAULT_API_ROOT) -> str:
    return f"{api_root.rstrip('/')}/users/{login}/orgs?per_page={MAX_ORGANIZATIONS}"
