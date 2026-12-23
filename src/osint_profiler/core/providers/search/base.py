"""The contract every search provider satisfies.

Search is where an investigation stops working from what the operator supplied
and starts working from what the open web returns, so two things are settled
here rather than left to each provider.

**Results are untrusted input.** A provider returns titles, snippets and URLs
that ultimately come from third parties. Those URLs go on to be fetched and
those snippets go on to be read by a model, so they are validated at this
boundary — once, in one place — rather than in each collector that consumes
them.

**No provider is required.** The core has to run when no search key is
configured at all. Providers report their own availability and a missing one
degrades the investigation rather than ending it.

**A cloud engine does not run in strict_local (§7).** A query carries the
subject's name. `SearchProvider` refuses on behalf of its subclasses, as
`AIProvider` does, so an engine added later is covered without its author
knowing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import wraps
from typing import Any, ClassVar
from urllib.parse import urlsplit

from osint_profiler.config import PrivacyMode, get_settings

#: Schemes a search result may point at. Anything else is not a public web
#: page and must never reach the fetcher.
_FETCHABLE_SCHEMES = frozenset({"http", "https"})

#: Ceiling on how much text is kept from one result. Snippets are attacker-
#: influenced text destined for a model's context, so their size is bounded
#: here rather than discovered later.
MAX_SNIPPET_LENGTH = 1000
MAX_TITLE_LENGTH = 500


class SearchProviderError(RuntimeError):
    """Base class for search provider failures."""


class SearchProviderUnavailableError(SearchProviderError):
    """Raised when a provider cannot run — usually a missing API key.

    Distinct from a failed query: the caller can reasonably continue without
    this provider, whereas a genuine query failure may be worth retrying.
    """


class SearchQueryError(SearchProviderError):
    """Raised when a query is malformed or rejected by the provider."""


@dataclass(frozen=True, slots=True)
class SearchQuery:
    """What to search for.

    Kept provider-neutral: each provider translates these fields into its own
    parameters, so switching engines does not mean rewriting the callers.
    """

    text: str
    max_results: int = 10
    #: Restrict to one site, e.g. "github.com".
    site: str | None = None
    #: ISO language code hint, e.g. "tr".
    language: str | None = None
    #: ISO country code hint, e.g. "TR".
    region: str | None = None
    #: Zero-based offset for pagination.
    offset: int = 0

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise SearchQueryError("Search text is required")
        if self.max_results < 1:
            raise SearchQueryError("max_results must be at least 1")
        if self.offset < 0:
            raise SearchQueryError("offset cannot be negative")


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One result, normalized across providers.

    `rank` and `provider` are carried because evidence derived from a search
    has to be able to say where it came from and how prominently it appeared.
    """

    title: str
    url: str
    snippet: str = ""
    rank: int = 0
    provider: str = ""
    published_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """The results of one query, with the provenance the evidence layer needs."""

    query: SearchQuery
    results: list[SearchResult] = field(default_factory=list)
    provider: str = ""
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    #: True when these results were served from cache rather than the network.
    from_cache: bool = False
    #: Results the provider returned that were discarded as unusable.
    rejected: int = 0

    def __len__(self) -> int:
        return len(self.results)


def _refusing_search(
    method: Callable[..., Awaitable[SearchResponse]],
) -> Callable[..., Awaitable[SearchResponse]]:
    """`method`, unless the privacy mode forbids the provider to run."""

    @wraps(method)
    async def guarded(self: SearchProvider, *args: Any, **kwargs: Any) -> SearchResponse:
        refusal = self.privacy_refusal()
        if refusal:
            raise SearchProviderUnavailableError(refusal)
        return await method(self, *args, **kwargs)

    return guarded


def _refusing_check(method: Callable[..., bool]) -> Callable[..., bool]:
    @wraps(method)
    def guarded(self: SearchProvider) -> bool:
        return not self.privacy_refusal() and method(self)

    return guarded


class SearchProvider(ABC):
    """Interface implemented by every search backend."""

    #: Short stable identifier, e.g. "brave". Recorded on every result, and
    #: part of the cache key, so one provider's results are never attributed
    #: to another.
    name: str = "unnamed"

    #: Whether queries leave this machine. True unless a provider says
    #: otherwise, so forgetting to say gets it refused rather than trusted.
    is_cloud: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Put the privacy guard in front of whatever a provider defines."""
        super().__init_subclass__(**kwargs)
        if "search" in cls.__dict__:
            cls.search = _refusing_search(  # type: ignore[assignment, method-assign]
                cls.__dict__["search"]
            )
        if "is_available" in cls.__dict__:
            cls.is_available = _refusing_check(  # type: ignore[method-assign]
                cls.__dict__["is_available"]
            )

    def privacy_refusal(self) -> str:
        """Why the privacy mode forbids this provider, or empty if it does not."""
        if self.is_cloud and get_settings().privacy_mode is PrivacyMode.STRICT_LOCAL:
            return (
                f"{self.name} is a cloud search provider and the privacy mode is "
                "strict_local; nothing was sent. Set "
                "OSINT_PRIVACY_MODE=cloud_assisted to allow it"
            )
        return ""

    @abstractmethod
    async def search(self, query: SearchQuery) -> SearchResponse:
        """Run `query` and return normalized results.

        Raises SearchProviderUnavailableError if the provider is not
        configured, or SearchQueryError if the query itself was rejected.
        """

    def is_available(self) -> bool:
        """Whether this provider can currently run.

        Callers use this to skip an unconfigured provider instead of treating
        its absence as a failure.
        """
        return not self.privacy_refusal()

    def estimated_cost(self, query: SearchQuery) -> float:
        """Estimated cost in USD of running `query`.

        Zero by default: a self-hosted or free provider costs nothing, and the
        budget engine should not invent charges that were never incurred.
        """
        return 0.0


def normalize_results(
    raw: list[SearchResult], *, provider: str, start_rank: int = 1
) -> tuple[list[SearchResult], int]:
    """Validate and rank provider output.

    Returns the usable results and a count of those discarded. Rejecting here
    keeps unfetchable URLs and oversized text out of everything downstream.
    """
    usable: list[SearchResult] = []
    rejected = 0

    for item in raw:
        url = item.url.strip()
        if not _is_fetchable(url):
            rejected += 1
            continue

        usable.append(
            SearchResult(
                title=_truncate(item.title.strip(), MAX_TITLE_LENGTH),
                url=url,
                snippet=_truncate(item.snippet.strip(), MAX_SNIPPET_LENGTH),
                rank=start_rank + len(usable),
                provider=provider,
                published_at=item.published_at,
            )
        )

    return usable, rejected


def _is_fetchable(url: str) -> bool:
    """Whether `url` is a public web address worth passing on.

    Only a scheme and host check: whether the address may actually be reached
    is the network guard's decision at fetch time, and duplicating that logic
    here would let the two drift apart.
    """
    if not url:
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme.lower() in _FETCHABLE_SCHEMES and bool(parts.hostname)


def _truncate(text: str, limit: int) -> str:
    """Shorten `text` to `limit` characters, marking that it was cut."""
    return text if len(text) <= limit else text[: limit - 1] + "…"
