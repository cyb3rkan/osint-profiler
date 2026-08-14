"""Cache for fetches and searches, so the same work is never paid for twice.

Several collectors and agents look at overlapping ground: a page found through
search is often the same page linked from a profile already retrieved. Without
a cache each of them fetches it again, which costs budget, adds latency, and
puts avoidable load on the sites being queried.

The cache is bounded. An investigation that runs deep can enumerate a great
many URLs, and an unbounded dictionary of response bodies is a slow memory
leak that only shows up on the runs that matter most.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from osint_profiler.core.cache.fingerprint import search_fingerprint, url_fingerprint


@dataclass(slots=True)
class CacheConfig:
    """Limits and lifetimes for cached entries."""

    #: How long an entry stays usable. Public pages change slowly relative to
    #: a single investigation, but not so slowly that a day-old copy is safe
    #: to treat as current.
    ttl_seconds: int = 3600

    #: Longest an entry may live regardless of TTL refreshes.
    max_entries: int = 1000


@dataclass(slots=True)
class CacheEntry[ValueT]:
    """A cached value together with when it stops being usable."""

    key: str
    value: ValueT
    stored_at: datetime
    expires_at: datetime

    def is_fresh(self, *, now: datetime | None = None) -> bool:
        """Return whether this entry may still be served."""
        return (now or datetime.now(UTC)) < self.expires_at


@dataclass(slots=True)
class CacheStats:
    """Counters for reporting how much work the cache saved."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups served from cache; 0.0 when nothing was asked."""
        return self.hits / self.lookups if self.lookups else 0.0


class CacheService[ValueT]:
    """A bounded, TTL-based cache keyed by request fingerprint.

    Eviction is least-recently-used: in an investigation the pages being
    actively correlated are the ones worth keeping, and those are exactly the
    ones being read.
    """

    def __init__(self, config: CacheConfig | None = None) -> None:
        self.config = config or CacheConfig()
        self.stats = CacheStats()
        self._entries: OrderedDict[str, CacheEntry[ValueT]] = OrderedDict()

    # -- Keyed access ------------------------------------------------------

    def get_by_key(self, key: str, *, now: datetime | None = None) -> ValueT | None:
        """Return the value for `key` if one is cached and still fresh."""
        entry = self._entries.get(key)

        if entry is None:
            self.stats.misses += 1
            return None

        if not entry.is_fresh(now=now):
            del self._entries[key]
            self.stats.expirations += 1
            self.stats.misses += 1
            return None

        self._entries.move_to_end(key)
        self.stats.hits += 1
        return entry.value

    def set_by_key(
        self,
        key: str,
        value: ValueT,
        *,
        ttl_seconds: int | None = None,
        now: datetime | None = None,
    ) -> None:
        """Store `value` under `key` for the configured lifetime."""
        moment = now or datetime.now(UTC)
        ttl = self.config.ttl_seconds if ttl_seconds is None else ttl_seconds

        self._entries[key] = CacheEntry(
            key=key,
            value=value,
            stored_at=moment,
            expires_at=moment + timedelta(seconds=ttl),
        )
        self._entries.move_to_end(key)
        self._evict_if_needed()

    # -- Fetch cache -------------------------------------------------------

    def get_url(
        self, url: str, *, method: str = "GET", now: datetime | None = None
    ) -> ValueT | None:
        """Return a cached response for `url`, if one is fresh."""
        return self.get_by_key(url_fingerprint(url, method=method), now=now)

    def set_url(
        self,
        url: str,
        value: ValueT,
        *,
        method: str = "GET",
        ttl_seconds: int | None = None,
        now: datetime | None = None,
    ) -> None:
        """Cache a response for `url`."""
        self.set_by_key(
            url_fingerprint(url, method=method),
            value,
            ttl_seconds=ttl_seconds,
            now=now,
        )

    # -- Search cache ------------------------------------------------------

    def get_search(
        self,
        query: str,
        *,
        provider: str = "",
        limit: int | None = None,
        now: datetime | None = None,
    ) -> ValueT | None:
        """Return cached results for a search, if fresh."""
        return self.get_by_key(
            search_fingerprint(query, provider=provider, limit=limit), now=now
        )

    def set_search(
        self,
        query: str,
        value: ValueT,
        *,
        provider: str = "",
        limit: int | None = None,
        ttl_seconds: int | None = None,
        now: datetime | None = None,
    ) -> None:
        """Cache the results of a search."""
        self.set_by_key(
            search_fingerprint(query, provider=provider, limit=limit),
            value,
            ttl_seconds=ttl_seconds,
            now=now,
        )

    # -- Maintenance -------------------------------------------------------

    def invalidate(self, key: str) -> bool:
        """Drop one entry. Returns whether anything was removed."""
        return self._entries.pop(key, None) is not None

    def clear(self) -> None:
        """Drop every entry.

        Also the privacy control: cached bodies hold target data, so deleting
        an investigation must be able to discard them.
        """
        self._entries.clear()

    def purge_expired(self, *, now: datetime | None = None) -> int:
        """Remove expired entries and return how many were dropped."""
        moment = now or datetime.now(UTC)
        stale = [key for key, entry in self._entries.items() if not entry.is_fresh(now=moment)]
        for key in stale:
            del self._entries[key]
        self.stats.expirations += len(stale)
        return len(stale)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        """Whether a fresh entry exists, without counting it as a lookup."""
        entry = self._entries.get(key)
        return entry is not None and entry.is_fresh()

    def _evict_if_needed(self) -> None:
        """Drop least-recently-used entries until within the size limit."""
        while len(self._entries) > self.config.max_entries:
            self._entries.popitem(last=False)
            self.stats.evictions += 1
