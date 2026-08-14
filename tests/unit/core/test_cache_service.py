"""Cache service tests — TTL, bounds, eviction and statistics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from osint_profiler.core.cache.service import CacheConfig, CacheService

T0 = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def cache() -> CacheService[str]:
    return CacheService()


class TestFetchCache:
    def test_stores_and_reuses_values(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(ttl_seconds=60))
        cache.set_url("https://example.com", "payload")

        assert cache.get_url("https://example.com") == "payload"

    def test_returns_none_for_missing_entry(self, cache: CacheService[str]) -> None:
        assert cache.get_url("https://missing.example") is None

    def test_equivalent_url_hits(self, cache: CacheService[str]) -> None:
        cache.set_url("https://example.com/about", "payload")

        assert cache.get_url("https://EXAMPLE.com/about/") == "payload"

    def test_distinct_url_misses(self, cache: CacheService[str]) -> None:
        cache.set_url("https://example.com/a", "A")

        assert cache.get_url("https://example.com/b") is None


class TestSearchCache:
    def test_stores_and_reuses_results(self, cache: CacheService[str]) -> None:
        cache.set_search("erkan sahin", "results", provider="brave")

        assert cache.get_search("Erkan Sahin", provider="brave") == "results"

    def test_provider_scoped(self, cache: CacheService[str]) -> None:
        cache.set_search("erkan", "brave results", provider="brave")

        assert cache.get_search("erkan", provider="google") is None

    def test_search_and_url_keys_do_not_collide(self, cache: CacheService[str]) -> None:
        cache.set_url("https://example.com", "fetched")
        cache.set_search("https://example.com", "searched")

        assert cache.get_url("https://example.com") == "fetched"


class TestTimeToLive:
    def test_entry_is_fresh_within_ttl(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(ttl_seconds=60))
        cache.set_url("https://example.com/x", "v", now=T0)

        assert cache.get_url("https://example.com/x", now=T0 + timedelta(seconds=30)) == "v"

    def test_entry_expires_after_ttl(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(ttl_seconds=60))
        cache.set_url("https://example.com/x", "v", now=T0)

        assert cache.get_url("https://example.com/x", now=T0 + timedelta(seconds=90)) is None

    def test_expired_entry_is_dropped(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(ttl_seconds=60))
        cache.set_url("https://example.com/x", "v", now=T0)
        cache.get_url("https://example.com/x", now=T0 + timedelta(seconds=90))

        assert len(cache) == 0

    def test_per_entry_ttl_overrides_the_default(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(ttl_seconds=60))
        cache.set_url("https://example.com/x", "v", ttl_seconds=3600, now=T0)

        assert cache.get_url("https://example.com/x", now=T0 + timedelta(seconds=600)) == "v"

    def test_purge_expired_removes_stale_entries(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(ttl_seconds=60))
        cache.set_url("https://example.com/old", "old", now=T0)
        cache.set_url("https://example.com/new", "new", now=T0 + timedelta(seconds=80))

        removed = cache.purge_expired(now=T0 + timedelta(seconds=100))

        assert removed == 1
        assert len(cache) == 1


class TestBoundedSize:
    """An unbounded cache of response bodies is a slow memory leak."""

    def test_size_stays_within_the_limit(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(max_entries=100))

        for index in range(1000):
            cache.set_url(f"https://example.com/{index}", f"v{index}")

        assert len(cache) == 100
        assert cache.stats.evictions == 900

    def test_least_recently_used_is_evicted_first(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(max_entries=2))
        cache.set_url("https://example.com/a", "A")
        cache.set_url("https://example.com/b", "B")

        # Touching A makes B the least recently used.
        cache.get_url("https://example.com/a")
        cache.set_url("https://example.com/c", "C")

        assert cache.get_url("https://example.com/a") == "A"
        assert cache.get_url("https://example.com/b") is None

    def test_rewriting_a_key_does_not_grow_the_cache(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(max_entries=10))

        for _ in range(50):
            cache.set_url("https://example.com/same", "v")

        assert len(cache) == 1


class TestStatistics:
    def test_hits_and_misses_are_counted(self, cache: CacheService[str]) -> None:
        cache.set_url("https://example.com/x", "v")
        cache.get_url("https://example.com/x")
        cache.get_url("https://example.com/absent")

        assert cache.stats.hits == 1
        assert cache.stats.misses == 1
        assert cache.stats.hit_rate == 0.5

    def test_hit_rate_is_zero_before_any_lookup(self, cache: CacheService[str]) -> None:
        assert cache.stats.hit_rate == 0.0

    def test_expiry_is_counted_as_a_miss(self) -> None:
        cache: CacheService[str] = CacheService(CacheConfig(ttl_seconds=60))
        cache.set_url("https://example.com/x", "v", now=T0)
        cache.get_url("https://example.com/x", now=T0 + timedelta(seconds=90))

        assert cache.stats.misses == 1
        assert cache.stats.expirations == 1


class TestMaintenance:
    def test_clear_drops_everything(self, cache: CacheService[str]) -> None:
        """Also the privacy control: cached bodies hold target data."""
        cache.set_url("https://example.com/a", "A")
        cache.set_url("https://example.com/b", "B")

        cache.clear()

        assert len(cache) == 0

    def test_invalidate_removes_one_entry(self, cache: CacheService[str]) -> None:
        from osint_profiler.core.cache.fingerprint import url_fingerprint

        cache.set_url("https://example.com/a", "A")
        key = url_fingerprint("https://example.com/a")

        assert cache.invalidate(key) is True
        assert cache.get_url("https://example.com/a") is None

    def test_invalidate_reports_false_when_absent(self, cache: CacheService[str]) -> None:
        assert cache.invalidate("nope") is False

    def test_contains_does_not_count_as_a_lookup(self, cache: CacheService[str]) -> None:
        from osint_profiler.core.cache.fingerprint import url_fingerprint

        cache.set_url("https://example.com/a", "A")

        assert url_fingerprint("https://example.com/a") in cache
        assert cache.stats.lookups == 0
