"""Secure HTTP client tests.

All network traffic is mocked with respx; these tests cost nothing and never
touch the internet.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from osint_profiler.core.cache.service import CacheService
from osint_profiler.core.security.http_client import (
    FetchResult,
    HttpClientConfig,
    HttpClientError,
    ResponseTooLargeError,
    SecureHttpClient,
)
from osint_profiler.core.security.net_guard import (
    BlockedAddressError,
    NetworkPolicy,
    ResolvedTarget,
    check_url,
)

pytestmark = pytest.mark.asyncio


def public_resolver(host: str, port: int) -> list[str]:
    """Pretend every hostname resolves to one public address."""
    return ["93.184.216.34"]


@pytest.fixture
def policy() -> NetworkPolicy:
    return NetworkPolicy()


class _PatchedClient(SecureHttpClient):
    """Client whose guard uses a stub resolver instead of real DNS."""

    def _guard(self, url: str) -> ResolvedTarget:
        try:
            return check_url(url, policy=self.policy, resolver=public_resolver)
        except BlockedAddressError as exc:
            raise HttpClientError(f"Blocked: {exc}") from exc


class TestBasicFetch:
    @respx.mock
    async def test_returns_body_and_provenance(self) -> None:
        respx.get("https://example.com/about").mock(
            return_value=httpx.Response(200, text="Erkan Şahin")
        )

        async with _PatchedClient() as client:
            result = await client.get("https://example.com/about")

        assert result.status_code == 200
        assert result.text == "Erkan Şahin"
        assert result.final_url == "https://example.com/about"
        assert result.elapsed >= 0

    @respx.mock
    async def test_sends_an_honest_user_agent(self) -> None:
        """Collectors identify themselves; this is OSINT, not evasion."""
        route = respx.get("https://example.com/").mock(
            return_value=httpx.Response(200, text="ok")
        )

        async with _PatchedClient() as client:
            await client.get("https://example.com/")

        assert "osint-profiler" in route.calls[0].request.headers["user-agent"]

    async def test_using_the_client_unopened_is_an_error(self) -> None:
        client = _PatchedClient()
        with pytest.raises(HttpClientError, match="not open"):
            await client.get("https://example.com/")


class TestResponseSizeLimit:
    """The limit is enforced while streaming, not after the body is in memory."""

    @respx.mock
    async def test_oversized_body_is_refused(self) -> None:
        respx.get("https://example.com/big").mock(
            return_value=httpx.Response(200, content=b"x" * 5_000)
        )

        config = HttpClientConfig(max_response_bytes=1_000)
        async with _PatchedClient(config=config) as client:
            with pytest.raises(ResponseTooLargeError, match="limit"):
                await client.get("https://example.com/big")

    @respx.mock
    async def test_declared_oversize_is_refused_before_reading(self) -> None:
        respx.get("https://example.com/declared").mock(
            return_value=httpx.Response(
                200, content=b"x" * 100, headers={"content-length": "999999999"}
            )
        )

        config = HttpClientConfig(max_response_bytes=1_000)
        async with _PatchedClient(config=config) as client:
            with pytest.raises(ResponseTooLargeError, match="declares"):
                await client.get("https://example.com/declared")

    @respx.mock
    async def test_body_within_the_limit_is_returned(self) -> None:
        respx.get("https://example.com/ok").mock(
            return_value=httpx.Response(200, content=b"x" * 500)
        )

        config = HttpClientConfig(max_response_bytes=1_000)
        async with _PatchedClient(config=config) as client:
            result = await client.get("https://example.com/ok")

        assert len(result.content) == 500


class TestRedirects:
    @respx.mock
    async def test_safe_redirect_is_followed(self) -> None:
        respx.get("https://example.com/start").mock(
            return_value=httpx.Response(302, headers={"location": "/end"})
        )
        respx.get("https://example.com/end").mock(
            return_value=httpx.Response(200, text="arrived")
        )

        async with _PatchedClient() as client:
            result = await client.get("https://example.com/start")

        assert result.text == "arrived"
        assert result.redirects == 1
        assert result.final_url.endswith("/end")

    @respx.mock
    async def test_redirect_into_private_space_is_blocked(self) -> None:
        """A public URL is free to redirect somewhere it must not reach."""
        respx.get("https://example.com/evil").mock(
            return_value=httpx.Response(
                302, headers={"location": "http://169.254.169.254/latest/meta-data/"}
            )
        )

        async with _PatchedClient() as client:
            with pytest.raises(HttpClientError, match="Blocked"):
                await client.get("https://example.com/evil")

    @respx.mock
    async def test_redirect_chain_is_bounded(self) -> None:
        respx.get("https://example.com/loop").mock(
            return_value=httpx.Response(302, headers={"location": "/loop"})
        )

        config = HttpClientConfig(max_redirects=2)
        async with _PatchedClient(config=config) as client:
            with pytest.raises(HttpClientError, match="redirects"):
                await client.get("https://example.com/loop")

    @respx.mock
    async def test_redirect_without_location_is_an_error(self) -> None:
        respx.get("https://example.com/bad").mock(return_value=httpx.Response(302))

        async with _PatchedClient() as client:
            with pytest.raises(HttpClientError, match="Location"):
                await client.get("https://example.com/bad")


class TestRetries:
    @respx.mock
    async def test_transient_failure_is_retried(self) -> None:
        route = respx.get("https://example.com/flaky").mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(200, text="recovered"),
            ]
        )

        config = HttpClientConfig(max_retries=2, backoff_base=0.0, per_host_delay=0)
        async with _PatchedClient(config=config) as client:
            result = await client.get("https://example.com/flaky")

        assert result.text == "recovered"
        assert route.call_count == 2

    @respx.mock
    async def test_retries_are_bounded(self) -> None:
        route = respx.get("https://example.com/down").mock(
            return_value=httpx.Response(503)
        )

        config = HttpClientConfig(max_retries=2, backoff_base=0.0, per_host_delay=0)
        async with _PatchedClient(config=config) as client:
            with pytest.raises(HttpClientError):
                await client.get("https://example.com/down")

        assert route.call_count == 3  # initial attempt plus two retries

    @respx.mock
    async def test_client_errors_are_not_retried(self) -> None:
        """A 404 will not become a 200 by asking again."""
        route = respx.get("https://example.com/missing").mock(
            return_value=httpx.Response(404)
        )

        config = HttpClientConfig(max_retries=3, backoff_base=0.0, per_host_delay=0)
        async with _PatchedClient(config=config) as client:
            result = await client.get("https://example.com/missing")

        assert result.status_code == 404
        assert route.call_count == 1

    @respx.mock
    async def test_rate_limit_is_retried(self) -> None:
        route = respx.get("https://example.com/limited").mock(
            side_effect=[
                httpx.Response(429, headers={"retry-after": "0"}),
                httpx.Response(200, text="ok"),
            ]
        )

        config = HttpClientConfig(max_retries=2, backoff_base=0.0, per_host_delay=0)
        async with _PatchedClient(config=config) as client:
            result = await client.get("https://example.com/limited")

        assert result.text == "ok"
        assert route.call_count == 2

    async def test_retry_after_is_capped(self) -> None:
        """A hostile server must not be able to stall the investigation."""
        config = HttpClientConfig(max_retry_after=5.0)
        client = _PatchedClient(config=config)
        response = httpx.Response(429, headers={"retry-after": "86400"})

        assert client._retry_after(response) == 5.0

    async def test_backoff_grows_and_stays_bounded(self) -> None:
        config = HttpClientConfig(backoff_base=1.0, backoff_max=8.0)
        client = _PatchedClient(config=config)

        assert all(0 < client._backoff(attempt) <= 8.0 for attempt in range(10))


class TestNetworkPolicyIntegration:
    @respx.mock
    async def test_blocked_scheme_never_reaches_the_network(self) -> None:
        async with _PatchedClient() as client:
            with pytest.raises(HttpClientError, match="Blocked"):
                await client.get("file:///etc/passwd")

    @respx.mock
    async def test_blocked_port_never_reaches_the_network(self) -> None:
        async with _PatchedClient() as client:
            with pytest.raises(HttpClientError, match="Blocked"):
                await client.get("http://example.com:22/")


class TestFetchCaching:
    """The same page reached twice must only be fetched once."""

    @respx.mock
    async def test_second_fetch_is_served_from_cache(self) -> None:
        route = respx.get("https://example.com/about").mock(
            return_value=httpx.Response(200, text="body")
        )

        cache: CacheService[FetchResult] = CacheService()
        async with _PatchedClient(cache=cache) as client:
            first = await client.get("https://example.com/about")
            second = await client.get("https://example.com/about")

        assert route.call_count == 1
        assert second.text == first.text
        assert cache.stats.hits == 1

    @respx.mock
    async def test_equivalent_url_hits_the_cache(self) -> None:
        route = respx.get("https://example.com/about").mock(
            return_value=httpx.Response(200, text="body")
        )

        cache: CacheService[FetchResult] = CacheService()
        async with _PatchedClient(cache=cache) as client:
            await client.get("https://example.com/about")
            await client.get("https://example.com/about?utm_source=twitter")

        assert route.call_count == 1

    @respx.mock
    async def test_cache_can_be_bypassed(self) -> None:
        route = respx.get("https://example.com/x").mock(
            return_value=httpx.Response(200, text="body")
        )

        cache: CacheService[FetchResult] = CacheService()
        async with _PatchedClient(cache=cache) as client:
            await client.get("https://example.com/x")
            await client.get("https://example.com/x", use_cache=False)

        assert route.call_count == 2

    @respx.mock
    async def test_error_responses_are_not_cached(self) -> None:
        """Caching a 404 would freeze a transient failure in place."""
        route = respx.get("https://example.com/missing").mock(
            return_value=httpx.Response(404)
        )

        cache: CacheService[FetchResult] = CacheService()
        async with _PatchedClient(cache=cache) as client:
            await client.get("https://example.com/missing")
            await client.get("https://example.com/missing")

        assert route.call_count == 2

    @respx.mock
    async def test_blocked_url_is_not_served_from_cache(self) -> None:
        """The guard runs before the cache, so a block cannot be bypassed."""
        cache: CacheService[FetchResult] = CacheService()
        async with _PatchedClient(cache=cache) as client:
            with pytest.raises(HttpClientError, match="Blocked"):
                await client.get("http://example.com:22/")

    @respx.mock
    async def test_client_works_without_a_cache(self) -> None:
        respx.get("https://example.com/x").mock(
            return_value=httpx.Response(200, text="body")
        )

        async with _PatchedClient() as client:
            result = await client.get("https://example.com/x")

        assert result.text == "body"


class TestConfigurationDefaults:
    async def test_limits_are_set_by_default(self) -> None:
        config = HttpClientConfig()

        assert config.timeout > 0
        assert config.max_response_bytes > 0
        assert config.max_redirects > 0
        assert config.max_concurrency > 0
        assert config.per_host_delay > 0

    async def test_private_networks_are_off_by_default(self) -> None:
        assert SecureHttpClient().policy.allow_private_networks is False
