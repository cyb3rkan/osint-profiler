"""Bounded, guarded HTTP access to the public web.

Every network request the platform makes goes through here, so this is where
the limits live: how long a request may take, how large a response may be, how
many run at once, how often a host is contacted, and — via the network guard —
whether the address may be contacted at all.

The size limit is enforced while streaming rather than after the fact. Reading
a response into memory and *then* checking its length is not a limit; a
decompression bomb or an endless stream has already done its damage by then.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from types import TracebackType

import httpx

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import Resource
from osint_profiler.core.cache.service import CacheService
from osint_profiler.core.security.net_guard import (
    BlockedAddressError,
    NetworkPolicy,
    ResolvedTarget,
    check_url,
)

#: Identifies the tool honestly. Collectors are not disguised as browsers:
#: this is passive OSINT, not evasion, and an operator should be identifiable
#: to the sites they query.
DEFAULT_USER_AGENT = "osint-profiler/0.1 (+https://github.com/osint-profiler)"

#: Status codes worth trying again — transient server-side or rate-limit
#: conditions. A 4xx other than 429 means the request itself was wrong.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class HttpClientError(RuntimeError):
    """Raised when a request is blocked, fails, or exceeds a limit."""


class ResponseTooLargeError(HttpClientError):
    """Raised when a response exceeds the configured size limit."""


class BudgetExhaustedError(HttpClientError):
    """Raised when a fetch is refused because the run is out of budget.

    A subclass of HttpClientError so existing callers keep degrading
    gracefully, but distinguishable — a caller that reports exhaustion as a
    network failure turns a truncated investigation into one that looks like
    it searched and found nothing.
    """


@dataclass(slots=True)
class HttpClientConfig:
    """Limits applied to every request."""

    timeout: float = 10.0
    connect_timeout: float = 5.0
    max_redirects: int = 3
    max_response_bytes: int = 2_000_000
    max_retries: int = 2
    backoff_base: float = 0.5
    backoff_max: float = 8.0
    max_concurrency: int = 5
    #: Minimum seconds between requests to the same host. Politeness toward
    #: the sites being queried, and it keeps the tool below the thresholds
    #: that would get it blocked.
    per_host_delay: float = 1.0
    user_agent: str = DEFAULT_USER_AGENT
    #: Cap on Retry-After. A hostile or misconfigured server must not be able
    #: to stall an investigation for hours.
    max_retry_after: float = 30.0


@dataclass(slots=True)
class FetchResult:
    """A completed fetch, with the provenance the evidence layer needs."""

    url: str
    final_url: str
    status_code: int
    content: bytes
    headers: dict[str, str]
    elapsed: float
    redirects: int = 0

    @property
    def text(self) -> str:
        """Decode the body, replacing anything undecodable."""
        return self.content.decode("utf-8", errors="replace")


class _HostRateLimiter:
    """Spaces out requests to each host."""

    def __init__(self, delay: float) -> None:
        self._delay = delay
        self._next_allowed: dict[str, float] = defaultdict(float)
        self._locks: dict[str, asyncio.Lock] = {}

    async def acquire(self, host: str) -> None:
        """Wait until this host may be contacted again."""
        if self._delay <= 0:
            return

        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            wait = self._next_allowed[host] - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._next_allowed[host] = time.monotonic() + self._delay


@dataclass(slots=True)
class SecureHttpClient:
    """Async HTTP client with SSRF, size, rate and retry limits.

    Use as an async context manager so the underlying connection pool is
    closed:

        async with SecureHttpClient() as client:
            result = await client.get("https://example.com")
    """

    config: HttpClientConfig = field(default_factory=HttpClientConfig)
    policy: NetworkPolicy = field(default_factory=NetworkPolicy)
    #: Shared fetch cache. Several collectors routinely reach the same page;
    #: without this each of them pays for it separately.
    cache: CacheService[FetchResult] | None = None
    #: The run's ceilings. Attached here because every outward request passes
    #: through this one method — a fetch limit a caller could forget to
    #: consult would not be a limit.
    budget: BudgetEngine | None = None
    _client: httpx.AsyncClient | None = field(default=None, repr=False)
    _semaphore: asyncio.Semaphore | None = field(default=None, repr=False)
    _limiter: _HostRateLimiter | None = field(default=None, repr=False)

    async def __aenter__(self) -> SecureHttpClient:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                self.config.timeout, connect=self.config.connect_timeout
            ),
            follow_redirects=False,
            headers={
                "User-Agent": self.config.user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
        )
        self._semaphore = asyncio.Semaphore(self.config.max_concurrency)
        self._limiter = _HostRateLimiter(self.config.per_host_delay)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def get(self, url: str, *, use_cache: bool = True) -> FetchResult:
        """Fetch `url`, following safe redirects within the configured limits.

        Every hop is re-validated against the network guard, because a public
        URL is free to redirect to a private one.

        A cached copy is returned when one is fresh. The guard still runs
        first: a URL that must not be fetched must not be served from cache
        either, or the block could be bypassed by warming the cache earlier
        under a different policy.
        """
        if self._client is None:
            raise HttpClientError(
                "Client is not open; use 'async with SecureHttpClient() as client'"
            )

        # Cache is consulted before the budget: a cached page cost nothing to
        # serve, so charging for it would spend a ceiling on a request that
        # never left the process.
        if use_cache and self.cache is not None:
            self._guard(url)
            cached = self.cache.get_url(url)
            if cached is not None:
                return cached

        if self.budget is not None:
            decision = self.budget.can_afford(Resource.FETCH)
            if not decision.allowed:
                self.budget.refuse()
                raise BudgetExhaustedError(f"Not fetched: {decision.reason}")

        started = time.monotonic()
        current = url
        redirects = 0

        while True:
            target = self._guard(current)
            response = await self._request_with_retries(current, target)

            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location:
                    raise HttpClientError(
                        f"Redirect from {current} carried no Location header"
                    )
                if redirects >= self.config.max_redirects:
                    raise HttpClientError(
                        f"Exceeded {self.config.max_redirects} redirects starting at {url}"
                    )
                redirects += 1
                current = str(httpx.URL(current).join(location))
                continue

            # Counted once the request actually completed, and once per call
            # rather than once per redirect hop: a caller asked for one page,
            # and charging them for the site's redirect chain would make the
            # ceiling depend on someone else's URL structure.
            if self.budget is not None:
                self.budget.record(Resource.FETCH)

            content = await self._read_bounded(response, current)
            result = FetchResult(
                url=url,
                final_url=current,
                status_code=response.status_code,
                content=content,
                headers=dict(response.headers),
                elapsed=time.monotonic() - started,
                redirects=redirects,
            )

            # Only successful responses are cached. Caching a 404 or a 500
            # would freeze a transient failure in place for the rest of the
            # investigation.
            if use_cache and self.cache is not None and 200 <= result.status_code < 300:
                self.cache.set_url(url, result)

            return result

    def _guard(self, url: str) -> ResolvedTarget:
        """Validate a URL, translating guard errors into client errors."""
        try:
            return check_url(url, policy=self.policy)
        except BlockedAddressError as exc:
            raise HttpClientError(f"Blocked: {exc}") from exc

    async def _request_with_retries(
        self, url: str, target: ResolvedTarget
    ) -> httpx.Response:
        """Issue one request, retrying transient failures with backoff."""
        assert self._client is not None
        assert self._semaphore is not None
        assert self._limiter is not None

        last_error: Exception | None = None

        for attempt in range(self.config.max_retries + 1):
            async with self._semaphore:
                await self._limiter.acquire(target.host)
                try:
                    request = self._pinned_request(url, target)
                    response = await self._client.send(request, stream=True)
                except httpx.HTTPError as exc:
                    last_error = exc
                else:
                    if response.status_code not in RETRYABLE_STATUS:
                        return response

                    retry_after = self._retry_after(response)
                    await response.aclose()
                    last_error = HttpClientError(
                        f"{url} returned {response.status_code}"
                    )
                    if attempt < self.config.max_retries:
                        await asyncio.sleep(retry_after or self._backoff(attempt))
                    continue

            if attempt < self.config.max_retries:
                await asyncio.sleep(self._backoff(attempt))

        raise HttpClientError(f"Request to {url} failed: {last_error}")

    def _pinned_request(self, url: str, target: ResolvedTarget) -> httpx.Request:
        """Build a request aimed at the address the guard actually approved.

        This is what makes the guard a guard rather than an advisory. Checking
        a hostname and then handing the *hostname* to the client leaves two
        separate DNS lookups: the one the guard validated, and the one the
        connection uses. An attacker who controls the zone answers the first
        with a public address and the second with 127.0.0.1, and every check
        above passes while the connection lands inside the perimeter. The
        window is small and entirely under the attacker's control, since they
        choose the TTL.

        So the connection is aimed at the validated IP and the original host is
        restored in the `Host` header — the server still routes by name, and
        name resolution happens exactly once, on the address that was checked.

        TLS is the reason `sni_hostname` is set alongside. Connecting to an IP
        would otherwise present that IP for certificate validation, which fails
        against any certificate issued for a name. Verification stays on, and
        stays against the hostname the operator asked for.
        """
        assert self._client is not None

        parsed = httpx.URL(url)
        connect_host = f"[{target.ip}]" if ":" in target.ip else target.ip

        request = self._client.build_request(
            "GET",
            parsed.copy_with(host=connect_host, port=target.port),
            # Without this the server sees the bare IP and serves whatever its
            # default virtual host is, which is a different page from the one
            # the investigation asked for.
            headers={"Host": parsed.netloc.decode("ascii")},
        )
        request.extensions = {**request.extensions, "sni_hostname": target.host}
        return request

    def _backoff(self, attempt: int) -> float:
        """Exponential backoff with jitter.

        The jitter matters when several collectors back off together: without
        it they retry in lockstep and hit the server as one burst.
        """
        delay: float = min(
            self.config.backoff_base * (2**attempt), self.config.backoff_max
        )
        jitter: float = 0.5 + random.random() / 2  # noqa: S311 - not cryptographic
        return delay * jitter

    def _retry_after(self, response: httpx.Response) -> float | None:
        """Honour Retry-After, but never beyond the configured cap."""
        raw = response.headers.get("retry-after")
        if not raw:
            return None
        try:
            seconds = float(raw)
        except ValueError:
            return None
        return max(0.0, min(seconds, self.config.max_retry_after))

    async def _read_bounded(self, response: httpx.Response, url: str) -> bytes:
        """Read the body, aborting as soon as the size limit is passed.

        Checked while streaming: a declared Content-Length can lie, and a
        compressed body can expand far beyond it.
        """
        limit = self.config.max_response_bytes
        declared = response.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            await response.aclose()
            raise ResponseTooLargeError(
                f"{url} declares {declared} bytes, over the {limit} byte limit"
            )

        chunks: list[bytes] = []
        total = 0
        try:
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > limit:
                    raise ResponseTooLargeError(
                        f"{url} exceeded the {limit} byte limit while streaming"
                    )
                chunks.append(chunk)
        finally:
            await response.aclose()

        return b"".join(chunks)
