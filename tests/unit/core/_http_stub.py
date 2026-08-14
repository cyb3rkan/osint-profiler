"""A `SecureHttpClient` that can be driven by respx.

Two things stand between the real client and a mocked test, and both are
deliberate parts of the security design:

**The guard resolves DNS.** Real resolution in a unit test is slow, flaky, and
in this project potentially aimed at a real person's infrastructure. The
resolver is stubbed to one public address.

**The client pins the connection to the validated IP.** That is §51's DNS-
rebinding defence — the guard's verdict has to be the address actually
contacted, or it is decoration. It also means the outgoing request carries an
IP where respx expects a hostname, so every mock in the suite would need to
match on `93.184.216.34` and the tests would stop describing what they check.

So pinning is neutralised *here only*, in one place, where it is visible. The
behaviour it disables is tested directly in `tests/security/test_address_pinning.py`
against the real method, so nothing about it goes unexercised.
"""

from __future__ import annotations

import httpx

from osint_profiler.core.security.http_client import HttpClientError, SecureHttpClient
from osint_profiler.core.security.net_guard import (
    BlockedAddressError,
    ResolvedTarget,
    check_url,
)

#: The one address every stubbed hostname resolves to.
PUBLIC_IP = "93.184.216.34"


def public_resolver(host: str, port: int) -> list[str]:
    """Pretend every hostname resolves to one public address."""
    return [PUBLIC_IP]


class PatchedClient(SecureHttpClient):
    """Client whose guard uses a stub resolver and whose pin is lifted."""

    def _guard(self, url: str) -> ResolvedTarget:
        try:
            return check_url(url, policy=self.policy, resolver=public_resolver)
        except BlockedAddressError as exc:
            raise HttpClientError(f"Blocked: {exc}") from exc

    def _pinned_request(self, url: str, target: ResolvedTarget) -> httpx.Request:
        """Send to the hostname so respx can match the URL under test."""
        assert self._client is not None
        return self._client.build_request("GET", url)
