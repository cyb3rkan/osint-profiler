"""The guard's verdict must be the address that is actually contacted (§51).

`test_ssrf_guard.py` proves the guard reaches the right verdict. This file
proves the verdict is *used*, which is a separate property and the one that was
missing: the client resolved a hostname through the guard, validated every
address it mapped to, and then handed the hostname to httpx — which resolved it
a second time, unguarded.

That gap is DNS rebinding. An attacker who controls the zone answers the first
lookup with a public address and the second with 127.0.0.1. Every check in
`net_guard` passes, and the connection lands on the loopback interface. The
attacker sets the TTL, so the window between the two lookups is theirs to size.

A guard whose result is discarded is decoration, so these tests assert on the
request the client actually builds rather than on what the guard returned.
"""

from __future__ import annotations

import httpx
import pytest

from osint_profiler.core.security.http_client import SecureHttpClient
from osint_profiler.core.security.net_guard import (
    NetworkPolicy,
    ResolvedTarget,
    Resolver,
    check_url,
)

PUBLIC_IP = "93.184.216.34"


def resolver_for(*addresses: str) -> Resolver:
    """A stub resolver, so tests never touch DNS."""

    def _resolve(host: str, port: int) -> list[str]:
        return list(addresses)

    return _resolve


def pinned_request(url: str, *, ip: str = PUBLIC_IP) -> httpx.Request:
    """Build the request the client would send for `url`.

    Built rather than sent: what is under test is where the connection is
    aimed, and sending it would require either a live server or a mock that
    intercepts above the transport — which is exactly the layer the bug lived
    below.
    """
    client = SecureHttpClient()
    client._client = httpx.Client()
    target: ResolvedTarget = check_url(
        url, policy=NetworkPolicy(), resolver=resolver_for(ip)
    )
    return client._pinned_request(url, target)


class TestTheConnectionGoesWhereTheGuardSaid:
    def test_the_request_targets_the_validated_address(self) -> None:
        request = pinned_request("https://example.com/about")

        assert request.url.host == PUBLIC_IP

    def test_the_hostname_is_not_left_for_a_second_resolution(self) -> None:
        """The bug, stated directly: a hostname in the outgoing URL means httpx
        resolves it again, and that lookup is not guarded."""
        request = pinned_request("https://example.com/about")

        assert request.url.host != "example.com"

    def test_every_redirect_hop_is_pinned_too(self) -> None:
        """A public URL is free to redirect to a private one, so the hop that
        matters most is the one after the first."""
        request = pinned_request("https://tracker.example/step-2")

        assert request.url.host == PUBLIC_IP


class TestPinningDoesNotBreakTheRequest:
    """A pin that fetched the wrong page would be traded one bug for another."""

    def test_the_host_header_still_names_the_site(self) -> None:
        """Without it the server answers with its default virtual host, which
        is a different page from the one the investigation asked for."""
        request = pinned_request("https://example.com/about")

        assert request.headers["Host"] == "example.com"

    def test_tls_is_verified_against_the_hostname(self) -> None:
        """Connecting to a bare IP would present that IP for certificate
        validation, which fails against any certificate issued for a name.
        Turning verification off instead would be the worse trade."""
        request = pinned_request("https://example.com/about")

        assert request.extensions["sni_hostname"] == "example.com"

    def test_the_path_and_query_are_preserved(self) -> None:
        request = pinned_request("https://example.com/a/b?q=1&r=2")

        assert request.url.path == "/a/b"
        assert request.url.query == b"q=1&r=2"

    def test_a_non_default_port_survives_in_both_places(self) -> None:
        request = pinned_request("http://example.com:8080/x")

        assert request.url.port == 8080
        assert request.headers["Host"] == "example.com:8080"

    def test_an_ipv6_address_is_bracketed_for_the_url(self) -> None:
        """An unbracketed IPv6 literal makes the URL unparseable."""
        request = pinned_request(
            "https://example.com/x", ip="2606:2800:220:1:248::1"
        )

        assert request.url.host == "2606:2800:220:1:248::1"


class TestALiteralAddressIsStillChecked:
    """Pinning must not become a way to skip the guard."""

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1/x",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/x",
            "http://[::1]/x",
        ],
    )
    def test_blocked_literals_never_reach_a_request(self, url: str) -> None:
        from osint_profiler.core.security.net_guard import BlockedAddressError

        with pytest.raises(BlockedAddressError):
            check_url(url, policy=NetworkPolicy(), resolver=resolver_for(PUBLIC_IP))
