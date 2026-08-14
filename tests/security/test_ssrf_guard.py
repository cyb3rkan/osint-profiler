"""SSRF guard tests.

These are the tests that matter most in this file tree: a gap here means the
tool can be pointed at the operator's own infrastructure or at a cloud
metadata endpoint that hands out credentials.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.security.net_guard import (
    BlockedAddressError,
    NetworkPolicy,
    Resolver,
    check_url,
)


def resolver_for(*addresses: str) -> Resolver:
    """A stub resolver returning fixed addresses, so tests never touch DNS."""

    def _resolve(host: str, port: int) -> list[str]:
        return list(addresses)

    return _resolve


PUBLIC = resolver_for("93.184.216.34")


class TestHostnamesAreResolvedBeforeChecking:
    """A hostname is not an address until DNS has been consulted.

    Regression: an earlier guard inspected the hostname string only, so
    'localhost' and 'metadata.google.internal' passed as ordinary hosts.
    """

    @pytest.mark.parametrize(
        ("host", "resolves_to"),
        [
            ("localhost", "127.0.0.1"),
            ("localhost.localdomain", "127.0.0.1"),
            ("metadata.google.internal", "169.254.169.254"),
            ("internal.corp.example", "10.0.0.5"),
            ("rebind.example.com", "192.168.1.1"),
        ],
    )
    def test_names_resolving_to_blocked_addresses_are_refused(
        self, host: str, resolves_to: str
    ) -> None:
        with pytest.raises(BlockedAddressError, match="not a permitted target"):
            check_url(f"http://{host}/", resolver=resolver_for(resolves_to))

    def test_public_hostname_is_allowed(self) -> None:
        target = check_url("https://example.com/about", resolver=PUBLIC)
        assert target.ip == "93.184.216.34"

    def test_all_resolved_addresses_must_pass(self) -> None:
        """A host resolving to both public and private space is a rebind attempt."""
        with pytest.raises(BlockedAddressError):
            check_url(
                "http://dual.example.com/",
                resolver=resolver_for("93.184.216.34", "127.0.0.1"),
            )

    def test_the_checked_address_is_pinned_for_the_caller(self) -> None:
        """Returning the address lets the caller connect to what was validated."""
        target = check_url("https://example.com/", resolver=PUBLIC)
        assert target.ip == "93.184.216.34"
        assert target.host == "example.com"


class TestLegacyIpNotations:
    """127.0.0.1 has many spellings; all of them must be blocked."""

    @pytest.mark.parametrize(
        "host",
        [
            "127.0.0.1",
            "2130706433",       # integer
            "0x7f000001",       # hexadecimal
            "017700000001",     # octal
            "127.1",            # short form
            "[::1]",            # IPv6 loopback
            "[::ffff:127.0.0.1]",  # IPv4-mapped IPv6
        ],
    )
    def test_loopback_spellings_are_blocked(self, host: str) -> None:
        with pytest.raises(BlockedAddressError):
            check_url(f"http://{host}/", resolver=PUBLIC)


class TestCloudMetadataEndpoints:
    """The highest-value SSRF target: no credentials needed, credentials given."""

    @pytest.mark.parametrize(
        "host",
        [
            "169.254.169.254",     # AWS / GCP / Azure
            "[fd00:ec2::254]",     # AWS IPv6
            "100.100.100.200",     # Alibaba Cloud
        ],
    )
    def test_metadata_addresses_are_blocked(self, host: str) -> None:
        with pytest.raises(BlockedAddressError):
            check_url(f"http://{host}/latest/meta-data/", resolver=PUBLIC)

    def test_metadata_stays_blocked_even_for_internal_assessments(self) -> None:
        """Opting into private networks must not unlock credential theft."""
        policy = NetworkPolicy(allow_private_networks=True)
        with pytest.raises(BlockedAddressError):
            check_url("http://169.254.169.254/", policy=policy, resolver=PUBLIC)


class TestPrivateAndReservedRanges:
    @pytest.mark.parametrize(
        "host",
        [
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.1.1",       # link-local
            "0.0.0.0",  # noqa: S104 - an SSRF vector under test, not a bind address
            "255.255.255.255",   # broadcast
            "224.0.0.1",         # multicast
            "100.64.0.1",        # carrier-grade NAT
            "192.0.2.1",         # TEST-NET-1
            "[fc00::1]",         # IPv6 unique local
            "[fe80::1]",         # IPv6 link-local
        ],
    )
    def test_non_public_addresses_are_blocked(self, host: str) -> None:
        with pytest.raises(BlockedAddressError):
            check_url(f"http://{host}/", resolver=PUBLIC)

    def test_private_ranges_can_be_opted_into(self) -> None:
        """Authorized internal assessment is a separate, explicit decision."""
        policy = NetworkPolicy(allow_private_networks=True)
        target = check_url("http://10.0.0.1/", policy=policy, resolver=PUBLIC)
        assert target.ip == "10.0.0.1"

    def test_private_ranges_are_off_by_default(self) -> None:
        assert NetworkPolicy().allow_private_networks is False


class TestSchemes:
    @pytest.mark.parametrize(
        "url",
        [
            "file:///etc/passwd",
            "data:text/html,<script>alert(1)</script>",
            "javascript:alert(1)",
            "ftp://example.com/x",
            "gopher://example.com/",
            "ldap://example.com/",
        ],
    )
    def test_non_web_schemes_are_refused(self, url: str) -> None:
        with pytest.raises(BlockedAddressError, match="not fetchable"):
            check_url(url, resolver=PUBLIC)

    @pytest.mark.parametrize("scheme", ["http", "https", "HTTP", "HTTPS"])
    def test_web_schemes_are_accepted(self, scheme: str) -> None:
        assert check_url(f"{scheme}://example.com/", resolver=PUBLIC)


class TestPorts:
    @pytest.mark.parametrize("port", [22, 25, 3306, 5432, 6379, 11211, 27017])
    def test_non_web_ports_are_refused(self, port: int) -> None:
        with pytest.raises(BlockedAddressError, match="not permitted"):
            check_url(f"http://example.com:{port}/", resolver=PUBLIC)

    @pytest.mark.parametrize("port", [80, 443, 8080, 8443])
    def test_web_ports_are_accepted(self, port: int) -> None:
        assert check_url(f"http://example.com:{port}/", resolver=PUBLIC)

    def test_default_port_follows_the_scheme(self) -> None:
        assert check_url("https://example.com/", resolver=PUBLIC).port == 443
        assert check_url("http://example.com/", resolver=PUBLIC).port == 80

    def test_any_port_can_be_opted_into(self) -> None:
        policy = NetworkPolicy(allow_any_port=True)
        assert check_url("http://example.com:9999/", policy=policy, resolver=PUBLIC)


class TestMalformedUrls:
    @pytest.mark.parametrize(
        "url",
        ["http:///nohost", "https://", "not-a-url", ""],
    )
    def test_urls_without_a_host_are_refused(self, url: str) -> None:
        with pytest.raises(BlockedAddressError):
            check_url(url, resolver=PUBLIC)

    def test_unresolvable_host_is_refused(self) -> None:
        def failing_resolver(host: str, port: int) -> list[str]:
            return []

        with pytest.raises(BlockedAddressError, match="no addresses"):
            check_url("http://nowhere.example/", resolver=failing_resolver)

    def test_credentials_in_url_do_not_change_the_host(self) -> None:
        """user@host must be checked as host, not as the whole string."""
        with pytest.raises(BlockedAddressError):
            check_url(
                "http://example.com@127.0.0.1/", resolver=resolver_for("127.0.0.1")
            )
