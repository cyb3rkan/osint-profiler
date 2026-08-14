"""Decides whether an address may be fetched at all.

This is the SSRF boundary. The threat is that a URL reaching this system —
from a seed, a page link, a redirect, or a search result — points back at
infrastructure the operator did not intend to touch: the loopback interface,
the private network the tool is running on, or a cloud metadata endpoint that
hands out credentials.

Two rules make the difference between a real guard and a decorative one:

* **Resolve first.** A hostname is not an address. ``localhost``,
  ``metadata.google.internal`` and any attacker-controlled name that resolves
  to 127.0.0.1 look like ordinary public hostnames until DNS is consulted, so
  every resolved address is checked and the connection is then pinned to one
  that passed.
* **Deny by default.** Only addresses that are globally routable public
  unicast are allowed. Enumerating what is *forbidden* invites the next
  encoding trick; enumerating what is *permitted* does not.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

#: Resolves a hostname and port to the addresses it maps to. Injectable so
#: tests never touch DNS.
Resolver = Callable[[str, int], list[str]]

#: Ranges that are routable in principle but must never be fetched.
#: `is_global` alone does not exclude these.
_EXTRA_DENIED_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    # Cloud instance metadata. The single most damaging SSRF target: reachable
    # without credentials and willing to hand out short-lived ones.
    ipaddress.ip_network("169.254.169.254/32"),
    ipaddress.ip_network("fd00:ec2::254/128"),
    # Alibaba Cloud metadata, which sits inside otherwise-public space.
    ipaddress.ip_network("100.100.100.200/32"),
    # Carrier-grade NAT: another host on the provider's internal network.
    ipaddress.ip_network("100.64.0.0/10"),
)

#: Schemes a collector may fetch. `file:`, `data:` and `javascript:` are not
#: network resources and never belong here.
ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Ports a public web server plausibly listens on. Restricting this stops a
#: fetch being aimed at, say, a database or an SSH daemon.
DEFAULT_ALLOWED_PORTS = frozenset({80, 443, 8000, 8008, 8080, 8443})


class BlockedAddressError(ValueError):
    """Raised when a URL may not be fetched for network-safety reasons."""


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    """A URL that passed the guard, together with the address to connect to.

    `ip` is pinned by the caller so the connection cannot be re-resolved to a
    different address after the check — the DNS-rebinding hole that makes many
    SSRF guards ineffective.
    """

    url: str
    host: str
    ip: str
    port: int
    scheme: str


@dataclass(slots=True)
class NetworkPolicy:
    """What this deployment is permitted to reach.

    Private ranges are opt-in, and deliberately awkward to enable: reaching
    internal infrastructure is a different authorization question from public
    OSINT, and should be a conscious decision.
    """

    allow_private_networks: bool = False
    allowed_ports: frozenset[int] = field(default_factory=lambda: DEFAULT_ALLOWED_PORTS)
    allow_any_port: bool = False

    def is_address_allowed(self, ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
        """Return whether traffic to `ip` is permitted."""
        if any(ip in network for network in _EXTRA_DENIED_NETWORKS):
            return False

        if self.allow_private_networks:
            return True

        # Allow-list rather than deny-list: only globally routable unicast.
        # This covers loopback, link-local, private, multicast, reserved and
        # unspecified addresses in one rule, including forms not yet invented.
        if not ip.is_global:
            return False

        return not (ip.is_multicast or ip.is_reserved or ip.is_unspecified)

    def is_port_allowed(self, port: int) -> bool:
        """Return whether `port` may be contacted."""
        return self.allow_any_port or port in self.allowed_ports


def _default_resolver(host: str, port: int) -> list[str]:
    """Resolve `host` to every address it maps to."""
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise BlockedAddressError(f"Cannot resolve host {host!r}: {exc}") from exc
    return [str(info[4][0]) for info in infos]


def check_url(
    url: str,
    *,
    policy: NetworkPolicy | None = None,
    resolver: Resolver | None = None,
) -> ResolvedTarget:
    """Validate `url` and return the address it may be fetched from.

    Raises BlockedAddressError if the scheme, port, hostname or any address it
    resolves to is disallowed.
    """
    active_policy = policy or NetworkPolicy()
    resolve = resolver or _default_resolver

    parts = urlsplit(url)
    scheme = parts.scheme.lower()

    if scheme not in ALLOWED_SCHEMES:
        raise BlockedAddressError(
            f"Scheme {scheme or '(none)'!r} is not fetchable; use http or https"
        )

    host = parts.hostname
    if not host:
        raise BlockedAddressError(f"URL {url!r} has no host")

    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise BlockedAddressError(f"URL {url!r} has an invalid port") from exc

    if not active_policy.is_port_allowed(port):
        raise BlockedAddressError(f"Port {port} is not permitted")

    # A literal address needs no DNS, but still needs checking.
    literal = _as_ip_literal(host)
    if literal is not None:
        if not active_policy.is_address_allowed(literal):
            raise BlockedAddressError(f"Address {literal} is not a permitted target")
        return ResolvedTarget(url=url, host=host, ip=str(literal), port=port, scheme=scheme)

    addresses = resolve(host, port)
    if not addresses:
        raise BlockedAddressError(f"Host {host!r} resolved to no addresses")

    # Every address must pass. A host resolving to both a public and a private
    # address is a rebinding attempt, not a fetchable target.
    parsed: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for address in addresses:
        try:
            candidate = ipaddress.ip_address(address)
        except ValueError as exc:
            raise BlockedAddressError(
                f"Host {host!r} resolved to an unparseable address {address!r}"
            ) from exc

        if not active_policy.is_address_allowed(candidate):
            raise BlockedAddressError(
                f"Host {host!r} resolves to {candidate}, which is not a permitted target"
            )
        parsed.append(candidate)

    return ResolvedTarget(
        url=url, host=host, ip=str(parsed[0]), port=port, scheme=scheme
    )


def _as_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Return `host` as an IP address if it is one in any notation.

    Covers the integer, hexadecimal, octal and short forms that ``inet_aton``
    accepts — ``2130706433``, ``0x7f000001``, ``017700000001`` and ``127.1``
    all reach 127.0.0.1 but none of them parse as an IPv4Address.
    """
    candidate = host.strip().strip("[]")

    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        pass

    # inet_aton accepts the legacy notations; anything it parses is an address.
    try:
        packed = socket.inet_aton(candidate)
    except OSError:
        return None
    return ipaddress.ip_address(packed)
