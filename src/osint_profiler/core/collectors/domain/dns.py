"""Reading a domain's public DNS records over HTTPS.

DNS-over-HTTPS is used rather than a DNS library, and the reason is not
convenience. Every other network request this platform makes goes through one
guarded client: SSRF checks, response size limits, per-host rate limiting,
caching, retry policy. A DNS library would open a second network path where
none of that applies and all of it would have to be rebuilt. Speaking DoH
keeps one security boundary instead of two.

The cost is real and worth stating plainly: queries go to whichever resolver is
configured, so that resolver learns which domains are being investigated. The
resolver is therefore configurable, and an operator running in strict-local
mode should point it at their own.

Record types are chosen for what they reveal about a person's infrastructure:

* **A/AAAA** — where the site is hosted.
* **MX** — who handles mail, which often names an employer or a provider.
* **NS** — who runs the DNS, which frequently identifies the registrar or host.
* **TXT** — verification records that name the SaaS products in use, and SPF
  records that name mail providers.
* **CNAME** — what a subdomain actually points at.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.collectors.web.parser import clean_text

#: Cloudflare's resolver, used as the default because it publishes a
#: no-logging commitment. Configurable: any RFC 8484 JSON endpoint works, and
#: an operator who does not want a third party seeing these lookups should
#: point this at their own resolver.
DEFAULT_DOH_ENDPOINT = "https://cloudflare-dns.com/dns-query"

#: Ceilings per lookup.
MAX_ANSWERS = 50
MAX_VALUE_LENGTH = 500
MAX_RESPONSE_BYTES = 200_000

#: DNS response codes worth naming. 3 (NXDOMAIN) is an answer; the rest are
#: failures that must not be read as absence.
_RCODE_NOERROR = 0
_RCODE_NXDOMAIN = 3


class RecordType(StrEnum):
    """The record types this collector asks for."""

    A = "A"
    AAAA = "AAAA"
    MX = "MX"
    NS = "NS"
    TXT = "TXT"
    CNAME = "CNAME"


#: What each depth level is willing to spend on lookups. Each type is one
#: request, so this is directly a request count per domain.
TYPES_BY_DEPTH: dict[str, tuple[RecordType, ...]] = {
    "quick": (RecordType.A,),
    "standard": (RecordType.A, RecordType.MX, RecordType.NS),
    "deep": (
        RecordType.A,
        RecordType.AAAA,
        RecordType.MX,
        RecordType.NS,
        RecordType.TXT,
        RecordType.CNAME,
    ),
}


class DnsError(RuntimeError):
    """Raised when a lookup could not be completed."""


@dataclass(frozen=True, slots=True)
class DnsAnswer:
    """One record returned for a query."""

    record_type: RecordType
    value: str
    ttl: int = 0


@dataclass(slots=True)
class DnsLookup:
    """The outcome of asking for one record type.

    `exists` distinguishes the three outcomes that must never be collapsed:
    the name exists and has records, the name does not exist, and the lookup
    did not complete. Only the second is absence.
    """

    domain: str
    record_type: RecordType
    answers: list[DnsAnswer] = field(default_factory=list)
    #: None when the lookup failed, so nothing is known either way.
    exists: bool | None = None
    error: str = ""

    @property
    def succeeded(self) -> bool:
        return self.exists is not None

    @property
    def values(self) -> list[str]:
        return [answer.value for answer in self.answers]


def doh_endpoint(
    domain: str, record_type: RecordType, *, endpoint: str = DEFAULT_DOH_ENDPOINT
) -> str:
    """Return the DoH URL for one query."""
    return f"{endpoint}?name={domain.strip().lower()}&type={record_type.value}"


def decode_doh(content: bytes | str) -> object:
    """Decode a DoH JSON response, refusing anything oversized or malformed."""
    raw = content if isinstance(content, bytes) else content.encode("utf-8")
    if len(raw) > MAX_RESPONSE_BYTES:
        raise DnsError("DNS response exceeded the size limit")

    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError) as exc:
        raise DnsError("DNS resolver returned a malformed JSON body") from exc


def parse_doh(
    payload: object, *, domain: str, record_type: RecordType
) -> DnsLookup:
    """Build a lookup result from a DoH JSON response."""
    lookup = DnsLookup(domain=domain, record_type=record_type)

    if not isinstance(payload, dict):
        lookup.error = "resolver returned an unrecognized response shape"
        return lookup

    status = payload.get("Status")
    if not isinstance(status, int):
        lookup.error = "resolver returned no usable status"
        return lookup

    if status == _RCODE_NXDOMAIN:
        # The name genuinely does not exist. This is an answer.
        lookup.exists = False
        return lookup

    if status != _RCODE_NOERROR:
        # SERVFAIL, REFUSED and friends. Not absence — the question was never
        # answered, and recording it as absence would invent a finding.
        lookup.error = f"resolver returned status {status}"
        return lookup

    lookup.exists = True
    answers = payload.get("Answer")
    if not isinstance(answers, list):
        # NOERROR with no answer section means the name exists but has no
        # record of this type. Still an answer, just an empty one.
        return lookup

    for entry in answers[:MAX_ANSWERS]:
        if not isinstance(entry, dict):
            continue
        data = entry.get("data")
        if not isinstance(data, str) or not data.strip():
            continue

        ttl = entry.get("TTL")
        lookup.answers.append(
            DnsAnswer(
                record_type=record_type,
                value=_normalize_value(record_type, data),
                ttl=ttl if isinstance(ttl, int) and ttl >= 0 else 0,
            )
        )

    return lookup


def _normalize_value(record_type: RecordType, data: str) -> str:
    """Return a record's value in a comparable form.

    TXT records arrive quoted and may be split into several chunks; MX and NS
    values carry a trailing dot. Normalizing here means the same record from
    two resolvers deduplicates as one observation.
    """
    value = clean_text(data, limit=MAX_VALUE_LENGTH)

    if record_type is RecordType.TXT:
        # Resolvers return TXT strings quoted, sometimes concatenated.
        return value.replace('" "', "").strip('"')

    if record_type in (RecordType.MX, RecordType.NS, RecordType.CNAME):
        return value.rstrip(".").lower()

    return value


def types_for_depth(depth: str) -> tuple[RecordType, ...]:
    """Return the record types to query at this investigation depth."""
    return TYPES_BY_DEPTH.get(depth.lower(), TYPES_BY_DEPTH["standard"])
