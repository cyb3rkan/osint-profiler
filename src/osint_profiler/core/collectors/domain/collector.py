"""Public domain intelligence.

A domain is one of the few OSINT artefacts with an authoritative public record
behind it. Registration dates, registrar, nameservers and mail routing all come
from registries and DNS rather than from someone's self-description, which
makes them unusually reliable — and worth keeping separate from the claims a
person makes about themselves.

That reliability is about the *record*, not about ownership. Two distinctions
carry the weight here.

**Whose domain it is.** A domain supplied as a seed is one the operator asserts
belongs to the target. A domain derived from somewhere else — the site linked
on a GitHub profile, the mail host behind an address — is infrastructure the
target touches, not infrastructure they own. Shared hosting means thousands of
people touch the same nameservers.

**What the registry actually published.** Most registrations are now behind
privacy services. A redacted registrant is recorded as redacted: that the
owner chose privacy is itself a finding, and going around it is not what this
tool does.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.domain.dns import (
    DEFAULT_DOH_ENDPOINT,
    DnsError,
    DnsLookup,
    RecordType,
    decode_doh,
    doh_endpoint,
    parse_doh,
    types_for_depth,
)
from osint_profiler.core.collectors.domain.rdap import (
    DEFAULT_RDAP_ROOT,
    RdapError,
    RdapNotFoundError,
    RdapRecord,
    classify_rdap_status,
    decode_rdap,
    parse_rdap,
    rdap_endpoint,
)
from osint_profiler.core.models import EvidenceType, InvestigationDepth, SeedType
from osint_profiler.core.reliability.service import SourceContext, SourceKind
from osint_profiler.core.security.http_client import HttpClientError

#: How many domains one run will look at, by depth. Each domain costs one
#: RDAP call plus one DNS query per record type.
MAX_DOMAINS_BY_DEPTH: dict[InvestigationDepth, int] = {
    InvestigationDepth.QUICK: 2,
    InvestigationDepth.STANDARD: 5,
    InvestigationDepth.DEEP: 15,
}

#: Whether the registration record is read, by depth. QUICK skips it: a
#: bootstrap redirect plus the registry call is two requests for context that
#: a quick pass does not need.
FETCH_RDAP_BY_DEPTH: dict[InvestigationDepth, bool] = {
    InvestigationDepth.QUICK: False,
    InvestigationDepth.STANDARD: True,
    InvestigationDepth.DEEP: True,
}

#: A hostname, loosely. The seed layer has already validated the seeds; this
#: catches hosts derived from other evidence.
_HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)[a-z\d](?:[a-z\d-]{0,61}[a-z\d])?"
    r"(?:\.[a-z\d](?:[a-z\d-]{0,61}[a-z\d])?)+$",
    re.IGNORECASE,
)

#: TXT record prefixes that name a third-party service the domain uses. These
#: are the interesting ones: a verification token is a SaaS product the owner
#: signed up for.
_SERVICE_TXT_PREFIXES = (
    "google-site-verification=",
    "ms=",
    "facebook-domain-verification=",
    "apple-domain-verification=",
    "atlassian-domain-verification=",
    "stripe-verification=",
    "adobe-idp-site-verification=",
    "docusign=",
    "zoom-domain-verification=",
    "v=spf1",
)

Submit = Callable[..., None]


@dataclass(frozen=True, slots=True)
class DomainCandidate:
    """One domain to look at, and how strong the ownership claim is."""

    domain: str
    #: True when the operator supplied it rather than it being derived.
    supplied: bool
    origin: str


@dataclass(slots=True)
class DomainReading:
    """Everything read about one domain."""

    candidate: DomainCandidate
    registration: RdapRecord | None = None
    lookups: list[DnsLookup] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def domain(self) -> str:
        return self.candidate.domain

    def answers_for(self, record_type: RecordType) -> list[str]:
        """Return the values found for one record type."""
        return [
            value
            for lookup in self.lookups
            if lookup.record_type is record_type
            for value in lookup.values
        ]

    @property
    def resolves(self) -> bool | None:
        """Whether the domain resolves at all, or None if nothing is known."""
        for lookup in self.lookups:
            if lookup.record_type in (RecordType.A, RecordType.AAAA):
                if lookup.exists:
                    return True
                if lookup.exists is False:
                    return False
        return None


@dataclass(slots=True)
class DomainCollector(Collector):
    """Reads public registration and DNS records for the domains in scope."""

    name: str = "domain"
    required_seed_types: frozenset[SeedType] = frozenset(
        {SeedType.DOMAIN, SeedType.WEBSITE, SeedType.EMAIL}
    )

    rdap_root: str = DEFAULT_RDAP_ROOT
    #: Configurable so an operator who does not want a third-party resolver
    #: seeing these lookups can point it at their own.
    doh_endpoint: str = DEFAULT_DOH_ENDPOINT
    max_concurrency: int = 3

    async def collect(self, context: CollectorContext) -> CollectorResult:
        """Read registration and DNS records for the candidate domains."""
        result = CollectorResult(collector_name=self.name)

        if context.http is None:
            return CollectorResult.skipped(
                self.name, "no HTTP client available for RDAP or DNS"
            )

        candidates = self._candidates(context)
        if not candidates:
            return CollectorResult.skipped(self.name, "no seeds naming a domain")

        semaphore = asyncio.Semaphore(self.max_concurrency)
        readings = await asyncio.gather(
            *(self._read(context, candidate, semaphore) for candidate in candidates)
        )

        for reading in readings:
            self._record(context, result, reading)

        result.metadata.update(self._summarize(list(readings)))
        return result

    # -- candidate selection ---------------------------------------------

    def _candidates(self, context: CollectorContext) -> list[DomainCandidate]:
        """Work out which domains to read, strongest claim first."""
        limit = MAX_DOMAINS_BY_DEPTH.get(context.depth, 5)
        seen: set[str] = set()
        supplied: list[DomainCandidate] = []
        derived: list[DomainCandidate] = []

        def add(
            host: str, *, is_supplied: bool, origin: str
        ) -> None:
            domain = self._normalize(host)
            if not domain or domain in seen:
                return
            seen.add(domain)
            target = supplied if is_supplied else derived
            target.append(
                DomainCandidate(domain=domain, supplied=is_supplied, origin=origin)
            )

        for value in context.seed_values(SeedType.DOMAIN):
            add(value, is_supplied=True, origin=f"domain seed {value!r}")

        for value in context.seed_values(SeedType.WEBSITE):
            host = self._host_of(value)
            if host:
                add(host, is_supplied=True, origin=f"website seed {value!r}")

        for value in context.seed_values(SeedType.EMAIL):
            # The mail domain behind an address is infrastructure the target
            # uses, not one they own — gmail.com is nobody's personal domain.
            _, _, host = value.partition("@")
            if host:
                add(
                    host,
                    is_supplied=False,
                    origin=f"mail domain of email seed {value!r}",
                )

        return (supplied + derived)[:limit]

    @staticmethod
    def _normalize(host: str) -> str:
        """Return a bare hostname, or empty if this is not one."""
        candidate = host.strip().lower().rstrip(".")
        if "://" in candidate:
            candidate = candidate.split("://", 1)[1]
        candidate = candidate.split("/", 1)[0].split("?", 1)[0]
        if "@" in candidate:
            candidate = candidate.rsplit("@", 1)[1]
        candidate = candidate.split(":", 1)[0]
        return candidate if _HOSTNAME_RE.match(candidate) else ""

    @staticmethod
    def _host_of(url: str) -> str:
        """Extract the host from a URL."""
        candidate = url.strip()
        if "://" in candidate:
            candidate = candidate.split("://", 1)[1]
        return candidate.split("/", 1)[0]

    # -- reading ----------------------------------------------------------

    async def _read(
        self,
        context: CollectorContext,
        candidate: DomainCandidate,
        semaphore: asyncio.Semaphore,
    ) -> DomainReading:
        """Read one domain, recording rather than raising every failure."""
        reading = DomainReading(candidate=candidate)

        async with semaphore:
            if FETCH_RDAP_BY_DEPTH.get(context.depth, True):
                await self._read_registration(context, reading)
            await self._read_dns(context, reading)

        return reading

    async def _read_registration(
        self, context: CollectorContext, reading: DomainReading
    ) -> None:
        """Read the registration record, tolerating its absence."""
        url = rdap_endpoint(reading.domain, root=self.rdap_root)
        try:
            context.check_scope(url)
            payload = await self._get(context, url, classify_rdap_status, decode_rdap)
        except RdapNotFoundError:
            reading.failures.append("no registration record published for this domain")
            return
        except asyncio.CancelledError:
            raise
        except (RdapError, HttpClientError) as exc:
            reading.failures.append(f"registration lookup failed: {exc}")
            return
        except Exception as exc:  # one lookup, not a dead run
            reading.failures.append(f"registration lookup failed: {type(exc).__name__}")
            return

        reading.registration = parse_rdap(payload, domain=reading.domain)

    async def _read_dns(
        self, context: CollectorContext, reading: DomainReading
    ) -> None:
        """Query the record types this depth level permits."""
        for record_type in types_for_depth(context.depth.value):
            url = doh_endpoint(
                reading.domain, record_type, endpoint=self.doh_endpoint
            )
            try:
                context.check_scope(url)
                payload = await self._get(context, url, None, decode_doh)
            except asyncio.CancelledError:
                raise
            except (DnsError, HttpClientError) as exc:
                reading.lookups.append(
                    DnsLookup(
                        domain=reading.domain,
                        record_type=record_type,
                        error=str(exc),
                    )
                )
                continue
            except Exception as exc:
                reading.lookups.append(
                    DnsLookup(
                        domain=reading.domain,
                        record_type=record_type,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue

            reading.lookups.append(
                parse_doh(payload, domain=reading.domain, record_type=record_type)
            )

    @staticmethod
    async def _get(
        context: CollectorContext,
        url: str,
        classify: Callable[[int | None], None] | None,
        decode: Callable[[bytes], object],
    ) -> object:
        """Fetch, check the status, and decode one response."""
        assert context.http is not None
        response = await context.http.get(url)
        status = getattr(response, "status_code", None)

        if classify is not None:
            classify(status)
        elif status is None or not (200 <= int(status) < 300):
            raise DnsError(f"resolver returned HTTP {status}")

        return decode(getattr(response, "content", b""))

    # -- evidence ---------------------------------------------------------

    def _record(
        self,
        context: CollectorContext,
        result: CollectorResult,
        reading: DomainReading,
    ) -> None:
        """Turn one domain's records into evidence."""
        supplied = reading.candidate.supplied
        domain = reading.domain

        # A registry is authoritative about the record. It is not authoritative
        # about who the target is, so a derived domain stays identity-uncertain.
        source_context = SourceContext(
            target_controlled=supplied,
            primary_source=True,
            attributed=bool(
                reading.registration and reading.registration.registrar
            ),
            dated=bool(reading.registration and reading.registration.registered_at),
            identity_uncertain=not supplied,
        )
        origin = (
            "domain supplied as a seed"
            if supplied
            else "domain derived from other evidence; ownership unestablished"
        )

        def submit(raw: str, data_type: EvidenceType, *, note: str) -> None:
            intake = context.evidence.submit(
                source_type="domain",
                collector=self.name,
                raw_value=raw,
                normalized_value=raw,
                data_type=data_type,
                source_url=f"https://{domain}",
                source_kind=SourceKind.PUBLIC_REGISTRY,
                source_context=source_context,
                confidence_explanation=f"{note}; {origin}",
            )
            if not intake.is_duplicate:
                result.evidence.append(intake.evidence)

        submit(domain, EvidenceType.OBSERVATION, note="domain in scope of the investigation")

        if reading.registration is not None:
            self._record_registration(reading.registration, submit)
        self._record_dns(reading, submit)

    @staticmethod
    def _record_registration(record: RdapRecord, submit: Submit) -> None:
        """Record what the registry published."""
        if record.registrar:
            submit(
                f"registrar: {record.registrar}",
                EvidenceType.OBSERVATION,
                note="registrar named in the public registration record",
            )

        if record.registered_at:
            submit(
                f"registered: {record.registered_at.date().isoformat()}",
                EvidenceType.OBSERVATION,
                note="registration date from the registry",
            )

        for nameserver in record.nameservers:
            submit(
                f"ns: {nameserver}",
                EvidenceType.RELATION,
                note="nameserver in the public registration record",
            )

        if record.is_privacy_protected:
            # Recorded as a finding rather than treated as missing data: the
            # owner chose privacy, and that is worth knowing.
            submit(
                f"{record.domain}: registrant details redacted by a privacy service",
                EvidenceType.OBSERVATION,
                note="registrant withheld; recorded as published, not worked around",
            )

        for contact in record.contacts:
            if contact.redacted:
                continue
            if contact.organization:
                submit(
                    f"{contact.role} organization: {contact.organization}",
                    EvidenceType.OBSERVATION,
                    note="organization published in the registration record",
                )
            if contact.country:
                submit(
                    f"{contact.role} country: {contact.country}",
                    EvidenceType.OBSERVATION,
                    note="country published in the registration record",
                )

    @staticmethod
    def _record_dns(reading: DomainReading, submit: Submit) -> None:
        """Record the DNS records worth carrying into the graph."""
        for host in reading.answers_for(RecordType.MX):
            # Mail routing frequently names an employer or a provider, which
            # is a relationship rather than a property of the domain.
            submit(
                f"mx: {host}",
                EvidenceType.RELATION,
                note="mail exchanger for the domain",
            )

        for host in reading.answers_for(RecordType.NS):
            submit(
                f"ns: {host}",
                EvidenceType.RELATION,
                note="nameserver serving the domain",
            )

        for target in reading.answers_for(RecordType.CNAME):
            submit(
                f"cname: {target}",
                EvidenceType.RELATION,
                note="alias target for the domain",
            )

        for value in reading.answers_for(RecordType.TXT):
            service = _service_from_txt(value)
            if service:
                submit(
                    f"uses: {service}",
                    EvidenceType.RELATION,
                    note="third-party service named in a TXT record",
                )

    @staticmethod
    def _summarize(readings: list[DomainReading]) -> dict[str, object]:
        """Report what was read, and what could not be."""
        return {
            "domains": [
                {
                    "domain": r.domain,
                    "supplied": r.candidate.supplied,
                    "origin": r.candidate.origin,
                    "resolves": r.resolves,
                    "registrar": r.registration.registrar if r.registration else "",
                    "registered": (
                        r.registration.registered_at.date().isoformat()
                        if r.registration and r.registration.registered_at
                        else None
                    ),
                    "privacy_protected": (
                        r.registration.is_privacy_protected if r.registration else None
                    ),
                    "records": {
                        lookup.record_type.value: lookup.values
                        for lookup in r.lookups
                        if lookup.values
                    },
                    # Lookups that never completed. Kept apart from records
                    # that genuinely do not exist.
                    "unresolved": [
                        lookup.record_type.value
                        for lookup in r.lookups
                        if not lookup.succeeded
                    ],
                    "failures": r.failures,
                }
                for r in readings
            ],
            "counts": {
                "domains": len(readings),
                "with_registration": len(
                    [r for r in readings if r.registration is not None]
                ),
                "privacy_protected": len(
                    [
                        r
                        for r in readings
                        if r.registration and r.registration.is_privacy_protected
                    ]
                ),
            },
        }


def _service_from_txt(value: str) -> str:
    """Return the third-party service a TXT record names, if it names one."""
    lowered = value.lower()
    for prefix in _SERVICE_TXT_PREFIXES:
        if lowered.startswith(prefix):
            # The token itself is not intelligence; that the product is in use
            # is. Recording the token would store a secret-shaped string for
            # no benefit.
            return prefix.rstrip("=").replace("v=spf1", "spf (mail provider)")
    return ""
