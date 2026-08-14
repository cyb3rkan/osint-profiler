"""What one piece of evidence says about who someone is.

Entity resolution cannot compare raw evidence records directly: one is a GitHub
profile URL, another a line of PDF metadata, a third a DNS record. Before any
of them can be weighed against each other they have to be reduced to the same
shape — a claim of the form "this source says the subject is associated with
this identifier".

That reduction is what this module does, and it is deliberately mechanical. No
judgement about whether the claim is *true* happens here; that is the resolver's
job. The only decisions made are what kind of identifier a value is and how
narrowly that kind of identifier picks out one person.

The weights are the heart of it. They encode a single idea:

**A shared identifier is only evidence of a shared person to the degree that
the identifier is rare.** Two accounts on `erkan.example` is close to proof.
Two accounts in Istanbul is close to nothing. Getting this backwards is how a
resolver merges strangers, which this platform treats as its worst failure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from osint_profiler.core.collectors.web.parser import clean_text
from osint_profiler.core.models import Evidence, EvidenceType
from osint_profiler.core.scoring.distinctiveness import (
    FREEMAIL_HOSTS,
    KNOWN_PROFILE_HOSTS,
)


class ClaimType(StrEnum):
    """What kind of identifier a claim carries.

    Ordered loosely by how narrowly each picks out one person, which is what
    the weights below make precise.
    """

    #: An address one person controls. Close to an identifier on its own.
    EMAIL = "email"
    #: A profile on a named platform: one URL, one account.
    PROFILE_URL = "profile_url"
    #: A domain someone owns.
    DOMAIN = "domain"
    #: A handle. Distinctive when long and unusual, worthless when short.
    USERNAME = "username"
    #: A person's name as written somewhere.
    DISPLAY_NAME = "display_name"
    #: An employer or school.
    AFFILIATION = "affiliation"
    #: A city or country.
    LOCATION = "location"
    #: A programming language, tool or technology.
    TECHNOLOGY = "technology"
    #: Anything that carries identity signal but fits no category above.
    OTHER = "other"


#: How much a shared claim of each type contributes toward believing two sets
#: of evidence describe one person.
#:
#: The spread is intentionally wide. A matching email is worth roughly six
#: matching cities, because it *is* roughly six cities' worth of evidence — and
#: a resolver that treated them as comparable would merge every developer in
#: the same city into one person.
MATCH_WEIGHTS: dict[ClaimType, float] = {
    # An address is the closest thing to an identifier in this model: two
    # sources naming the same mailbox are describing the same person barring
    # a shared or role account, which the specificity discount handles.
    ClaimType.EMAIL: 0.93,
    ClaimType.DOMAIN: 0.80,
    ClaimType.PROFILE_URL: 0.75,
    ClaimType.USERNAME: 0.45,
    ClaimType.DISPLAY_NAME: 0.35,
    ClaimType.AFFILIATION: 0.25,
    ClaimType.TECHNOLOGY: 0.10,
    # Location is the trap. It feels like strong evidence and is almost none:
    # millions of people share a city. It is kept in the model because it
    # corroborates other matches, not because it establishes anything alone.
    ClaimType.LOCATION: 0.08,
    ClaimType.OTHER: 0.05,
}

#: How much a *conflicting* claim of each type argues two sets of evidence are
#: different people.
#:
#: Not the mirror of MATCH_WEIGHTS, because conflict and agreement are not
#: symmetric. Two different emails prove nothing — people have several. Two
#: different values for a genuinely singular attribute are more telling.
CONFLICT_WEIGHTS: dict[ClaimType, float] = {
    # People hold many addresses, handles and profiles at once, so a second
    # value is normal rather than contradictory.
    ClaimType.EMAIL: 0.0,
    ClaimType.PROFILE_URL: 0.0,
    ClaimType.USERNAME: 0.0,
    ClaimType.DOMAIN: 0.0,
    ClaimType.TECHNOLOGY: 0.0,
    # A different name is weak evidence of a different person: people use
    # nicknames, transliterations and maiden names.
    ClaimType.DISPLAY_NAME: 0.15,
    # Two employers or two cities may simply be two points in time, which the
    # temporal layer resolves later. Weak on purpose.
    ClaimType.AFFILIATION: 0.10,
    ClaimType.LOCATION: 0.10,
    ClaimType.OTHER: 0.0,
}

#: Handles too short or too generic to mean anything when they match.
GENERIC_USERNAMES: frozenset[str] = frozenset(
    {
        "admin", "info", "test", "user", "root", "mail", "contact", "support",
        "dev", "me", "web", "blog", "home", "news", "team", "hello", "john",
        "guest", "demo", "public", "official", "help", "sales", "office",
    }
)

#: Below this length a handle matching is coincidence more often than not.
MIN_DISTINCTIVE_HANDLE = 5

_PROFILE_URL_RE = re.compile(r"^https?://([^/]+)/(.+)$", re.IGNORECASE)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})


@dataclass(frozen=True, slots=True)
class IdentityClaim:
    """One identifier, as asserted by one piece of evidence.

    `evidence_id` is mandatory: a claim that cannot name the evidence behind it
    is exactly the unsupported assertion this platform refuses to act on.
    """

    claim_type: ClaimType
    #: Comparable form, used for matching.
    value: str
    #: As it appeared, kept for display.
    raw_value: str
    evidence_id: str
    source_url: str | None = None
    #: How much the evidence behind this claim can be trusted, 0.0–1.0.
    source_confidence: float = 0.5

    @property
    def match_weight(self) -> float:
        """How much this claim matching contributes to believing two are one.

        Weakened for values that are common enough that matching them says
        little — a short handle, a generic name, a freemail address.
        """
        base = MATCH_WEIGHTS.get(self.claim_type, 0.05)
        return base * self._specificity()

    @property
    def conflict_weight(self) -> float:
        """How much this claim differing argues two are different people."""
        return CONFLICT_WEIGHTS.get(self.claim_type, 0.0)

    def _specificity(self) -> float:
        """Discount a value that many people would share.

        Without this the resolver treats matching `dev` as it treats matching
        `erkan-sahin-1997`, and every developer using a generic handle collapses
        into one person.
        """
        if self.claim_type in (ClaimType.USERNAME, ClaimType.DISPLAY_NAME):
            if self.value in GENERIC_USERNAMES:
                return 0.1
            if len(self.value) < MIN_DISTINCTIVE_HANDLE:
                return 0.3

        if self.claim_type is ClaimType.EMAIL:
            _, _, host = self.value.partition("@")
            # The local part still identifies one mailbox; it is the domain
            # that stops carrying affiliation signal.
            if host in FREEMAIL_HOSTS:
                return 0.85

        return 1.0


def claims_from_evidence(evidence: Evidence) -> list[IdentityClaim]:
    """Reduce one evidence record to the identity claims it carries.

    Returns an empty list when the evidence says nothing about identity, which
    is the common case for things like page titles and technology mentions
    with no distinguishing content.
    """
    value = clean_text(evidence.normalized_value, limit=500)
    if not value:
        return []

    claims: list[IdentityClaim] = []

    def add(claim_type: ClaimType, comparable: str) -> None:
        if comparable:
            claims.append(
                IdentityClaim(
                    claim_type=claim_type,
                    value=comparable,
                    raw_value=value,
                    evidence_id=evidence.id,
                    source_url=evidence.source_url,
                    source_confidence=evidence.confidence.score,
                )
            )

    # A prefixed value is a collector stating what kind of thing it found.
    prefix, _, remainder = value.partition(": ")
    labelled = remainder.strip() if remainder else ""

    if labelled:
        claim_type = _TYPE_BY_PREFIX.get(prefix.strip().lower())
        if claim_type is not None:
            add(claim_type, _comparable(claim_type, labelled))
            return claims

    if _EMAIL_RE.match(value):
        add(ClaimType.EMAIL, value.lower())
        return claims

    if value.lower().startswith(("http://", "https://")):
        for claim_type, comparable in _from_url(value):
            add(claim_type, comparable)
        return claims

    inferred = _TYPE_BY_EVIDENCE.get(evidence.data_type)
    if inferred is not None:
        add(inferred, _comparable(inferred, value))

    return claims


def _from_url(url: str) -> list[tuple[ClaimType, str]]:
    """Derive claims from a URL.

    A profile URL on a known platform yields two claims: the profile itself,
    and the handle within it. The handle is what links an account here to an
    account somewhere else entirely.
    """
    match = _PROFILE_URL_RE.match(url)
    if not match:
        return []

    host = match.group(1).lower().removeprefix("www.").split(":", 1)[0]
    path = match.group(2).strip("/")

    if not _is_known_profile_host(host):
        # An unrecognized host is still a domain association, which is worth
        # something — just not the "one URL, one account" of a known platform.
        return [(ClaimType.DOMAIN, _registrable(host))]

    claims: list[tuple[ClaimType, str]] = [
        (ClaimType.PROFILE_URL, f"{host}/{path.lower()}")
    ]

    handle = path.split("/", 1)[0].lstrip("@~").lower()
    if handle:
        claims.append((ClaimType.USERNAME, handle))

    return claims


def _is_known_profile_host(host: str) -> bool:
    """Match on label boundaries so a lookalike host does not pass."""
    return any(
        host == known or host.endswith(f".{known}") for known in KNOWN_PROFILE_HOSTS
    )


def _registrable(host: str) -> str:
    """Reduce a hostname to something two subdomains of one site share."""
    labels = host.rstrip(".").split(".")
    return ".".join(labels[-2:]) if len(labels) >= 2 else host


def _comparable(claim_type: ClaimType, value: str) -> str:
    """Return the form of `value` used for matching.

    Turkish casing is applied to names and places, where dotted and dotless i
    are the same letter in different positions. It is deliberately *not*
    applied to handles and addresses: those are identifiers owned by a
    platform, where `ERKAN` must fold to `erkan`, not `erkan`'s Turkish
    counterpart.
    """
    if claim_type in (ClaimType.DISPLAY_NAME, ClaimType.LOCATION, ClaimType.AFFILIATION):
        return " ".join(value.translate(_TR_LOWER).lower().split())
    if claim_type is ClaimType.TECHNOLOGY:
        return value.lower().strip()
    return value.lower().strip().strip("/")


#: Prefixes collectors use when they state what kind of value follows.
#:
#: The explicit claim-type names exist because a collector that knows what it
#: found had no way to say so: a display name and a stated city arrived as
#: bare observations, fell through to OTHER, and never reached the graph. The
#: prose note beside each value said "display name on the profile" — readable
#: by a person, invisible to everything downstream.
_TYPE_BY_PREFIX: dict[str, ClaimType] = {
    "author": ClaimType.DISPLAY_NAME,
    "display_name": ClaimType.DISPLAY_NAME,
    "twitter": ClaimType.USERNAME,
    "username": ClaimType.USERNAME,
    "email": ClaimType.EMAIL,
    "location": ClaimType.LOCATION,
    "affiliation": ClaimType.AFFILIATION,
    "mx": ClaimType.DOMAIN,
    "ns": ClaimType.DOMAIN,
    "cname": ClaimType.DOMAIN,
    "uses": ClaimType.TECHNOLOGY,
    "registrar": ClaimType.AFFILIATION,
}

#: Fallback mapping when nothing more specific applies.
_TYPE_BY_EVIDENCE: dict[EvidenceType, ClaimType] = {
    EvidenceType.PROFILE: ClaimType.PROFILE_URL,
    EvidenceType.WEBSITE: ClaimType.DOMAIN,
    EvidenceType.RELATION: ClaimType.OTHER,
    EvidenceType.DOCUMENT: ClaimType.OTHER,
    EvidenceType.IMAGE: ClaimType.OTHER,
    EvidenceType.OBSERVATION: ClaimType.OTHER,
}
