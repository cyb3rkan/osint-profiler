"""Reading a domain's public registration record.

RDAP is the protocol that replaced WHOIS: same registry data, but JSON over
HTTPS instead of a bespoke text format. That matters here for a practical
reason — it goes through the same guarded HTTP client, the same cache and the
same rate limiting as everything else, rather than opening a second network
path with its own rules.

What registries publish has narrowed considerably. Most now redact registrant
names, addresses and phone numbers behind privacy services, and this module
does not try to defeat that: a redacted field is recorded as redacted. What
remains is still useful — when the domain was registered, who the registrar
is, what nameservers it uses, and whether the registration is recent enough to
matter.

Two rules apply to everything parsed here.

**Redaction is a finding, not a gap to fill.** A domain behind a privacy
service tells you the owner chose privacy. Recording that is honest; going
around it is not what this tool does.

**Registry text is untrusted.** Registrar names and organization fields are
strings from a third party that later reach a model. They are bounded and
flattened at the point of entry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime

from osint_profiler.core.collectors.web.parser import clean_text

#: The IANA-run bootstrap service, which redirects to whichever registry is
#: authoritative for the TLD. Using it means no hard-coded map of TLD to
#: registry endpoint, which would age badly.
DEFAULT_RDAP_ROOT = "https://rdap.org"

#: Ceilings on one registration record.
MAX_NAMESERVERS = 20
MAX_STATUSES = 20
MAX_CONTACTS = 10
MAX_TEXT_LENGTH = 500
MAX_RESPONSE_BYTES = 500_000

#: RDAP event names carrying the dates worth recording.
_EVENT_REGISTRATION = "registration"
_EVENT_EXPIRATION = "expiration"
_EVENT_LAST_CHANGED = "last changed"

#: Marks a field the registry deliberately withheld. Kept distinct from an
#: absent field: "withheld" and "not present" are different facts.
REDACTED = "[redacted]"


class RdapError(RuntimeError):
    """Raised when a registration record could not be read."""


class RdapNotFoundError(RdapError):
    """Raised when the registry reports no such domain.

    An answer, unlike every other failure here.
    """


@dataclass(frozen=True, slots=True)
class RdapContact:
    """One contact on the registration, as far as it is published."""

    role: str
    name: str = ""
    organization: str = ""
    email: str = ""
    country: str = ""
    #: True when the registry published the contact but withheld its details.
    redacted: bool = False


@dataclass(slots=True)
class RdapRecord:
    """A domain's public registration record."""

    domain: str
    handle: str = ""
    registrar: str = ""
    statuses: list[str] = field(default_factory=list)
    nameservers: list[str] = field(default_factory=list)
    contacts: list[RdapContact] = field(default_factory=list)
    registered_at: datetime | None = None
    expires_at: datetime | None = None
    last_changed_at: datetime | None = None
    #: Field names the registry said it had redacted.
    redacted_fields: list[str] = field(default_factory=list)

    @property
    def is_privacy_protected(self) -> bool:
        """Whether the registration hides its registrant.

        A finding in its own right: it says the owner chose privacy, and it
        explains why the contact fields below are empty.
        """
        return bool(self.redacted_fields) or any(c.redacted for c in self.contacts)

    @property
    def age_days(self) -> int | None:
        """How long ago the domain was registered, in days."""
        if self.registered_at is None:
            return None
        return (datetime.now(UTC) - self.registered_at).days


def rdap_endpoint(domain: str, *, root: str = DEFAULT_RDAP_ROOT) -> str:
    """Return the bootstrap URL for a domain's registration record."""
    return f"{root.rstrip('/')}/domain/{domain.strip().lower()}"


def decode_rdap(content: bytes | str) -> object:
    """Decode an RDAP response, refusing anything oversized or malformed."""
    raw = content if isinstance(content, bytes) else content.encode("utf-8")
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RdapError("RDAP response exceeded the size limit")

    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError) as exc:
        raise RdapError("RDAP returned a malformed JSON body") from exc


def classify_rdap_status(status: int | None) -> None:
    """Raise the error matching an unsuccessful RDAP status."""
    if status is None:
        raise RdapError("RDAP gave no usable response status")
    if 200 <= status < 300:
        return
    if status == 404:
        raise RdapNotFoundError("The registry reports no such domain")
    if status == 429:
        raise RdapError("RDAP rate limit reached")
    raise RdapError(f"RDAP returned HTTP {status}")


def parse_rdap(payload: object, *, domain: str) -> RdapRecord | None:
    """Build a registration record from an RDAP response.

    Written defensively throughout: registries differ in which optional fields
    they populate, and a record with fewer fields is a normal outcome rather
    than an error.
    """
    if not isinstance(payload, dict):
        return None

    record = RdapRecord(
        domain=_text(payload.get("ldhName"), limit=253) or domain.strip().lower(),
        handle=_text(payload.get("handle"), limit=100),
    )

    record.statuses = [
        _text(status, limit=50)
        for status in _as_list(payload.get("status"))[:MAX_STATUSES]
        if isinstance(status, str)
    ]
    record.nameservers = _parse_nameservers(payload.get("nameservers"))
    record.redacted_fields = _parse_redactions(payload.get("redacted"))

    _apply_events(record, payload.get("events"))
    record.contacts = _parse_entities(payload.get("entities"), record)

    return record


def _parse_nameservers(payload: object) -> list[str]:
    """Extract nameserver hostnames."""
    names: list[str] = []
    for entry in _as_list(payload)[:MAX_NAMESERVERS]:
        if not isinstance(entry, dict):
            continue
        name = _text(entry.get("ldhName"), limit=253)
        if name:
            names.append(name.lower())
    return names


def _parse_redactions(payload: object) -> list[str]:
    """Extract the field names the registry says it withheld.

    RDAP's redaction extension names what was removed. Recording those names
    keeps "withheld" distinct from "the registry simply has no such field".
    """
    redacted: list[str] = []
    for entry in _as_list(payload)[:MAX_CONTACTS]:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if isinstance(name, dict):
            label = _text(name.get("description") or name.get("type"), limit=100)
        else:
            label = _text(name, limit=100)
        if label:
            redacted.append(label)
    return redacted


def _apply_events(record: RdapRecord, payload: object) -> None:
    """Fill in the registration dates from RDAP's event list."""
    for entry in _as_list(payload)[:MAX_STATUSES]:
        if not isinstance(entry, dict):
            continue
        action = _text(entry.get("eventAction"), limit=50).lower()
        moment = _timestamp(entry.get("eventDate"))
        if moment is None:
            continue

        if action == _EVENT_REGISTRATION:
            record.registered_at = moment
        elif action == _EVENT_EXPIRATION:
            # Expiry is legitimately in the future, unlike every other date
            # this platform records.
            record.expires_at = moment
        elif action == _EVENT_LAST_CHANGED:
            record.last_changed_at = moment


def _parse_entities(payload: object, record: RdapRecord) -> list[RdapContact]:
    """Extract contacts, and the registrar name, from RDAP's entity list."""
    contacts: list[RdapContact] = []

    for entry in _as_list(payload)[:MAX_CONTACTS]:
        if not isinstance(entry, dict):
            continue

        roles = [
            _text(role, limit=50).lower()
            for role in _as_list(entry.get("roles"))
            if isinstance(role, str)
        ]
        vcard = _parse_vcard(entry.get("vcardArray"))

        if "registrar" in roles:
            # The registrar is a company, not the registrant. It is recorded
            # separately so it is never mistaken for the domain's owner.
            record.registrar = vcard.get("fn", "") or vcard.get("org", "")
            continue

        if not roles:
            continue

        redacted = not any(vcard.get(key) for key in ("fn", "org", "email"))
        contacts.append(
            RdapContact(
                role=roles[0],
                name=vcard.get("fn", ""),
                organization=vcard.get("org", ""),
                email=vcard.get("email", ""),
                country=vcard.get("country", ""),
                redacted=redacted,
            )
        )

    return contacts


def _parse_vcard(payload: object) -> dict[str, str]:
    """Extract the useful fields from RDAP's jCard structure.

    jCard is an awkward nested-array format. Only a handful of properties
    matter here, and anything unrecognized is skipped rather than guessed at.
    """
    if not isinstance(payload, list) or len(payload) < 2:
        return {}

    entries = payload[1]
    if not isinstance(entries, list):
        return {}

    fields: dict[str, str] = {}
    for entry in entries[:50]:
        if not isinstance(entry, list) or len(entry) < 4:
            continue
        name = entry[0]
        value = entry[3]
        if not isinstance(name, str):
            continue

        key = name.strip().lower()
        if key == "adr":
            country = _country_from_address(value)
            if country:
                fields["country"] = country
        elif key in ("fn", "org", "email") and isinstance(value, str):
            fields.setdefault(key, _text(value))

    return fields


def _country_from_address(value: object) -> str:
    """Return the country from a jCard address, which is its last element.

    Only the country is taken. A full street address is more precision than
    public OSINT needs, and this platform records coarse location by design.
    """
    if not isinstance(value, list) or not value:
        return ""
    country = value[-1]
    return _text(country, limit=100) if isinstance(country, str) else ""


def _as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _text(value: object, *, limit: int = MAX_TEXT_LENGTH) -> str:
    """Return `value` as bounded single-line text."""
    if not isinstance(value, str):
        return ""
    return clean_text(value, limit=limit)


def _timestamp(value: object) -> datetime | None:
    """Parse an RDAP timestamp, if it is usable."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
