"""Seed normalization and format validation.

Seeds are the only user-controlled input that later drives network fetches and
search queries, so they are validated at the door rather than trusted downstream.

Normalization is deliberately conservative: it makes equivalent values compare
equal (case, whitespace, URL scheme) but never invents or corrects data.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata

from osint_profiler.core.models import SeedType

#: Longest accepted seed value. Guards the database and any downstream query
#: builder from absurd input; well beyond any real name, handle or URL.
MAX_SEED_LENGTH = 512

#: Hostname labels per RFC 1035, plus internationalized characters which are
#: normalized to NFC beforehand.
_LABEL = r"[a-z0-9¡-￿](?:[a-z0-9¡-￿-]{0,61}[a-z0-9¡-￿])?"
_HOSTNAME_RE = re.compile(rf"^{_LABEL}(?:\.{_LABEL})+$", re.IGNORECASE)

#: Deliberately permissive: the goal is to reject obvious nonsense, not to
#: re-implement RFC 5322. Exactly one @, a plausible local part, a real host.
_EMAIL_RE = re.compile(r"^[^@\s]{1,64}@(?P<host>[^@\s]+)$")

#: Handles across the platforms we care about: letters, digits, and the
#: separators sites actually permit.
_USERNAME_RE = re.compile(r"^[\w.\-]{1,64}$", re.UNICODE)

#: Schemes a collector may safely fetch. Anything else (javascript:, file:,
#: data:) is refused outright — those are not public web resources.
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})

#: A value copied from an example and never filled in: `<...>` anywhere, or
#: nothing but `{...}` or `${...}`. HTML has closing tags and is not one. Words
#: such as "city" are not looked for, because any of them could be a real name.
_PLACEHOLDER_RE = re.compile(r"^(?!.*</).*<[^<>]+>|^\$?\{[^{}]+\}$|^\{\{[^{}]+\}\}$")

#: Turkish dotted/dotless i pairs. Python's str.lower()/upper() apply the
#: invariant Unicode mapping, which mangles these.
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
_TR_UPPER = str.maketrans({"ı": "I", "i": "İ"})


class SeedValidationError(ValueError):
    """Raised when a seed value does not match the format its type requires."""


def normalize_unicode(value: str) -> str:
    """Apply NFC normalization and collapse whitespace.

    NFC matters for Turkish and other non-ASCII input: the same visible string
    can arrive as precomposed or decomposed codepoints, and those would
    otherwise compare unequal and deduplicate incorrectly.
    """
    return " ".join(unicodedata.normalize("NFC", value).split())


def turkish_lower(value: str) -> str:
    """Lowercase using Turkish casing rules.

    ``"IŞIK".lower()`` yields ``"ışık"`` only if I maps to ı; the invariant
    mapping produces ``"i̇şık"`` instead, corrupting the value.
    """
    return value.translate(_TR_LOWER).lower()


def turkish_title(value: str) -> str:
    """Title-case each word using Turkish casing rules."""
    words = []
    for word in value.split():
        if not word:
            continue
        head = word[0].translate(_TR_UPPER).upper()
        tail = turkish_lower(word[1:])
        words.append(head + tail)
    return " ".join(words)


def normalize_seed(seed_type: SeedType, value: str) -> str:
    """Return the canonical form of `value` for `seed_type`.

    Raises SeedValidationError when the value cannot be a valid instance of
    that type.
    """
    cleaned = normalize_unicode(value)
    if not cleaned:
        raise SeedValidationError("Seed value is required")
    if len(cleaned) > MAX_SEED_LENGTH:
        raise SeedValidationError(
            f"Seed value exceeds {MAX_SEED_LENGTH} characters"
        )

    if _PLACEHOLDER_RE.search(cleaned):
        raise SeedValidationError(
            f"{cleaned!r} still contains a placeholder; replace it, brackets "
            "included, with the real value"
        )

    handler = _NORMALIZERS.get(seed_type, _normalize_freeform)
    return handler(cleaned)


def _normalize_freeform(value: str) -> str:
    """Text seeds (city, school, company, aliases) keep their shape."""
    return value


def _normalize_full_name(value: str) -> str:
    return turkish_title(value)


def _normalize_username(value: str) -> str:
    """Usernames are compared case-insensitively and must be handle-shaped.

    Casing here is the invariant Unicode mapping, not the Turkish one: a handle
    is an identifier owned by a platform, and ``ERKAN_SAHIN`` must resolve to
    ``erkan_sahin``. Applying Turkish rules would yield ``erkan_sahın``, which
    is a different account.
    """
    candidate = value.lower()
    if not _USERNAME_RE.match(candidate):
        raise SeedValidationError(
            f"{value!r} is not a valid username; expected letters, digits, dot, "
            "underscore or hyphen"
        )
    return candidate


def _normalize_email(value: str) -> str:
    """Addresses are identifiers, so casing is invariant, not Turkish."""
    candidate = value.replace(" ", "").lower()
    match = _EMAIL_RE.match(candidate)
    if not match:
        raise SeedValidationError(f"{value!r} is not a valid email address")

    host = _validate_host(match.group("host"), original=value)
    local = candidate.rsplit("@", 1)[0]
    return f"{local}@{host}"


def _normalize_domain(value: str) -> str:
    """Reduce a domain seed to a bare hostname.

    A URL is accepted and reduced, because users routinely paste one where a
    domain is asked for. Hostnames are identifiers, so casing is invariant.
    """
    candidate = value.lower()
    if "://" in candidate:
        candidate = candidate.split("://", 1)[1]
    candidate = candidate.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in candidate:
        candidate = candidate.rsplit("@", 1)[1]
    if candidate.startswith("["):
        candidate = candidate.partition("]")[0].lstrip("[")
    elif ":" in candidate:
        candidate = candidate.split(":", 1)[0]

    return _validate_host(candidate.rstrip("."), original=value)


def _normalize_website(value: str) -> str:
    """Validate a website seed and return it with an explicit scheme.

    Only http(s) is allowed. ``javascript:``, ``file:`` and ``data:`` URLs are
    not public web resources and must never reach a fetcher.
    """
    candidate = value.strip()

    if "://" in candidate:
        scheme, _, remainder = candidate.partition("://")
        scheme = scheme.lower()
        if scheme not in _ALLOWED_URL_SCHEMES:
            raise SeedValidationError(
                f"URL scheme {scheme!r} is not allowed; use http or https"
            )
    elif ":" in candidate.split("/", 1)[0]:
        # Scheme-like prefix without '//' — javascript:, data:, mailto:
        prefix = candidate.split(":", 1)[0].lower()
        if not prefix.isdigit():
            raise SeedValidationError(
                f"URL scheme {prefix!r} is not allowed; use http or https"
            )
        scheme, remainder = "https", candidate
    else:
        scheme, remainder = "https", candidate

    host_part = remainder.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in host_part:
        host_part = host_part.rsplit("@", 1)[1]

    port = ""
    if host_part.startswith("["):
        host_only = host_part.partition("]")[0].lstrip("[")
    elif ":" in host_part:
        host_only, _, port = host_part.partition(":")
        if port and not port.isdigit():
            raise SeedValidationError(f"{value!r} has an invalid port")
    else:
        host_only = host_part

    host = _validate_host(host_only.lower().rstrip("."), original=value)

    path = remainder[len(host_part) :]
    authority = f"{host}:{port}" if port else host
    return f"{scheme}://{authority}{path}"


def _validate_host(host: str, *, original: str) -> str:
    """Return `host` if it is a plausible public hostname or IP literal."""
    if not host:
        raise SeedValidationError(f"{original!r} has no host")

    try:
        # An IP literal is a valid host; reachability is the fetcher's problem
        # (see the SSRF guard), not the seed parser's.
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass

    if not _HOSTNAME_RE.match(host):
        raise SeedValidationError(f"{original!r} is not a valid hostname")

    return host


_NORMALIZERS = {
    SeedType.FULL_NAME: _normalize_full_name,
    SeedType.USERNAME: _normalize_username,
    SeedType.KNOWN_ALIAS: _normalize_username,
    SeedType.EMAIL: _normalize_email,
    SeedType.DOMAIN: _normalize_domain,
    SeedType.WEBSITE: _normalize_website,
    SeedType.PUBLIC_SOCIAL_PROFILE: _normalize_website,
    SeedType.PUBLIC_DOCUMENT: _normalize_website,
}
