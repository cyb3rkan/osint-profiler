"""Deciding when two requests are the same request.

Caching is only useful if equivalent requests land on the same key, and only
*safe* if inequivalent ones do not. The two failure modes pull in opposite
directions:

* Too strict, and the tool re-fetches pages it already has — wasted budget and
  needless load on the sites being queried.
* Too loose, and one page's content is served as another's. That is not a
  performance bug; it puts the wrong evidence under the wrong URL, and the
  provenance trail then points somewhere the content never came from.

So normalization only touches parts of a URL that are defined to be
case-insensitive or semantically empty. Notably the path is left alone: paths
are case-sensitive, and ``/Users/ErkanSahin`` is a different resource from
``/users/erkansahin``.
"""

from __future__ import annotations

import unicodedata
from hashlib import sha256
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from osint_profiler.core.seed.normalize import turkish_lower

#: Parameters that identify a campaign rather than a resource. Stripping them
#: means the same page arriving from three different links is fetched once.
TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
        "utm_id", "utm_source_platform", "utm_creative_format",
        "gclid", "gclsrc", "dclid", "fbclid", "msclkid", "yclid", "twclid",
        "igshid", "mc_cid", "mc_eid", "_ga", "_gl", "ref_src", "ref_url",
        "s_cid", "vero_id", "wickedid", "oly_anon_id", "oly_enc_id",
    }
)

#: Default ports that carry no meaning when stated explicitly.
_DEFAULT_PORTS = {"http": 80, "https": 443}

#: Folds dotless ı onto i for query keying only. See `normalize_query_text`
#: for why a search key gives up this distinction and a URL key never does.
_DOTLESS_I_FOLD = str.maketrans({"ı": "i"})


def normalize_url(url: str) -> str:
    """Return a canonical form of `url` for cache keying.

    Applied: lowercase scheme and host, drop the default port, drop the
    fragment, drop tracking parameters, sort the remaining query parameters,
    and collapse a bare trailing slash on the root path.

    Deliberately *not* applied: any change to the path's case or structure.
    """
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()

    if not host:
        # Nothing safe to canonicalize; key on the raw string instead of
        # guessing at its structure.
        return url.strip()

    authority = host
    if parts.port is not None and parts.port != _DEFAULT_PORTS.get(scheme):
        authority = f"{host}:{parts.port}"

    path = parts.path
    if path in ("", "/"):
        path = "/"
    elif path.endswith("/"):
        # A trailing slash on a non-root path is treated as the same resource;
        # servers overwhelmingly serve both identically.
        path = path.rstrip("/")

    query = _normalize_query(parts.query)

    # The fragment never reaches the server, so it cannot change the response.
    return urlunsplit((scheme, authority, path, query, ""))


def _normalize_query(query: str) -> str:
    """Drop tracking parameters and put the rest in a stable order."""
    if not query:
        return ""

    pairs = [
        (key, value)
        for key, value in parse_qsl(query, keep_blank_values=True)
        if key.lower() not in TRACKING_PARAMS
    ]
    return urlencode(sorted(pairs))


def url_fingerprint(url: str, *, method: str = "GET") -> str:
    """Return the cache key for fetching `url`."""
    payload = f"{method.upper()}\x00{normalize_url(url)}"
    return sha256(payload.encode("utf-8")).hexdigest()


def normalize_query_text(query: str) -> str:
    """Return a canonical form of a search query.

    Search engines ignore case, surrounding whitespace and word order far more
    than they ignore the words themselves, so two searches differing only in
    those respects would return near-identical results at full cost.

    Casing is the awkward part, because a query is routinely mixed-language:
    ``ERKAN ŞAHİN GITHUB`` wants Turkish rules for the name (so 'İ' becomes
    'i', not 'i' plus a combining dot) and invariant rules for the borrowed
    word (so 'GITHUB' becomes 'github', not 'gıthub'). Neither rule alone is
    right, so both dotted and dotless i are folded to a single form. It loses
    a distinction Turkish makes, which is acceptable here: the consequence is
    at worst a shared cache entry between two spellings of the same search,
    never a wrong page served for a URL.
    """
    normalized = unicodedata.normalize("NFC", query)
    folded = turkish_lower(normalized).translate(_DOTLESS_I_FOLD)
    return " ".join(sorted(folded.split()))


def search_fingerprint(
    query: str,
    *,
    provider: str = "",
    limit: int | None = None,
    extra: dict[str, str] | None = None,
) -> str:
    """Return the cache key for a search request.

    The provider is part of the key: the same query put to two engines is two
    different observations, and conflating them would let one provider's
    results be attributed to another.
    """
    parts = [
        provider.strip().lower(),
        normalize_query_text(query),
        str(limit) if limit is not None else "",
    ]
    if extra:
        parts.extend(f"{k.lower()}={v}" for k, v in sorted(extra.items()))

    return sha256("\x00".join(parts).encode("utf-8")).hexdigest()
