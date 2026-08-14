"""Reading a public web page without trusting it.

A fetched page is hostile input. It is written by whoever controls the site,
it arrives malformed as often as not, and in this system it may later be shown
to a language model — so everything extracted here is treated as data, never as
instruction, and every extraction is bounded.

Built on the standard library's `html.parser` rather than a third-party
library. The needs here are narrow — title, meta tags, canonical and profile
links, JSON-LD — and a pure-Python parser keeps the dependency surface small
and avoids the entity- and bomb-expansion behaviour that C parsers have
historically had to be configured out of.

Every limit in this module exists because a page can be adversarial:

* A page may declare ten thousand meta tags. Only the first `MAX_META_TAGS`
  are kept.
* A page may contain a megabyte of anchors. Links are capped and deduplicated.
* A JSON-LD block may nest arbitrarily deep. Depth and size are both bounded.
* Any single value may be enormous. Values are truncated, not stored whole.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

#: Ceilings on what one page may contribute. A page is not trusted to be
#: reasonable, so the parser stops collecting rather than growing without end.
MAX_META_TAGS = 200
MAX_LINKS = 500
MAX_VALUE_LENGTH = 2_000
MAX_TITLE_LENGTH = 500
MAX_JSONLD_BYTES = 100_000
MAX_JSONLD_DEPTH = 12
MAX_JSONLD_BLOCKS = 10

#: Meta names carrying identity or authorship signal. Names not on this list
#: are still recorded, but these are the ones the collector acts on.
IDENTITY_META_NAMES = frozenset(
    {
        "author",
        "article:author",
        "profile:username",
        "profile:first_name",
        "profile:last_name",
        "twitter:creator",
        "twitter:site",
        "og:title",
        "og:site_name",
        "og:url",
        "og:description",
        "description",
        "keywords",
        "generator",
    }
)

#: Link relations worth following or recording. `me` is the interesting one:
#: it is how a site declares "this other profile is also me", which is a
#: first-party ownership claim rather than a third-party assertion.
IDENTITY_LINK_RELS = frozenset({"me", "canonical", "author", "publisher", "alternate"})

#: Schemes that may appear in an extracted link. Anything else is not a public
#: web resource and must never reach the fetcher.
_FETCHABLE_SCHEMES = frozenset({"http", "https"})

#: Collapses runs of whitespace, including the newlines that make injected
#: text look like separate instructions.
_WHITESPACE = re.compile(r"\s+")


def clean_text(value: str, *, limit: int = MAX_VALUE_LENGTH) -> str:
    """Return `value` as a single bounded line of text.

    Whitespace is collapsed rather than preserved. Beyond tidiness this
    removes the line structure that makes injected content read like a new
    instruction block when the text later reaches a model.
    """
    collapsed = _WHITESPACE.sub(" ", value).strip()
    return collapsed[:limit]


@dataclass(frozen=True, slots=True)
class PageLink:
    """One link found on a page."""

    url: str
    rel: str = ""
    text: str = ""

    @property
    def is_identity_claim(self) -> bool:
        """Whether the site itself claims this link is the same person.

        ``rel="me"`` is the web's standard first-party identity claim. It is
        materially stronger than an ordinary outbound link, which asserts
        nothing about who owns the target.
        """
        return "me" in self.rel.split()


@dataclass(slots=True)
class ParsedPage:
    """What could be read off one public page."""

    url: str
    title: str = ""
    meta: dict[str, str] = field(default_factory=dict)
    links: list[PageLink] = field(default_factory=list)
    json_ld: list[dict[str, object]] = field(default_factory=list)
    #: Set when a limit was reached, so a truncated read is never mistaken for
    #: a complete one.
    truncated: list[str] = field(default_factory=list)

    @property
    def identity_links(self) -> list[PageLink]:
        """Links where the site claims the target is the same person."""
        return [link for link in self.links if link.is_identity_claim]

    @property
    def canonical_url(self) -> str | None:
        """The page's own canonical URL, if it declares one."""
        for link in self.links:
            if "canonical" in link.rel.split():
                return link.url
        return None

    def meta_value(self, *names: str) -> str | None:
        """Return the first present meta value among `names`."""
        for name in names:
            value = self.meta.get(name)
            if value:
                return value
        return None


class _PageParser(HTMLParser):
    """Collects the handful of elements this platform cares about.

    `convert_charrefs=True` is left on so entity-encoded text arrives decoded;
    the size caps below are what bound expansion, not entity handling.
    """

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self.meta: dict[str, str] = {}
        self.links: list[PageLink] = []
        self.json_ld_blocks: list[str] = []
        self.truncated: set[str] = set()

        self._in_title = False
        self._title_parts: list[str] = []
        self._in_jsonld = False
        self._jsonld_parts: list[str] = []
        self._jsonld_size = 0
        self._anchor_rel = ""
        self._anchor_href = ""
        self._anchor_text: list[str] = []
        self._seen_links: set[str] = set()

    # -- element handling ------------------------------------------------

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name.lower(): (value or "") for name, value in attrs}

        if tag == "title":
            # A page may carry several <title> elements, in <head> and inside
            # inline SVG. The first is the document's own; later ones must not
            # be appended to it, or the title becomes a concatenation.
            if not self.title:
                self._in_title = True
                self._title_parts = []
        elif tag == "meta":
            self._handle_meta(attributes)
        elif tag == "link":
            self._handle_link(attributes)
        elif tag == "a":
            self._anchor_rel = attributes.get("rel", "")
            self._anchor_href = attributes.get("href", "")
            self._anchor_text = []
        elif tag == "script" and self._is_jsonld(attributes):
            self._in_jsonld = True
            self._jsonld_parts = []
            self._jsonld_size = 0

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self._in_title:
            self._in_title = False
            self.title = clean_text("".join(self._title_parts), limit=MAX_TITLE_LENGTH)
        elif tag == "a" and self._anchor_href:
            self._record_link(
                self._anchor_href,
                rel=self._anchor_rel,
                text="".join(self._anchor_text),
            )
            self._anchor_href = ""
            self._anchor_rel = ""
            self._anchor_text = []
        elif tag == "script" and self._in_jsonld:
            self._in_jsonld = False
            if len(self.json_ld_blocks) < MAX_JSONLD_BLOCKS:
                self.json_ld_blocks.append("".join(self._jsonld_parts))
            else:
                self.truncated.add("json_ld")
            self._jsonld_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        elif self._in_jsonld:
            # Bounded while accumulating: a script block is attacker-sized.
            remaining = MAX_JSONLD_BYTES - self._jsonld_size
            if remaining <= 0:
                self.truncated.add("json_ld")
                return
            chunk = data[:remaining]
            self._jsonld_parts.append(chunk)
            self._jsonld_size += len(chunk)
        elif self._anchor_href and len(self._anchor_text) < 20:
            self._anchor_text.append(data)

    # -- collection ------------------------------------------------------

    def _handle_meta(self, attributes: dict[str, str]) -> None:
        """Record a meta tag under whichever naming attribute it uses."""
        if len(self.meta) >= MAX_META_TAGS:
            self.truncated.add("meta")
            return

        # Sites use `name`, `property` (Open Graph) and `itemprop` (microdata)
        # interchangeably for the same information.
        key = (
            attributes.get("name")
            or attributes.get("property")
            or attributes.get("itemprop")
            or ""
        ).strip().lower()
        content = attributes.get("content", "")

        if key and content:
            self.meta.setdefault(key, clean_text(content))

    def _handle_link(self, attributes: dict[str, str]) -> None:
        """Record a <link> element carrying a relation we care about."""
        rel = attributes.get("rel", "").strip().lower()
        href = attributes.get("href", "")
        if not href or not rel:
            return
        if not (set(rel.split()) & IDENTITY_LINK_RELS):
            return
        self._record_link(href, rel=rel, text="")

    def _record_link(self, href: str, *, rel: str, text: str) -> None:
        """Resolve, validate and store one link."""
        if len(self.links) >= MAX_LINKS:
            self.truncated.add("links")
            return

        resolved = resolve_link(self.base_url, href)
        if resolved is None:
            return

        key = f"{resolved}\x00{rel.strip().lower()}"
        if key in self._seen_links:
            return
        self._seen_links.add(key)

        self.links.append(
            PageLink(
                url=resolved,
                rel=rel.strip().lower(),
                text=clean_text(text, limit=200),
            )
        )

    @staticmethod
    def _is_jsonld(attributes: dict[str, str]) -> bool:
        return attributes.get("type", "").strip().lower() == "application/ld+json"


def resolve_link(base_url: str, href: str) -> str | None:
    """Resolve `href` against `base_url`, or return None if it is not fetchable.

    Refusing here rather than at fetch time keeps `javascript:`, `data:`,
    `mailto:` and `file:` URLs out of the evidence pipeline entirely, instead
    of relying on a later layer to notice.
    """
    candidate = href.strip()
    if not candidate or candidate.startswith("#"):
        return None

    try:
        resolved = urljoin(base_url, candidate)
        parts = urlsplit(resolved)
    except ValueError:
        return None

    if parts.scheme.lower() not in _FETCHABLE_SCHEMES or not parts.hostname:
        return None

    # Credentials in a URL are a phishing pattern and would also be stored as
    # evidence; drop the authority's user-info portion.
    netloc = parts.netloc.rsplit("@", 1)[-1]
    rebuilt = parts._replace(netloc=netloc, fragment="")
    return rebuilt.geturl()[:MAX_VALUE_LENGTH]


def parse_page(html: str, *, url: str) -> ParsedPage:
    """Extract identity-relevant structure from one page's HTML.

    Never raises on malformed input: a page that cannot be parsed yields
    whatever was read before the failure, because a broken page is a normal
    occurrence rather than an error condition.
    """
    parser = _PageParser(base_url=url)
    try:
        parser.feed(html)
        parser.close()
    except (AssertionError, ValueError):
        # html.parser raises on a few malformed constructs. Whatever was
        # collected up to that point is still usable evidence.
        parser.truncated.add("html")

    page = ParsedPage(
        url=url,
        title=parser.title,
        meta=dict(parser.meta),
        links=list(parser.links),
        truncated=sorted(parser.truncated),
    )

    for block in parser.json_ld_blocks:
        parsed = _parse_json_ld(block)
        if parsed is not None:
            page.json_ld.append(parsed)

    return page


def _parse_json_ld(block: str) -> dict[str, object] | None:
    """Parse one JSON-LD block, refusing anything unreasonably nested.

    Depth is bounded because deeply nested JSON is a cheap way to exhaust the
    stack of anything that walks the result later.
    """
    text = block.strip()
    if not text or len(text) > MAX_JSONLD_BYTES:
        return None

    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None

    if not isinstance(data, dict):
        # A list of entities is valid JSON-LD; keep it under a stable key
        # rather than discarding it.
        if isinstance(data, list):
            data = {"@graph": data}
        else:
            return None

    if _depth_of(data) > MAX_JSONLD_DEPTH:
        return None

    return data


def _depth_of(value: object, current: int = 0) -> int:
    """Return the nesting depth of a decoded JSON value.

    Stops as soon as the limit is passed so a hostile document costs a bounded
    walk rather than a full traversal.
    """
    if current > MAX_JSONLD_DEPTH:
        return current

    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, list):
        children = value  # type: ignore[assignment]
    else:
        return current

    deepest = current
    for child in children:
        deepest = max(deepest, _depth_of(child, current + 1))
        if deepest > MAX_JSONLD_DEPTH:
            return deepest
    return deepest
