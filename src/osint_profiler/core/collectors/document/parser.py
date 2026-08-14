"""Reading a public document without letting it read you.

A fetched document is the most hostile input this platform handles. Unlike a
web page it is a container format with its own parser, its own compression, and
in the case of PDF its own embedded scripting and external-reference machinery.
Everything here is written on the assumption that the file was built to cause
trouble.

The concrete threats and what answers them:

* **Decompression bombs.** A few hundred kilobytes of PDF can expand into
  gigabytes. Pages are read one at a time and extraction stops the moment the
  accumulated text passes a limit, rather than decompressing first and
  measuring after.
* **Page-count exhaustion.** A document declaring a hundred thousand pages
  costs a bounded number of them here.
* **Parser pathology.** Any exception from the PDF layer is contained. A file
  that crashes the parser reduces what is known; it does not end the run.
* **Embedded references.** Nothing in a document is ever fetched. Links,
  external streams and remote resources are read as text and never followed —
  that is what would turn a document into an SSRF vector.
* **Prompt injection.** Document text reaches a model later. It is flattened
  and bounded so it arrives as one block of data, not as a set of lines that
  could read like instructions.

Metadata is the reason PDFs are worth this trouble. `/Author`, `/Creator` and
`/Producer` routinely carry a real name and the software someone used, neither
of which the document's visible content mentions.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from osint_profiler.core.collectors.web.parser import clean_text

#: Largest document this platform will parse. The HTTP client caps the fetch
#: too; this is the parser refusing to be handed something absurd from any
#: other route.
MAX_DOCUMENT_BYTES = 20_000_000

#: Pages read from one PDF. Beyond this the document is a book, and the
#: intelligence value per page has long since flattened.
MAX_PAGES = 50

#: Total extracted text kept per document. This is the decompression-bomb
#: ceiling: extraction stops the moment it is passed.
MAX_TEXT_BYTES = 500_000

#: Text kept from any single field or row.
MAX_FIELD_LENGTH = 2_000

#: Rows read from a delimited file.
MAX_CSV_ROWS = 200

#: How deep a JSON document may nest before it is refused.
MAX_JSON_DEPTH = 20


class DocumentKind(StrEnum):
    """Document formats this collector can read."""

    PDF = "pdf"
    TEXT = "text"
    MARKDOWN = "markdown"
    CSV = "csv"
    JSON = "json"
    UNSUPPORTED = "unsupported"


class DocumentError(RuntimeError):
    """Raised when a document cannot be read."""


class DocumentTooLargeError(DocumentError):
    """Raised when a document exceeds a size limit."""


#: Content types mapped to how they are read. Deliberately an allow-list: a
#: format nobody chose to support is not guessed at.
_CONTENT_TYPES: dict[str, DocumentKind] = {
    "application/pdf": DocumentKind.PDF,
    "application/x-pdf": DocumentKind.PDF,
    "text/plain": DocumentKind.TEXT,
    "text/markdown": DocumentKind.MARKDOWN,
    "text/csv": DocumentKind.CSV,
    "text/tab-separated-values": DocumentKind.CSV,
    "application/json": DocumentKind.JSON,
    "application/ld+json": DocumentKind.JSON,
}

#: Extensions used only when the server declares nothing usable.
_EXTENSIONS: dict[str, DocumentKind] = {
    ".pdf": DocumentKind.PDF,
    ".txt": DocumentKind.TEXT,
    ".md": DocumentKind.MARKDOWN,
    ".markdown": DocumentKind.MARKDOWN,
    ".csv": DocumentKind.CSV,
    ".tsv": DocumentKind.CSV,
    ".json": DocumentKind.JSON,
}

#: File signatures. Checked against the declared type because a server saying
#: "text/plain" over PDF bytes is either misconfigured or trying something.
_MAGIC: tuple[tuple[bytes, DocumentKind], ...] = (
    (b"%PDF-", DocumentKind.PDF),
)


@dataclass(slots=True)
class DocumentMetadata:
    """What a document says about its own origin.

    The intelligence here is often better than the visible content: authoring
    tools stamp the account name of whoever pressed Save.
    """

    title: str = ""
    author: str = ""
    subject: str = ""
    creator: str = ""
    producer: str = ""
    keywords: str = ""
    created_at: datetime | None = None
    modified_at: datetime | None = None

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.title,
                self.author,
                self.subject,
                self.creator,
                self.producer,
                self.keywords,
                self.created_at,
                self.modified_at,
            )
        )


@dataclass(slots=True)
class ParsedDocument:
    """What could be read out of one document."""

    url: str
    kind: DocumentKind
    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    text: str = ""
    page_count: int = 0
    pages_read: int = 0
    byte_size: int = 0
    #: Set when a limit was reached, so a partial read is never mistaken for
    #: a complete one.
    truncated: list[str] = field(default_factory=list)
    #: Non-fatal problems worth reporting alongside the result.
    warnings: list[str] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return not self.truncated


def detect_kind(
    *, content_type: str = "", url: str = "", content: bytes = b""
) -> DocumentKind:
    """Decide how to read a document.

    The file's own signature wins over the server's declaration. A server can
    be wrong or lying about a type; the bytes cannot.
    """
    for signature, kind in _MAGIC:
        if content.startswith(signature):
            return kind

    declared = content_type.split(";", 1)[0].strip().lower()
    if declared in _CONTENT_TYPES:
        return _CONTENT_TYPES[declared]

    # The extension is a last resort, used only when the server declared
    # nothing at all. A server that named a type we do not support has given
    # a real answer, and letting a `.pdf` in the path override it would mean
    # feeding arbitrary bytes to the PDF parser on the strength of a filename.
    if declared:
        return DocumentKind.UNSUPPORTED

    path = url.split("?", 1)[0].split("#", 1)[0].lower()
    for extension, kind in _EXTENSIONS.items():
        if path.endswith(extension):
            return kind

    return DocumentKind.UNSUPPORTED


def parse_document(
    content: bytes, *, url: str, content_type: str = ""
) -> ParsedDocument:
    """Read a document, never raising on a malformed or hostile file.

    Raises only when the input is refused outright — too large, or a format
    that is not supported. Everything else degrades into a partial result with
    the reason recorded.
    """
    if len(content) > MAX_DOCUMENT_BYTES:
        raise DocumentTooLargeError(
            f"Document is {len(content)} bytes, over the "
            f"{MAX_DOCUMENT_BYTES} byte limit"
        )

    kind = detect_kind(content_type=content_type, url=url, content=content)
    if kind is DocumentKind.UNSUPPORTED:
        raise DocumentError(
            f"Unsupported document type for {url!r} (declared {content_type!r})"
        )

    document = ParsedDocument(url=url, kind=kind, byte_size=len(content))

    if kind is DocumentKind.PDF:
        _read_pdf(content, document)
    elif kind is DocumentKind.CSV:
        _read_csv(content, document)
    elif kind is DocumentKind.JSON:
        _read_json(content, document)
    else:
        _read_text(content, document)

    return document


def _read_pdf(content: bytes, document: ParsedDocument) -> None:
    """Read a PDF's metadata and a bounded amount of its text.

    Everything the PDF layer can raise is contained: a file crafted to break a
    parser costs this document and nothing else. `strict=False` is deliberate
    — most real-world PDFs violate the specification somewhere, and refusing
    them would discard ordinary documents.
    """
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError:  # pragma: no cover - dependency is declared
        document.warnings.append("PDF support is unavailable; pypdf is not installed")
        return

    try:
        reader = PdfReader(io.BytesIO(content), strict=False)
    except (PdfReadError, ValueError, OSError, RecursionError) as exc:
        document.warnings.append(f"PDF could not be opened: {type(exc).__name__}")
        return
    except Exception as exc:  # a hostile file must not end the run
        document.warnings.append(f"PDF could not be opened: {type(exc).__name__}: {exc}")
        return

    if getattr(reader, "is_encrypted", False):
        # An encrypted document is one the publisher chose to protect. It is
        # recorded as such; no attempt is made to open it.
        document.warnings.append("PDF is encrypted; contents not read")
        return

    _read_pdf_metadata(reader, document)
    _read_pdf_text(reader, document)


def _read_pdf_metadata(reader: object, document: ParsedDocument) -> None:
    """Extract the document information dictionary."""
    try:
        info = reader.metadata  # type: ignore[attr-defined]
    except Exception:  # metadata is optional and frequently malformed
        document.warnings.append("PDF metadata could not be read")
        return

    if not info:
        return

    def value(key: str) -> str:
        try:
            return _text(info.get(key))
        except Exception:
            return ""

    document.metadata = DocumentMetadata(
        title=value("/Title"),
        author=value("/Author"),
        subject=value("/Subject"),
        creator=value("/Creator"),
        producer=value("/Producer"),
        keywords=value("/Keywords"),
        created_at=_pdf_date(value("/CreationDate")),
        modified_at=_pdf_date(value("/ModDate")),
    )


def _read_pdf_text(reader: object, document: ParsedDocument) -> None:
    """Extract text page by page, stopping at the first limit reached.

    Page-at-a-time is the decompression-bomb defence: a page that expands
    beyond the budget stops extraction rather than being decompressed in full
    alongside every other page first.
    """
    try:
        pages = reader.pages  # type: ignore[attr-defined]
        document.page_count = len(pages)
    except Exception as exc:
        document.warnings.append(f"PDF page list unreadable: {type(exc).__name__}")
        return

    if document.page_count > MAX_PAGES:
        document.truncated.append("pages")

    collected: list[str] = []
    total = 0

    for index in range(min(document.page_count, MAX_PAGES)):
        try:
            extracted = pages[index].extract_text() or ""
        except Exception:
            # One unreadable page among fifty is not a failed document.
            document.warnings.append(f"page {index + 1} could not be extracted")
            continue

        document.pages_read += 1
        chunk = clean_text(extracted, limit=MAX_TEXT_BYTES)
        remaining = MAX_TEXT_BYTES - total
        if remaining <= 0:
            document.truncated.append("text")
            break

        collected.append(chunk[:remaining])
        total += min(len(chunk), remaining)

    document.text = clean_text(" ".join(collected), limit=MAX_TEXT_BYTES)
    if total >= MAX_TEXT_BYTES and "text" not in document.truncated:
        document.truncated.append("text")


def _read_text(content: bytes, document: ParsedDocument) -> None:
    """Read a plain-text or markdown document."""
    decoded = content[:MAX_TEXT_BYTES].decode("utf-8", errors="replace")
    document.text = clean_text(decoded, limit=MAX_TEXT_BYTES)
    if len(content) > MAX_TEXT_BYTES:
        document.truncated.append("text")


def _read_csv(content: bytes, document: ParsedDocument) -> None:
    """Read a bounded number of rows from a delimited file."""
    decoded = content[:MAX_TEXT_BYTES].decode("utf-8", errors="replace")
    if len(content) > MAX_TEXT_BYTES:
        document.truncated.append("text")

    try:
        reader = csv.reader(io.StringIO(decoded))
        rows = []
        for index, row in enumerate(reader):
            if index >= MAX_CSV_ROWS:
                document.truncated.append("rows")
                break
            rows.append(" ".join(_text(cell) for cell in row))
    except (csv.Error, ValueError) as exc:
        document.warnings.append(f"delimited file could not be read: {exc}")
        return

    document.text = clean_text(" ".join(rows), limit=MAX_TEXT_BYTES)


def _read_json(content: bytes, document: ParsedDocument) -> None:
    """Read a JSON document, refusing anything unreasonably nested."""
    if len(content) > MAX_TEXT_BYTES:
        document.truncated.append("text")

    try:
        data = json.loads(content[:MAX_TEXT_BYTES].decode("utf-8", errors="replace"))
    except (ValueError, RecursionError) as exc:
        document.warnings.append(f"JSON could not be parsed: {type(exc).__name__}")
        return

    if _depth_of(data) > MAX_JSON_DEPTH:
        document.warnings.append("JSON nesting exceeded the depth limit")
        return

    document.text = clean_text(
        json.dumps(data, ensure_ascii=False), limit=MAX_TEXT_BYTES
    )


def _depth_of(value: object, current: int = 0) -> int:
    """Return the nesting depth of a decoded JSON value, stopping at the cap."""
    if current > MAX_JSON_DEPTH:
        return current

    children: list[object]
    if isinstance(value, dict):
        children = list(value.values())
    elif isinstance(value, list):
        children = list(value)
    else:
        return current

    deepest = current
    for child in children:
        deepest = max(deepest, _depth_of(child, current + 1))
        if deepest > MAX_JSON_DEPTH:
            return deepest
    return deepest


def _text(value: object, *, limit: int = MAX_FIELD_LENGTH) -> str:
    """Return `value` as bounded single-line text."""
    if value is None:
        return ""
    try:
        rendered = value if isinstance(value, str) else str(value)
    except Exception:
        return ""
    return clean_text(rendered, limit=limit)


def _pdf_date(value: str) -> datetime | None:
    """Parse a PDF date string.

    PDF dates look like ``D:20240315103000+03'00'``, with almost every part
    optional. Only the date and time are taken; a malformed value yields None
    rather than a guess.
    """
    if not value:
        return None

    raw = value.strip()
    if raw.startswith("D:"):
        raw = raw[2:]

    digits = ""
    for char in raw:
        if char.isdigit():
            digits += char
        else:
            break

    if len(digits) < 8:
        return None

    padded = digits[:14].ljust(14, "0")
    try:
        parsed = datetime.strptime(padded, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return None

    # A creation date in the future is not usable provenance.
    return None if parsed > datetime.now(UTC) else parsed
