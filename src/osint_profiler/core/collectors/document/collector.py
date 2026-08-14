"""Public document intelligence.

Documents are where people are least careful. A CV lists an employment history
in order; a thesis names a department and a supervisor; a conference paper
carries an institutional affiliation and a date. And underneath all of that,
the file's own metadata frequently names the person who saved it and the
software they used — information the visible content never mentions.

Which is why the two kinds of finding are kept apart.

**Metadata is about the file.** `/Author` is whoever the authoring tool
believed was logged in. That is a strong lead and a weak fact: shared machines,
templates and institutional accounts all put someone else's name in that field.
It is recorded as what the document claims about itself.

**Text is about the subject.** Extracted text is what the document says. It is
stored bounded and flattened, and it is never treated as verified simply
because it appeared in an official-looking file.

Nothing inside a document is ever fetched. A PDF full of links is a list of
strings here — following them is what would turn a document into an SSRF
vector, and the leads a document produces are for the expansion engine to
weigh, not for this collector to chase.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.document.parser import (
    DocumentError,
    ParsedDocument,
    parse_document,
)
from osint_profiler.core.models import EvidenceType, InvestigationDepth, SeedType
from osint_profiler.core.reliability.service import SourceContext, SourceKind
from osint_profiler.core.security.http_client import HttpClientError

#: How many documents one run will read, by depth. Documents are the most
#: expensive thing this platform parses, so the counts are deliberately small.
MAX_DOCUMENTS_BY_DEPTH: dict[InvestigationDepth, int] = {
    InvestigationDepth.QUICK: 2,
    InvestigationDepth.STANDARD: 6,
    InvestigationDepth.DEEP: 20,
}

#: How much extracted text is carried into evidence, by depth. The full text
#: stays bounded by the parser; this is about how much is worth storing.
TEXT_EXCERPT_BY_DEPTH: dict[InvestigationDepth, int] = {
    InvestigationDepth.QUICK: 500,
    InvestigationDepth.STANDARD: 2_000,
    InvestigationDepth.DEEP: 5_000,
}

#: How many documents are read at once.
DEFAULT_MAX_CONCURRENCY = 2

Submit = Callable[..., None]


@dataclass(frozen=True, slots=True)
class DocumentCandidate:
    """One document to read, and how strong the claim to it is."""

    url: str
    #: True when the operator supplied it rather than it being derived.
    supplied: bool
    origin: str


@dataclass(slots=True)
class DocumentReading:
    """The outcome of reading one document."""

    candidate: DocumentCandidate
    document: ParsedDocument | None = None
    error: str = ""

    @property
    def succeeded(self) -> bool:
        return self.document is not None


@dataclass(slots=True)
class DocumentCollector(Collector):
    """Reads the public documents an investigation was pointed at."""

    name: str = "document"
    required_seed_types: frozenset[SeedType] = frozenset({SeedType.PUBLIC_DOCUMENT})

    max_concurrency: int = DEFAULT_MAX_CONCURRENCY

    async def collect(self, context: CollectorContext) -> CollectorResult:
        """Fetch and read the candidate documents."""
        result = CollectorResult(collector_name=self.name)

        if context.http is None:
            return CollectorResult.skipped(
                self.name, "no HTTP client available to fetch documents"
            )

        candidates = self._candidates(context)
        if not candidates:
            return CollectorResult.skipped(self.name, "no document seeds supplied")

        semaphore = asyncio.Semaphore(self.max_concurrency)
        readings = list(
            await asyncio.gather(
                *(self._read(context, candidate, semaphore) for candidate in candidates)
            )
        )

        for reading in readings:
            if reading.document is not None:
                self._record(context, result, reading)

        result.metadata.update(self._summarize(readings))
        return result

    def _candidates(self, context: CollectorContext) -> list[DocumentCandidate]:
        """Return the documents to read, in the order supplied."""
        limit = MAX_DOCUMENTS_BY_DEPTH.get(context.depth, 6)
        seen: set[str] = set()
        candidates: list[DocumentCandidate] = []

        for value in context.seed_values(SeedType.PUBLIC_DOCUMENT):
            url = value.strip()
            if not url or url in seen:
                continue
            seen.add(url)
            candidates.append(
                DocumentCandidate(
                    url=url, supplied=True, origin=f"document seed {url!r}"
                )
            )

        return candidates[:limit]

    async def _read(
        self,
        context: CollectorContext,
        candidate: DocumentCandidate,
        semaphore: asyncio.Semaphore,
    ) -> DocumentReading:
        """Fetch and parse one document, recording rather than raising failures."""
        reading = DocumentReading(candidate=candidate)

        async with semaphore:
            try:
                context.check_scope(candidate.url)
                response = await context.http.get(candidate.url)  # type: ignore[union-attr]
            except HttpClientError as exc:
                reading.error = f"fetch failed: {exc}"
                return reading
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                reading.error = f"{type(exc).__name__}: {exc}"
                return reading

        status = getattr(response, "status_code", None)
        if status is None or not (200 <= int(status) < 300):
            reading.error = f"unusable response status {status}"
            return reading

        content = getattr(response, "content", b"")
        if not isinstance(content, bytes):
            reading.error = "response carried no readable body"
            return reading

        try:
            reading.document = parse_document(
                content,
                url=getattr(response, "final_url", None) or candidate.url,
                content_type=self._content_type(response),
            )
        except DocumentError as exc:
            reading.error = str(exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # The parser contains its own failures; this is the backstop for
            # anything a hostile file finds that it did not.
            reading.error = f"document could not be parsed: {type(exc).__name__}: {exc}"

        return reading

    @staticmethod
    def _content_type(response: object) -> str:
        headers = getattr(response, "headers", {}) or {}
        for key, value in headers.items():
            if key.lower() == "content-type":
                return str(value)
        return ""

    # -- evidence ---------------------------------------------------------

    def _record(
        self,
        context: CollectorContext,
        result: CollectorResult,
        reading: DocumentReading,
    ) -> None:
        """Turn one document into evidence."""
        document = reading.document
        assert document is not None

        supplied = reading.candidate.supplied
        source_context = SourceContext(
            target_controlled=False,
            primary_source=True,
            attributed=bool(document.metadata.author),
            dated=document.metadata.created_at is not None,
            # A document is about whoever it is about. That it was supplied as
            # a seed makes it relevant, not confirmed to concern the target.
            identity_uncertain=not supplied,
        )
        excerpt_limit = TEXT_EXCERPT_BY_DEPTH.get(context.depth, 2_000)

        def submit(raw: str, data_type: EvidenceType, *, note: str) -> None:
            intake = context.evidence.submit(
                source_type="public_document",
                collector=self.name,
                raw_value=raw,
                normalized_value=raw,
                data_type=data_type,
                source_url=document.url,
                source_kind=SourceKind.PUBLIC_DOCUMENT,
                source_context=source_context,
                observed_at=document.metadata.created_at,
                confidence_explanation=note,
            )
            if not intake.is_duplicate:
                result.evidence.append(intake.evidence)

        submit(
            document.url,
            EvidenceType.DOCUMENT,
            note=f"public {document.kind.value} document read from {document.url}",
        )

        self._record_metadata(document, submit)
        self._record_text(document, submit, excerpt_limit)

    @staticmethod
    def _record_metadata(document: ParsedDocument, submit: Submit) -> None:
        """Record what the file says about its own authorship.

        Every one of these is phrased as a claim by the file. `/Author` is the
        account that saved it, which is a strong lead and a weak fact — shared
        machines and institutional templates put other people's names there.
        """
        metadata = document.metadata

        claims = [
            (
                metadata.author,
                "author recorded in the document's own metadata; the account that "
                "saved the file, not necessarily its subject",
            ),
            (metadata.title, "title recorded in the document's metadata"),
            (
                metadata.creator,
                "software that created the document, per its metadata",
            ),
            (
                metadata.producer,
                "software that produced the document, per its metadata",
            ),
            (metadata.subject, "subject recorded in the document's metadata"),
            (metadata.keywords, "keywords recorded in the document's metadata"),
        ]

        for value, note in claims:
            if value:
                submit(value, EvidenceType.OBSERVATION, note=note)

        if metadata.created_at:
            submit(
                f"created: {metadata.created_at.date().isoformat()}",
                EvidenceType.OBSERVATION,
                note="creation date recorded in the document's metadata",
            )

    @staticmethod
    def _record_text(
        document: ParsedDocument, submit: Submit, excerpt_limit: int
    ) -> None:
        """Record a bounded excerpt of the document's text.

        An excerpt rather than the whole document: this platform stores the
        minimum that supports a finding, and a full document body is more
        personal data retained than the intelligence justifies.
        """
        if not document.text:
            return

        excerpt = document.text[:excerpt_limit]
        note = "text extracted from the document"
        if len(document.text) > excerpt_limit or document.truncated:
            note += "; excerpt only, the document was not stored in full"

        submit(excerpt, EvidenceType.OBSERVATION, note=note)

    @staticmethod
    def _summarize(readings: list[DocumentReading]) -> dict[str, object]:
        """Report what was read, partially read, and not read at all."""
        read = [r for r in readings if r.document is not None]
        failed = [r for r in readings if r.document is None]

        return {
            "documents": [
                {
                    "url": r.candidate.url,
                    "kind": r.document.kind.value if r.document else None,
                    "pages": r.document.page_count if r.document else 0,
                    "pages_read": r.document.pages_read if r.document else 0,
                    "bytes": r.document.byte_size if r.document else 0,
                    "author": r.document.metadata.author if r.document else "",
                    "has_metadata": (
                        not r.document.metadata.is_empty if r.document else False
                    ),
                    # Kept visible: a partial read must never look complete.
                    "truncated": r.document.truncated if r.document else [],
                    "warnings": r.document.warnings if r.document else [],
                }
                for r in read
            ],
            "failures": [
                {"url": r.candidate.url, "reason": r.error} for r in failed
            ],
            "counts": {
                "read": len(read),
                "failed": len(failed),
                "with_metadata": len(
                    [r for r in read if r.document and not r.document.metadata.is_empty]
                ),
                "partial": len([r for r in read if r.document and r.document.truncated]),
            },
        }
