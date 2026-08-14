"""The seam where text recognition plugs in.

Phase 32 defines this interface and ships no engine behind it. That is the
point: OCR is the one part of visual intelligence with a real choice to make,
and the choice belongs to whoever runs the platform.

* A **local** engine (Tesseract, PaddleOCR, an ONNX model) keeps a target's
  photographs on the operator's machine, which is what STRICT LOCAL means.
* A **cloud vision API** reads harder images and sends someone's photograph to
  a third party to do it.

Neither is right for everyone, so the platform picks neither. What it does
provide is the shape both must fit, and one honest implementation of nothing —
`NullOcrEngine`, which reports that no engine is configured. An unconfigured
platform therefore produces "no OCR engine available", never a silent empty
result that reads like an image with no text in it.

Two rules bind every engine behind this interface, and they are why the return
type is what it is rather than a plain string:

**Recognized text is untrusted input.** A banner in a photograph is a string
an attacker chose. When it reaches a model later it must arrive as data, and
the text here is already cleaned and bounded so it cannot carry the line
structure that makes injected content read like instructions.

**Recognition is a claim with a confidence.** OCR misreads. `1` and `l`,
`0` and `O`, and any handwriting at all. A block carries what the engine
believed and how sure it was, so a layer above can weigh a crisp headline
differently from a blurred sign in the background.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from osint_profiler.core.collectors.web.parser import clean_text

#: Longest single recognized block kept.
MAX_BLOCK_LENGTH = 1_000

#: Blocks kept from one image. A photograph of a page would otherwise arrive
#: as hundreds of fragments, which is a document, not visual intelligence.
MAX_BLOCKS = 100

#: Below this the engine is guessing, and a guess in evidence is worse than a
#: gap in it.
MIN_USABLE_CONFIDENCE = 0.35


class OcrError(RuntimeError):
    """Raised when text recognition fails."""


class OcrUnavailableError(OcrError):
    """Raised when no engine is configured, or one cannot be reached.

    Distinct from a failed recognition: "nobody is here to read this" and
    "I read it and found nothing" must never collapse into the same result.
    """


@dataclass(frozen=True, slots=True)
class OcrTextBlock:
    """One run of text an engine believes it recognized."""

    text: str
    confidence: float = 0.0
    #: Where it sits, as `(x, y, width, height)` in pixels, when the engine
    #: reports position. Position is what lets a later layer tell a banner
    #: across the top from a sign in the background.
    box: tuple[int, int, int, int] | None = None
    #: BCP-47 tag when the engine identifies one. Turkish matters here: an
    #: engine reading a Turkish sign in English mode mangles ı, İ, ş and ğ.
    language: str = ""

    @property
    def is_usable(self) -> bool:
        return bool(self.text) and self.confidence >= MIN_USABLE_CONFIDENCE


@dataclass(slots=True)
class OcrResult:
    """Everything one engine read from one image."""

    engine: str
    blocks: list[OcrTextBlock] = field(default_factory=list)
    #: True when an engine ran at all. False means unavailable — which is not
    #: the same as an image with no text, and is reported separately for it.
    attempted: bool = True
    error: str = ""
    truncated: list[str] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.attempted and not self.error

    @property
    def usable_blocks(self) -> list[OcrTextBlock]:
        """Blocks the engine was confident enough about to be worth reading."""
        return [block for block in self.blocks if block.is_usable]

    @property
    def text(self) -> str:
        """The usable blocks as one bounded line.

        One line, deliberately: this is what reaches a model, and collapsing
        the structure is what stops recognized text from arriving shaped like
        an instruction block.
        """
        joined = " ".join(block.text for block in self.usable_blocks)
        return clean_text(joined, limit=MAX_BLOCK_LENGTH * 4)

    @property
    def mean_confidence(self) -> float:
        usable = self.usable_blocks
        if not usable:
            return 0.0
        return round(sum(block.confidence for block in usable) / len(usable), 3)

    @classmethod
    def unavailable(cls, engine: str, reason: str) -> OcrResult:
        """A result recording that no recognition was attempted."""
        return cls(engine=engine, attempted=False, error=reason)


class OcrEngine(ABC):
    """Interface every text-recognition adapter implements."""

    #: Short stable identifier, recorded on whatever this engine's output
    #: supports so a finding can name what read it.
    name: str = "ocr"

    #: Whether this engine keeps the image on the operator's machine. False
    #: means an image leaves for a third party, which the platform must be
    #: able to warn about before it happens.
    local: bool = True

    @abstractmethod
    def available(self) -> bool:
        """Whether this engine can actually run.

        Checked before use so a missing binary or an unset key is reported as
        unavailable, rather than surfacing as an image that appeared to
        contain no text.
        """

    @abstractmethod
    def read(self, content: bytes, *, source: str) -> OcrResult:
        """Recognize text in one image.

        Implementations should return a result carrying its error rather than
        raising, except for `OcrUnavailableError` when the engine cannot run
        at all.
        """

    @staticmethod
    def clean_blocks(blocks: list[OcrTextBlock]) -> tuple[list[OcrTextBlock], list[str]]:
        """Bound and tidy an engine's raw output.

        Provided here so every adapter enforces the same limits: an engine
        that returned ten thousand fragments, or one very long line, must not
        be able to put either into evidence.
        """
        truncated: list[str] = []

        cleaned: list[OcrTextBlock] = []
        for block in blocks[:MAX_BLOCKS]:
            text = clean_text(block.text, limit=MAX_BLOCK_LENGTH)
            if not text:
                continue
            if len(block.text) > MAX_BLOCK_LENGTH and "block_text" not in truncated:
                truncated.append("block_text")
            cleaned.append(
                OcrTextBlock(
                    text=text,
                    # A confidence outside 0..1 is an engine reporting on a
                    # different scale; clamping keeps one meaning downstream.
                    confidence=min(max(block.confidence, 0.0), 1.0),
                    box=block.box,
                    language=block.language,
                )
            )

        if len(blocks) > MAX_BLOCKS:
            truncated.append("blocks")

        return cleaned, truncated


class NullOcrEngine(OcrEngine):
    """The engine that is honestly not there.

    Default for an unconfigured platform. It reports unavailability rather
    than returning an empty result, so a report can say "no OCR engine was
    configured" instead of implying the images contained no text.
    """

    name = "none"
    local = True

    def available(self) -> bool:
        return False

    def read(self, content: bytes, *, source: str) -> OcrResult:
        """Report that nothing read the image."""
        return OcrResult.unavailable(
            self.name,
            "no OCR engine is configured; install a local engine or configure "
            "a vision provider to extract text from images",
        )
