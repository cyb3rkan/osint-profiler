"""Turning what an image carries into leads worth weighing.

Phase 32 read an image's structure. This module decides what any of it *means*
for an investigation — and the honest answer, most of the time, is "less than
it looks like".

A clue here is never a fact about a person. It is a fact about a file, plus a
stated reason for thinking it might bear on the target. Keeping those two
apart is the whole job, because every field in an EXIF block has a plausible
innocent explanation that would make a confident finding wrong:

* **`/Artist` is whoever the software was registered to.** On a shared machine
  or a borrowed camera that is not the photographer, and the photographer is
  not the subject. A name here is a lead, never an identification.
* **A camera model identifies a device, not an owner.** Millions of people own
  an iPhone 15 Pro. What makes it intelligence is *recurrence*: the same body
  across images from three different sources is a correlation. One sighting is
  a fact about a photograph.
* **A timestamp is what a clock said.** Cameras ship with wrong clocks, keep
  local time with no zone, and get reset by battery changes. It orders events
  loosely; it does not date them precisely.
* **GPS is where the camera was, not where the subject lives.** A photo taken
  at a university is evidence of a visit. Treating it as an address is the
  inference this platform exists to refuse.
* **Editing software is a habit, not an identity.** But habits corroborate: an
  unusual toolchain repeated across sources is a weak signal that survives.

So every clue carries a `strength` and the reason behind it, and the strongest
thing any single image produces here is `MEDIUM`. Corroboration across sources
is what raises confidence, and that happens in the graph — not here.

Nothing in this module reaches the network, and nothing follows a reference
found inside an image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from osint_profiler.core.models import EvidenceType
from osint_profiler.core.visual.inspect import InspectedImage
from osint_profiler.core.visual.ocr import OcrResult

#: Coordinate precision a location clue is published at. Two decimal places is
#: roughly a kilometre — enough to say "this city", not enough to say "this
#: building". §14 asks for coarse location; this is where that is enforced.
COARSE_PRECISION_DIGITS = 2

#: Software names that say nothing about a person because everything produces
#: them. A clue nobody could act on is noise in a report.
_GENERIC_SOFTWARE = frozenset(
    {
        "",
        "picasa",
        "windows photo viewer",
        "google",
        "screenshot",
        "unknown",
    }
)

#: Camera makes that identify a phone rather than a chosen device. Kept as a
#: clue but marked weaker: owning one of these is not a distinguishing fact.
_UBIQUITOUS_MAKES = frozenset({"apple", "samsung", "xiaomi", "huawei", "google"})


class ClueKind(StrEnum):
    """What an image clue is about."""

    DEVICE = "device"
    SOFTWARE = "software"
    ATTRIBUTION = "attribution"
    CAPTURE_TIME = "capture_time"
    LOCATION = "location"
    TEXT = "text"
    #: The file itself, as an object that can recur elsewhere.
    FILE_IDENTITY = "file_identity"


class ClueStrength(StrEnum):
    """How much weight one clue can carry on its own.

    Deliberately coarse. A numeric score here would imply a precision the
    underlying signal does not have, and would invite averaging clues that
    should never have been averaged.
    """

    #: Worth recording, would not support a finding alone.
    WEAK = "weak"
    #: Supports a finding when something else agrees.
    MEDIUM = "medium"


@dataclass(frozen=True, slots=True)
class ImageClue:
    """One lead an image produced, and why it is only a lead.

    `reason` is not decoration. It is what a reviewer reads when they ask why
    a graph edge exists, and what stops a clue from hardening into a fact as
    it moves through the system.
    """

    kind: ClueKind
    value: str
    strength: ClueStrength
    reason: str
    #: When the clue carries its own time — a capture timestamp — rather than
    #: being about the image generally.
    observed_at: datetime | None = None
    #: What this clue would let an investigation ask next. Read by the
    #: expansion engine; empty when a clue is terminal.
    suggests: tuple[str, ...] = ()

    @property
    def is_actionable(self) -> bool:
        """Whether this clue points anywhere an investigation could go."""
        return bool(self.suggests)


@dataclass(slots=True)
class VisualFindings:
    """Everything one image yielded, including what could not be read."""

    source: str
    content_hash: str
    clues: list[ImageClue] = field(default_factory=list)
    #: Recorded so a report can distinguish an image nobody read from one that
    #: genuinely carried no text. They look identical in a result that does
    #: not separate them, and only one of them is a gap worth closing.
    unread: list[str] = field(default_factory=list)

    def of_kind(self, kind: ClueKind) -> list[ImageClue]:
        return [clue for clue in self.clues if clue.kind is kind]

    @property
    def has_location(self) -> bool:
        return any(clue.kind is ClueKind.LOCATION for clue in self.clues)

    @property
    def actionable(self) -> list[ImageClue]:
        return [clue for clue in self.clues if clue.is_actionable]


def extract_clues(
    image: InspectedImage, *, ocr: OcrResult | None = None
) -> VisualFindings:
    """Read one inspected image for what it suggests about an investigation.

    `ocr` is optional and frequently absent: no engine ships with this
    platform. Its absence is recorded as an unread channel rather than
    producing no text clues, because "nobody read this image" and "this image
    had no text" are different findings and only the first is a gap.
    """
    findings = VisualFindings(source=image.source, content_hash=image.content_hash)

    _file_identity(image, findings)
    _device(image, findings)
    _software(image, findings)
    _attribution(image, findings)
    _capture_time(image, findings)
    _location(image, findings)
    _text(ocr, findings)

    return findings


def _file_identity(image: InspectedImage, findings: VisualFindings) -> None:
    """Record the hashes that let this image be recognized elsewhere.

    The content hash finds the same file; the perceptual hash finds the same
    photograph after a platform re-encoded it. The second is the one that
    matters in OSINT, and its absence is worth stating.
    """
    findings.clues.append(
        ImageClue(
            kind=ClueKind.FILE_IDENTITY,
            value=image.content_hash,
            strength=ClueStrength.MEDIUM,
            reason="SHA-256 of the file; identifies this exact file if it appears again",
        )
    )

    if image.perceptual_hash:
        findings.clues.append(
            ImageClue(
                kind=ClueKind.FILE_IDENTITY,
                value=image.perceptual_hash,
                strength=ClueStrength.MEDIUM,
                reason=(
                    "perceptual hash; recognizes the same photograph after "
                    "resizing or re-encoding, which is how one image appears "
                    "across several platforms"
                ),
                suggests=("compare against images already in the graph",),
            )
        )
    else:
        findings.unread.append(
            "perceptual hash unavailable for this format; the same photograph "
            "re-encoded elsewhere would not be recognized"
        )


def _device(image: InspectedImage, findings: VisualFindings) -> None:
    """Record the camera, weighted by how distinguishing it is."""
    camera = image.metadata.camera
    if not camera:
        return

    make = image.metadata.make.strip().lower()
    ubiquitous = any(common in make for common in _UBIQUITOUS_MAKES)

    findings.clues.append(
        ImageClue(
            kind=ClueKind.DEVICE,
            value=camera,
            strength=ClueStrength.WEAK if ubiquitous else ClueStrength.MEDIUM,
            reason=(
                "device recorded in the image's own metadata; identifies a "
                "model, not an owner"
                + (
                    ". This model is extremely common, so it distinguishes "
                    "almost nobody on its own"
                    if ubiquitous
                    else ". Recurrence across independent sources is what "
                    "would make this a correlation"
                )
            ),
            suggests=("look for the same device across other images",),
        )
    )


def _software(image: InspectedImage, findings: VisualFindings) -> None:
    """Record the editing toolchain, when it is specific enough to matter."""
    software = image.metadata.software.strip()
    if not software or software.lower() in _GENERIC_SOFTWARE:
        return

    findings.clues.append(
        ImageClue(
            kind=ClueKind.SOFTWARE,
            value=software,
            strength=ClueStrength.WEAK,
            reason=(
                "software that last wrote the file, per its metadata; a habit "
                "rather than an identity, but an unusual toolchain repeated "
                "across sources is a weak corroborating signal"
            ),
            suggests=("look for the same toolchain across other images",),
        )
    )


def _attribution(image: InspectedImage, findings: VisualFindings) -> None:
    """Record names the file claims, at arm's length.

    The most tempting field in EXIF and the easiest to over-read. `/Artist` is
    whoever the authoring software was registered to — on a shared machine or
    a borrowed camera, someone other than the photographer, who is in turn
    someone other than the subject.
    """
    metadata = image.metadata

    for value, field_name in ((metadata.artist, "artist"), (metadata.copyright, "copyright")):
        if not value:
            continue
        findings.clues.append(
            ImageClue(
                kind=ClueKind.ATTRIBUTION,
                value=value,
                strength=ClueStrength.MEDIUM,
                reason=(
                    f"{field_name} recorded in the image's own metadata; names "
                    "whoever the authoring software was registered to, who is "
                    "not necessarily the photographer and not necessarily the "
                    "subject of the photograph"
                ),
                suggests=("check this name against identities already resolved",),
            )
        )


def _capture_time(image: InspectedImage, findings: VisualFindings) -> None:
    """Record when the camera believed the photo was taken."""
    taken = image.metadata.taken_at
    if taken is None:
        return

    findings.clues.append(
        ImageClue(
            kind=ClueKind.CAPTURE_TIME,
            value=taken.isoformat(),
            strength=ClueStrength.MEDIUM,
            reason=(
                "capture time from the image's own metadata. EXIF timestamps "
                "carry no timezone and cameras keep wrong clocks, so this "
                "orders events loosely rather than dating them precisely"
            ),
            observed_at=taken,
            suggests=("place this image on the investigation timeline",),
        )
    )


def _location(image: InspectedImage, findings: VisualFindings) -> None:
    """Record where the camera was, coarsened, and never as an address.

    Coarsening happens here rather than at the reader: `inspect` preserves
    what the file carried so this layer knows what it started from, and this
    layer publishes only what §14 permits.
    """
    gps = image.metadata.gps
    if gps is None:
        return

    latitude, longitude = gps.rounded(COARSE_PRECISION_DIGITS)

    reason = (
        "coordinates recorded by the camera, published coarsened to roughly a "
        "kilometre. This is where the camera was when the photograph was "
        "taken — a place the subject visited, not a place they live"
    )
    if gps.is_precise:
        reason += (
            f". The file itself carried {gps.precision_digits} decimal places, "
            "enough to identify a building; that precision is deliberately not "
            "published here"
        )

    findings.clues.append(
        ImageClue(
            kind=ClueKind.LOCATION,
            value=f"{latitude}, {longitude}",
            strength=ClueStrength.MEDIUM,
            reason=reason,
            suggests=("check this area against locations already in the graph",),
        )
    )


def _text(ocr: OcrResult | None, findings: VisualFindings) -> None:
    """Record text read from the image, or that nobody read it.

    The second branch is why this function takes an optional result rather
    than a string. An unread image and a wordless one are different findings,
    and a report that shows both as "no text" is wrong rather than thin.
    """
    if ocr is None:
        findings.unread.append(
            "text in this image was not read: no OCR engine is configured"
        )
        return

    if not ocr.attempted:
        findings.unread.append(f"text in this image was not read: {ocr.error}")
        return

    if ocr.error:
        findings.unread.append(f"text recognition failed: {ocr.error}")
        return

    usable = ocr.usable_blocks
    if not usable:
        # An engine ran and found nothing. That is a real, if unexciting,
        # finding, and distinct from everything above.
        return

    for block in usable:
        findings.clues.append(
            ImageClue(
                kind=ClueKind.TEXT,
                value=block.text,
                # Recognized text is a string an attacker chose and an engine
                # guessed at. Neither half supports more than a lead.
                strength=ClueStrength.WEAK,
                reason=(
                    f"text recognized in the image by {ocr.engine} at "
                    f"{block.confidence:.0%} confidence. Recognition is a claim: "
                    "OCR misreads, and the text itself was written by whoever "
                    "made the image"
                ),
                suggests=("search for this text alongside the known identity",),
            )
        )


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------

#: How a clue kind maps onto the platform's evidence vocabulary. Everything an
#: image yields is an observation except the image itself, which is the thing
#: observed.
_EVIDENCE_TYPES: dict[ClueKind, EvidenceType] = {
    ClueKind.FILE_IDENTITY: EvidenceType.IMAGE,
    ClueKind.DEVICE: EvidenceType.OBSERVATION,
    ClueKind.SOFTWARE: EvidenceType.OBSERVATION,
    ClueKind.ATTRIBUTION: EvidenceType.OBSERVATION,
    ClueKind.CAPTURE_TIME: EvidenceType.OBSERVATION,
    ClueKind.LOCATION: EvidenceType.OBSERVATION,
    ClueKind.TEXT: EvidenceType.OBSERVATION,
}


def evidence_type_for(kind: ClueKind) -> EvidenceType:
    """The evidence type one clue kind records as."""
    return _EVIDENCE_TYPES.get(kind, EvidenceType.OBSERVATION)


def observed_at_for(clue: ImageClue, image: InspectedImage) -> datetime | None:
    """When this clue's content was true, as best the file states it.

    A capture time speaks for itself. Everything else is only known to have
    been true when the photograph was taken, so it inherits that — and when
    the file carries no timestamp at all, nothing is invented.
    """
    if clue.observed_at is not None:
        return clue.observed_at
    return image.metadata.taken_at


def is_stale(image: InspectedImage, *, years: int = 10) -> bool:
    """Whether the image is old enough that its claims may have expired.

    A ten-year-old photograph places someone somewhere ten years ago. The
    contradiction engine needs to know that before it calls an old location
    and a current one a conflict.
    """
    taken = image.metadata.taken_at
    if taken is None:
        return False
    return (datetime.now(UTC) - taken).days > years * 365
