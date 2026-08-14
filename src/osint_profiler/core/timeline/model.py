"""Putting what was observed onto a timeline, and being honest about when.

Time is the dimension that turns a pile of facts into a life: someone was in
one city, then another; studied somewhere, then worked somewhere. Without it,
those readings sit side by side looking like contradictions.

The difficulty is that OSINT timestamps are unreliable in a specific way. There
are two different dates behind every observation and conflating them produces
confident nonsense:

* **When it was collected.** Always known, always accurate, and almost never
  what anyone cares about. A GitHub profile fetched today may describe a job
  someone left in 2019.
* **When it was true.** Rarely stated, often inferable, and the thing an
  operator actually wants. A registration date, a commit date, a graduation
  year printed on a photo.

So every entry here carries which of those it has, and how precisely. An event
known to the day and an event known only to the year are both useful; treating
the second as though it were the first is how a timeline acquires a precision
nobody established.

The other rule: **an unknown date is not "now".** Defaulting a missing
timestamp to collection time would place a decade-old fact in the present, and
every downstream contradiction check would then fire on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


class TimePrecision(StrEnum):
    """How precisely an entry's date is known.

    Ordered from most to least precise. Carried explicitly because a year and
    a timestamp look identical once both are stored as datetimes, and the
    difference decides whether two entries can be meaningfully ordered.
    """

    EXACT = "exact"
    DAY = "day"
    MONTH = "month"
    YEAR = "year"
    #: A date exists but could not be pinned down at all.
    UNKNOWN = "unknown"


class TimeBasis(StrEnum):
    """What the entry's date actually refers to.

    The distinction this module exists to preserve. `OBSERVED` is when the
    thing happened or was true; `COLLECTED` is only when we looked.
    """

    #: The source states when this was true.
    OBSERVED = "observed"
    #: A validity window the evidence establishes.
    VALID_FROM = "valid_from"
    VALID_TO = "valid_to"
    #: Only the collection time is known. Weakest basis there is.
    COLLECTED = "collected"


#: How much an entry's date can be trusted, by what it is based on. Collection
#: time barely counts: it says when we looked, not when anything was true.
BASIS_CONFIDENCE: dict[TimeBasis, float] = {
    TimeBasis.OBSERVED: 0.9,
    TimeBasis.VALID_FROM: 0.85,
    TimeBasis.VALID_TO: 0.85,
    TimeBasis.COLLECTED: 0.2,
}

#: How wide a window each precision level implies, in days. Used to decide
#: whether two entries are far enough apart to be genuinely ordered.
PRECISION_WINDOW_DAYS: dict[TimePrecision, int] = {
    TimePrecision.EXACT: 0,
    TimePrecision.DAY: 1,
    TimePrecision.MONTH: 31,
    TimePrecision.YEAR: 366,
    TimePrecision.UNKNOWN: 3652,
}


@dataclass(frozen=True, slots=True)
class TimePoint:
    """A moment, with how it was arrived at and how precisely it is known."""

    when: datetime
    basis: TimeBasis
    precision: TimePrecision = TimePrecision.EXACT

    @property
    def confidence(self) -> float:
        """How much weight this date deserves.

        Precision discounts the basis: a year taken from a reliable source is
        still only a year, and ordering two events inside the same year on
        that basis would be inventing sequence.
        """
        base = BASIS_CONFIDENCE.get(self.basis, 0.2)
        penalty = {
            TimePrecision.EXACT: 1.0,
            TimePrecision.DAY: 0.98,
            TimePrecision.MONTH: 0.85,
            TimePrecision.YEAR: 0.7,
            TimePrecision.UNKNOWN: 0.3,
        }[self.precision]
        return round(base * penalty, 3)

    @property
    def is_reliable(self) -> bool:
        """Whether this date says something about when a thing was true.

        Collection time does not, however exact it is.
        """
        return self.basis is not TimeBasis.COLLECTED

    def describe(self) -> str:
        """Render the date at the precision actually known.

        Printing a full timestamp for a year-precision date would show a
        precision nobody established, which is exactly the error this class
        exists to prevent.
        """
        if self.precision is TimePrecision.YEAR:
            return str(self.when.year)
        if self.precision is TimePrecision.MONTH:
            return self.when.strftime("%Y-%m")
        if self.precision in (TimePrecision.DAY, TimePrecision.UNKNOWN):
            return self.when.date().isoformat()
        return self.when.strftime("%Y-%m-%d %H:%M")

    def overlaps(self, other: TimePoint) -> bool:
        """Whether these two could be describing the same moment.

        Two dates a week apart are clearly ordered when both are exact, and
        indistinguishable when both are known only to the year. Ordering the
        second pair would be inventing a sequence the evidence does not carry.
        """
        window = max(
            PRECISION_WINDOW_DAYS[self.precision],
            PRECISION_WINDOW_DAYS[other.precision],
        )
        gap = abs((self.when - other.when).days)
        return gap <= window


@dataclass(slots=True)
class TimelineEntry:
    """One dated thing an investigation observed."""

    id: str
    label: str
    point: TimePoint
    #: What kind of thing this is — an account created, a document published.
    category: str = "observation"
    #: Evidence backing the entry. Empty only for operator-supplied seeds.
    evidence_ids: list[str] = field(default_factory=list)
    source_url: str | None = None
    #: Set when the entry describes a span rather than a moment.
    until: TimePoint | None = None

    @property
    def when(self) -> datetime:
        return self.point.when

    @property
    def is_span(self) -> bool:
        return self.until is not None

    @property
    def is_reliable(self) -> bool:
        return self.point.is_reliable

    def describe(self) -> str:
        """One line an operator can read."""
        when = self.point.describe()
        if self.until is not None:
            when = f"{when} – {self.until.describe()}"
        return f"{when}  {self.label}"


@dataclass(slots=True)
class Timeline:
    """Everything dated about an investigation, in order."""

    entries: list[TimelineEntry] = field(default_factory=list)
    #: Things that carry no usable date. Kept rather than dropped: an
    #: undated finding is still a finding, and silently omitting it would
    #: make the timeline look more complete than it is.
    undated: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def reliable(self) -> list[TimelineEntry]:
        """Entries whose date says when something was true."""
        return [e for e in self.entries if e.is_reliable]

    @property
    def earliest(self) -> TimelineEntry | None:
        return self.entries[0] if self.entries else None

    @property
    def latest(self) -> TimelineEntry | None:
        return self.entries[-1] if self.entries else None

    @property
    def span_days(self) -> int | None:
        """How many days the timeline covers, or None if it cannot be said."""
        reliable = self.reliable
        if len(reliable) < 2:
            return None
        return (reliable[-1].when - reliable[0].when).days

    def in_year(self, year: int) -> list[TimelineEntry]:
        return [e for e in self.entries if e.when.year == year]

    def between(self, start: datetime, end: datetime) -> list[TimelineEntry]:
        return [e for e in self.entries if start <= e.when <= end]

    def by_category(self) -> dict[str, list[TimelineEntry]]:
        grouped: dict[str, list[TimelineEntry]] = {}
        for entry in self.entries:
            grouped.setdefault(entry.category, []).append(entry)
        return grouped

    def add(self, entry: TimelineEntry) -> None:
        """Insert an entry, keeping the timeline ordered."""
        self.entries.append(entry)
        self.entries.sort(key=_ordering)


def _ordering(entry: TimelineEntry) -> tuple[datetime, float]:
    """Sort by date, then by how much the date can be trusted.

    The tiebreak matters: two entries on the same day should put the one with
    a real observed date above the one that only knows when it was collected.
    """
    return (entry.when, -entry.point.confidence)


def utc(moment: datetime) -> datetime:
    """Return `moment` as timezone-aware UTC.

    Naive datetimes reach this layer from parsed documents and APIs. Comparing
    a naive and an aware datetime raises, and defaulting to local time would
    shift dates by a day for anyone outside UTC.
    """
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment
