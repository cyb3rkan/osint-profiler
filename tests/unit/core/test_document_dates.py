"""PDF creation-date parsing (§53).

Split from `test_document_collector.py` because these are synchronous: that
file marks every test asyncio, and `_pdf_date` is pure parsing with no I/O.

A document's claimed creation date is high-value provenance — it dates a
finding, and it is one of the few timestamps an investigation gets for free.
It is also written by whoever produced the file, in a format where almost
every component is optional.

The failure that matters here is not a rejected date. That costs one field.
It is an *accepted wrong one*, which attaches a fabricated timestamp to a real
person and then travels through the pipeline looking exactly like evidence.
So every malformed input below must yield None rather than a best guess.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.collectors.document.parser import _pdf_date

pytestmark = pytest.mark.unit


class TestUsableDatesAreRead:
    def test_a_full_timestamp_is_read(self) -> None:
        parsed = _pdf_date("D:20240315103000+03'00'")

        assert parsed is not None
        assert (parsed.year, parsed.month, parsed.day) == (2024, 3, 15)
        assert (parsed.hour, parsed.minute, parsed.second) == (10, 30, 0)

    def test_the_result_is_timezone_aware(self) -> None:
        """A naive datetime compared against an aware one raises later, in
        whichever report happens to sort timestamps first."""
        parsed = _pdf_date("D:20240315103000")

        assert parsed is not None
        assert parsed.tzinfo is not None

    def test_a_date_without_the_prefix_is_read(self) -> None:
        """The D: prefix is conventional, not universal."""
        assert _pdf_date("20240315103000") is not None

    def test_a_date_only_value_is_read(self) -> None:
        """Time is optional in the format; a date alone is still provenance."""
        parsed = _pdf_date("D:20240315")

        assert parsed is not None
        assert (parsed.year, parsed.month, parsed.day) == (2024, 3, 15)

    def test_a_trailing_timezone_does_not_change_the_reading(self) -> None:
        """Only the date and time are taken. Whether the offset should shift
        the value is a judgement about a field the file controls, so the
        stated wall-clock time is kept as stated."""
        with_offset = _pdf_date("D:20240315103000+03'00'")
        without = _pdf_date("D:20240315103000")

        assert with_offset == without


class TestUnusableValuesYieldNothing:
    @pytest.mark.parametrize(
        "value",
        [
            "",
            "D:",
            "D:2024",  # too short to be a date
            "D:202403",
            "not a date at all",
            "D:99999999999999",  # month 99
            "D:20241315103000",  # month 13
            "D:20240332103000",  # day 32
            "D:20240315256000",  # hour 25
        ],
    )
    def test_an_unusable_value_yields_none_rather_than_a_guess(
        self, value: str
    ) -> None:
        assert _pdf_date(value) is None

    def test_a_future_date_is_refused(self) -> None:
        """Not usable provenance, and a document claiming one is either
        misconfigured or lying — either way it must not date a finding."""
        assert _pdf_date("D:29991231235959") is None

    def test_parsing_never_raises_on_hostile_input(self) -> None:
        """These values come from a file written by an unknown author, so the
        parser's contract is None-or-a-date, never an exception into the run.
        """
        for value in (
            "D:" + "9" * 500,
            "D:-1",
            "D:20240315\x00\x00",
            "D:٢٠٢٤",  # Arabic-Indic digits: str.isdigit() is True for these
            "D:2024０１",  # fullwidth digits
        ):
            _pdf_date(value)
