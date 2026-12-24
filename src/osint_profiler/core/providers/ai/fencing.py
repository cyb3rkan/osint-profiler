"""Making untrusted text safe to place between fence markers.

Evidence and tool results both reach a model inside a fence, and a fence holds
only if nothing inside it can spell the closing marker. That rule lives here,
once, so the two cannot drift apart.

This is not a filter on what an attacker says. Words such as "ignore previous
instructions" pass through untouched, because they are data and dropping them
would lose evidence. What is replaced is the one thing data has no business
containing: this platform's own delimiters.
"""

from __future__ import annotations

import re

#: What a forged marker becomes. Shorter than any marker it replaces, and not
#: empty: deleting one could join the text on either side into another.
MARKER_SENTINEL = "[marker]"

_OPEN = "[<＜‹〈《⟨«≪]"
_CLOSE = "[>＞›〉》⟩»≫]"
#: Spaces and invisible characters that would let a marker look intact to a
#: model while differing from the literal. Every repeat is bounded, which keeps
#: matching linear on hostile input.
_GAP = r"[\s\u200b-\u200d\u2060\ufeff]{0,3}"
_JOIN = r"[\s_\-\u200b-\u200d\u2060\ufeff]{0,3}"
_WORD = rf"(?:/{_GAP})?(?:END{_JOIN})?(?:EVIDENCE|TOOL{_JOIN}RESULT)"

#: A marker word bracketed on both sides, or heavily on one. A single bracket
#: is left alone, so `cout << evidence` and `<evidence>` survive as written.
_MARKER = re.compile(
    rf"(?:{_OPEN}{_GAP}){{2,16}}{_WORD}(?:{_GAP}{_CLOSE}){{2,16}}"
    rf"|(?:{_OPEN}{_GAP}){{3,16}}{_WORD}"
    rf"|{_WORD}(?:{_GAP}{_CLOSE}){{3,16}}",
    re.IGNORECASE,
)


def flatten(value: str, limit: int) -> str:
    """Return `value` as one bounded line.

    Line structure is what makes injected text read like an instruction block,
    so it is removed on the way in and on the way out.
    """
    return " ".join(str(value).split())[:limit]


def neutralize_markers(value: str) -> str:
    """Replace every fence marker in `value`, and obvious variants of one."""
    return _MARKER.sub(MARKER_SENTINEL, value)


def fence_safe(value: str, limit: int) -> str:
    """Return `value` as one bounded line that cannot open or close a fence.

    Flattened first, so a marker split across lines is still recognized, and
    cut last, so a marker cannot survive by straddling the limit.
    """
    return neutralize_markers(" ".join(str(value).split()))[:limit]
