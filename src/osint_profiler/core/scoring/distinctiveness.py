"""How much a single seed value narrows down who the target is.

The guiding rule of this phase is that seed *count* is not seed *strength*.
"Mehmet Yılmaz" and "Bartholomew Featherstonehaugh" are both one full name,
but the first identifies roughly nobody and the second identifies almost
exactly one person.

Scores are deliberately coarse (a handful of bands, not a continuous model)
because they must stay explainable: every score returned here comes with the
reason it was assigned, and that reason is shown to the operator.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from osint_profiler.core.models import SeedType
from osint_profiler.core.seed.normalize import turkish_lower

#: Handles at or below this length are shared by countless accounts.
SHORT_HANDLE_LENGTH = 4

#: Handles at or above this length are almost always personal.
DISTINCTIVE_HANDLE_LENGTH = 10

#: Very common Turkish given and family names. This list is intentionally
#: small and illustrative — it demonstrates the mechanism without pretending
#: to be a census. A real deployment should supply a fuller frequency list.
#:
#: A name that is not here is taken for uncommon. That is the unsafe side: a
#: common name this list has never heard of still corroborates a handle.
COMMON_TURKISH_NAME_PARTS: frozenset[str] = frozenset(
    {
        "mehmet", "mustafa", "ahmet", "ali", "hüseyin", "hasan", "ibrahim",
        "ismail", "osman", "yusuf", "murat", "ömer", "emre", "fatma", "ayşe",
        "emine", "hatice", "zeynep", "elif", "meryem", "şerife",
        "yılmaz", "kaya", "demir", "şahin", "çelik", "yıldız", "yıldırım",
        "öztürk", "aydın", "özdemir", "arslan", "doğan", "kılıç", "aslan",
        "çetin", "kara", "koç", "kurt", "özkan", "şimşek",
    }
)

#: Turkish letters and what they become without a Turkish keyboard.
_TO_ASCII = str.maketrans("çğıöşü", "cgiosu")


def _fold(part: str) -> str:
    """One spelling for `İBRAHİM`, `İbrahim` and `IBRAHIM`.

    `str.lower()` is not enough: it turns İ into an i and a stray dot, and I
    into an i where Turkish has ı. Dropping the marks afterwards also catches
    names typed without them, so a common name cannot pass as a rare one by
    being misspelled.
    """
    return turkish_lower(part).translate(_TO_ASCII)


_COMMON_NAME_PARTS = frozenset(_fold(part) for part in COMMON_TURKISH_NAME_PARTS)

#: Free email hosts tell us nothing about employer or affiliation.
FREEMAIL_HOSTS: frozenset[str] = frozenset(
    {
        "gmail.com", "googlemail.com", "hotmail.com", "outlook.com", "live.com",
        "yahoo.com", "yandex.com", "yandex.ru", "icloud.com", "me.com",
        "proton.me", "protonmail.com", "mail.ru", "aol.com", "gmx.com",
        "mynet.com", "hotmail.co.uk", "windowslive.com",
    }
)

#: Hosts whose profile URLs identify one account, and are worth expanding.
KNOWN_PROFILE_HOSTS: frozenset[str] = frozenset(
    {
        "github.com", "gitlab.com", "linkedin.com", "x.com", "twitter.com",
        "instagram.com", "medium.com", "dev.to", "stackoverflow.com",
        "keybase.io", "bsky.app", "mastodon.social", "reddit.com",
        "youtube.com", "behance.net", "dribbble.com", "kaggle.com",
        "huggingface.co",
    }
)

_DIGIT_RE = re.compile(r"\d")


@dataclass(frozen=True, slots=True)
class Distinctiveness:
    """How narrowly one seed value identifies a person.

    `value` runs 0.0 (identifies nobody in particular) to 1.0 (identifies one
    person). `reason` is shown to the operator, so it must read as a sentence.
    """

    value: float
    reason: str


def assess(seed_type: SeedType, value: str) -> Distinctiveness:
    """Return how distinctive `value` is for its type."""
    handler = _ASSESSORS.get(seed_type)
    if handler is None:
        return Distinctiveness(0.3, f"{seed_type.value} narrows the field only slightly")
    return handler(value)


def _assess_full_name(value: str) -> Distinctiveness:
    """Score a name by how common its parts are and how many parts it has.

    Every part on the list: 0.2, too common to corroborate anything. Half or
    more: 0.3. Fewer, or none: 0.6, or 0.75 with three parts.
    """
    parts = value.split()
    if not parts:
        return Distinctiveness(0.0, "empty name")

    common = sum(1 for part in parts if _fold(part) in _COMMON_NAME_PARTS)
    common_ratio = common / len(parts)

    if len(parts) == 1:
        return Distinctiveness(0.15, "a single name element identifies very many people")

    if common_ratio == 1.0:
        return Distinctiveness(
            0.2, f"every part of {value!r} is a very common name"
        )
    if common_ratio >= 0.5:
        return Distinctiveness(
            0.3,
            f"{value!r} contains a very common name part, so many people share it",
        )
    if len(parts) >= 3:
        return Distinctiveness(0.75, f"{value!r} is an uncommon multi-part name")
    return Distinctiveness(0.6, f"{value!r} is not a common name combination")


def _assess_username(value: str) -> Distinctiveness:
    """Longer, more varied handles are far more likely to be one person."""
    length = len(value)

    if length <= SHORT_HANDLE_LENGTH:
        return Distinctiveness(
            0.15, f"{value!r} is short enough to be shared by many accounts"
        )

    score = 0.45
    # Every fragment is a verb phrase so they read as one sentence in any
    # combination. Mixing an adjective ("long") in among them produced
    # "handle 'erkanx99' is contains digits" on the operator's screen — the
    # scoring was right and the sentence explaining it was not, which is the
    # half an operator actually reads.
    reasons = []

    if length >= DISTINCTIVE_HANDLE_LENGTH:
        score += 0.2
        reasons.append("is long")
    if _DIGIT_RE.search(value):
        score += 0.1
        reasons.append("contains digits")
    if any(sep in value for sep in "._-"):
        score += 0.1
        reasons.append("contains separators")

    detail = ", ".join(reasons) if reasons else "is of ordinary length"
    return Distinctiveness(
        min(score, 0.9), f"handle {value!r} {detail}, so likely personal"
    )


def _assess_email(value: str) -> Distinctiveness:
    """A corporate address identifies far more tightly than a free one."""
    _, _, host = value.partition("@")
    host = host.lower()

    if host in FREEMAIL_HOSTS:
        return Distinctiveness(
            0.65, f"{value!r} is a personal address on a free provider"
        )
    return Distinctiveness(
        0.85, f"{value!r} is on {host}, which also indicates an affiliation"
    )


def _assess_domain(value: str) -> Distinctiveness:
    """A domain the target owns is close to a unique identifier."""
    return Distinctiveness(0.8, f"{value!r} is a specific domain")


def _assess_website(value: str) -> Distinctiveness:
    """A profile URL on a known platform names exactly one account."""
    host = _host_of(value)

    if _matches_known_profile_host(host):
        return Distinctiveness(0.85, f"{value!r} is a profile page on {host}")
    return Distinctiveness(0.7, f"{value!r} is a specific page")


def _assess_location(value: str) -> Distinctiveness:
    """Location narrows a search but never identifies a person on its own."""
    return Distinctiveness(0.1, f"{value!r} narrows the search but identifies no one")


def _assess_affiliation(value: str) -> Distinctiveness:
    """A school or employer is a strong filter, not an identifier."""
    return Distinctiveness(0.25, f"{value!r} narrows the field to one organization")


def _assess_image(value: str) -> Distinctiveness:
    """An image carries clues, but only once something is extracted from it."""
    return Distinctiveness(0.2, "an image yields clues only after extraction")


def _host_of(url: str) -> str:
    """Reduce a URL to its bare hostname."""
    value = url.lower()
    if "://" in value:
        value = value.split("://", 1)[1]
    value = value.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in value:
        value = value.rsplit("@", 1)[1]
    if ":" in value and not value.startswith("["):
        value = value.split(":", 1)[0]
    return value.removeprefix("www.").rstrip(".")


def _matches_known_profile_host(host: str) -> bool:
    """Match on label boundaries so lookalike hosts do not pass."""
    return any(
        host == known or host.endswith(f".{known}") for known in KNOWN_PROFILE_HOSTS
    )


#: Path segments that come before the account name on some platforms, as in
#: `linkedin.com/in/<name>` and `stackoverflow.com/users/<number>/<name>`.
_ACCOUNT_PREFIXES = frozenset({"in", "user", "users", "u", "profile", "c", "channel"})


def profile_handle(url: str) -> str | None:
    """The account a profile URL names, or None if it is not on a known platform."""
    if not _matches_known_profile_host(_host_of(url)):
        return None
    path = url.split("://", 1)[-1].split("?", 1)[0].split("#", 1)[0].partition("/")[2]
    segments = [part for part in path.lower().split("/") if part]
    if len(segments) > 1 and segments[0] in _ACCOUNT_PREFIXES:
        segments = segments[1:]
        if len(segments) > 1 and segments[0].isdigit():
            segments = segments[1:]
    return segments[0].lstrip("@~") or None if segments else None


def combine(scores: list[float]) -> float:
    """Combine independent distinctiveness scores into one.

    Treated as independent probabilities of *failing* to identify the target:
    each additional seed multiplies the remaining ambiguity. Two 0.5 seeds
    therefore reach 0.75 rather than saturating at 0.5, and no finite number of
    weak seeds ever quite reaches certainty.
    """
    remaining = 1.0
    for score in scores:
        remaining *= 1.0 - max(0.0, min(1.0, score))
    return 1.0 - remaining


def corroboration_bonus(count: int) -> float:
    """Extra confidence from having several independent seeds.

    Grows with the logarithm of the count: the second and third seed matter a
    great deal, the tenth barely at all.
    """
    if count <= 1:
        return 0.0
    return min(0.15, 0.08 * math.log2(count))


_ASSESSORS = {
    SeedType.FULL_NAME: _assess_full_name,
    SeedType.USERNAME: _assess_username,
    SeedType.KNOWN_ALIAS: _assess_username,
    SeedType.EMAIL: _assess_email,
    SeedType.DOMAIN: _assess_domain,
    SeedType.WEBSITE: _assess_website,
    SeedType.PUBLIC_SOCIAL_PROFILE: _assess_website,
    SeedType.PUBLIC_DOCUMENT: _assess_website,
    SeedType.CITY: _assess_location,
    SeedType.COUNTRY: _assess_location,
    SeedType.SCHOOL: _assess_affiliation,
    SeedType.COMPANY: _assess_affiliation,
    SeedType.IMAGE: _assess_image,
}
