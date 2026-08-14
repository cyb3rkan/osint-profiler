"""Where a handle can be checked, described as data rather than code.

Each platform is a small record: how to build the profile URL, and how to tell
a real profile from the page a site returns when the handle does not exist.
Keeping that as data means adding a platform is an entry in a list, not a new
subclass, and it means the whole roster can be swapped in a test.

The roster starts deliberately small. A handful of platforms whose absence
signal is *reliable* is worth more than four hundred whose signal is noise:
this collector's output feeds identity resolution, and a false positive there
attaches one person's data to another.

On absence detection. Many sites answer an unknown handle with HTTP 200 and a
"not found" page rather than a 404, so status code alone is not enough. Where
a site is known to do that, the record carries `absence_markers` — strings that
appear on the miss page and not on a real profile. A site whose absence signal
we cannot state is simply not in the roster.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from osint_profiler.core.reliability.service import SourceKind


@dataclass(frozen=True, slots=True)
class Platform:
    """One place a handle can be looked up."""

    #: Stable short name, recorded on the evidence.
    name: str

    #: Human-facing site name for reports.
    display_name: str

    #: Profile URL with a single ``{username}`` placeholder.
    url_template: str

    #: What kind of source a profile here is, for reliability scoring.
    source_kind: SourceKind = SourceKind.PLATFORM_PROFILE

    #: Handles the platform will never issue. Checking locally avoids a request
    #: that could only have come back negative.
    max_username_length: int = 39
    allowed_chars: str = "abcdefghijklmnopqrstuvwxyz0123456789-_."

    #: Strings that mark a "no such user" page served with HTTP 200. Empty
    #: means the site is trusted to answer 404 for a missing handle.
    absence_markers: tuple[str, ...] = ()

    #: Strings whose presence confirms a real profile. Used to avoid reading a
    #: consent wall or an interstitial as a profile.
    presence_markers: tuple[str, ...] = ()

    def url_for(self, username: str) -> str:
        """Return the profile URL for `username` on this platform."""
        return self.url_template.format(username=username)

    def accepts(self, username: str) -> bool:
        """Whether this platform could ever issue such a handle."""
        if not username or len(username) > self.max_username_length:
            return False
        allowed = set(self.allowed_chars)
        return all(char in allowed for char in username.lower())


#: The starting roster. Public profile pages only — no login, no private API,
#: no endpoint that exists to be called by the site's own frontend.
DEFAULT_PLATFORMS: tuple[Platform, ...] = (
    Platform(
        name="github",
        display_name="GitHub",
        url_template="https://github.com/{username}",
        source_kind=SourceKind.CODE_HOSTING,
        max_username_length=39,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789-",
        presence_markers=("/followers", "/following"),
    ),
    Platform(
        name="gitlab",
        display_name="GitLab",
        url_template="https://gitlab.com/{username}",
        source_kind=SourceKind.CODE_HOSTING,
        max_username_length=255,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789-_.",
    ),
    Platform(
        name="pypi",
        display_name="PyPI",
        url_template="https://pypi.org/user/{username}/",
        source_kind=SourceKind.PUBLIC_REGISTRY,
        max_username_length=64,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789-_.",
    ),
    Platform(
        name="npm",
        display_name="npm",
        url_template="https://www.npmjs.com/~{username}",
        source_kind=SourceKind.PUBLIC_REGISTRY,
        max_username_length=214,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789-_.",
    ),
    Platform(
        name="hackernews",
        display_name="Hacker News",
        url_template="https://news.ycombinator.com/user?id={username}",
        source_kind=SourceKind.COMMUNITY_FORUM,
        max_username_length=15,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789-_",
        # Answers 200 with this body for an unknown id.
        absence_markers=("No such user.",),
    ),
    Platform(
        name="keybase",
        display_name="Keybase",
        url_template="https://keybase.io/{username}",
        source_kind=SourceKind.PLATFORM_PROFILE,
        max_username_length=16,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789_",
    ),
    Platform(
        name="dev_to",
        display_name="DEV Community",
        url_template="https://dev.to/{username}",
        source_kind=SourceKind.PUBLICATION,
        max_username_length=30,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789_",
    ),
    Platform(
        name="medium",
        display_name="Medium",
        url_template="https://medium.com/@{username}",
        source_kind=SourceKind.PUBLICATION,
        max_username_length=50,
        allowed_chars="abcdefghijklmnopqrstuvwxyz0123456789-_.",
    ),
)


@dataclass(slots=True)
class PlatformRegistry:
    """The set of platforms an investigation will check."""

    platforms: list[Platform] = field(
        default_factory=lambda: list(DEFAULT_PLATFORMS)
    )

    def __len__(self) -> int:
        return len(self.platforms)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.platforms)

    def get(self, name: str) -> Platform | None:
        return next((p for p in self.platforms if p.name == name), None)

    def names(self) -> list[str]:
        return [p.name for p in self.platforms]

    def add(self, platform: Platform) -> None:
        """Add or replace a platform by name."""
        self.platforms = [p for p in self.platforms if p.name != platform.name]
        self.platforms.append(platform)

    def for_username(self, username: str) -> list[Platform]:
        """Return the platforms that could plausibly host this handle."""
        return [p for p in self.platforms if p.accepts(username)]
