"""Where the subject's data actually goes (§6, §52).

§6 promises no phone-home: nothing about a target reaches the developer's
infrastructure, ever. That promise is kept — there is no telemetry in this
codebase. But it is a narrower promise than operators hear, and the gap between
the two is what this module exists to close.

A run configured for cloud search sends the subject's name to a search
provider. A run with an AI analyst sends collected evidence to a model vendor.
A domain lookup over DNS-over-HTTPS tells the resolver which domains an
investigation is interested in. None of that is a phone-home and all of it is
the subject's data leaving the machine.

`privacy_mode` was once displayed and read by nothing, so an operator who saw
`strict_local` was wrong the moment they configured a search key. The providers
now enforce it: under strict_local a cloud model, a search engine and an Ollama
server on another machine all refuse before sending anything.

What the mode does not stop is collection itself. Reading a public profile
means asking the site for it, and the site, like the DNS resolver, is a third
party. That is stated next to the refusals, because "strict" is easily heard as
"nothing leaves".

Disclosure is still computed from what is *able to run*, never from what the
mode claims. If the two ever disagree a guard has failed, and that is reported
rather than assumed impossible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.config import AppSettings, PrivacyMode
from osint_profiler.core.providers.ai.factory import selected_provider


class Destination(StrEnum):
    """A party that sees some of the subject's data.

    Named by role rather than by vendor. Which vendor is a configuration
    detail; that a third party sees the query at all is the privacy fact, and
    it stays true when the operator swaps one provider for another.
    """

    #: The operator's own machine. The only destination that is not a
    #: disclosure — listed so a run that reaches nothing else can say so.
    LOCAL = "local"
    SEARCH_PROVIDER = "search_provider"
    AI_PROVIDER = "ai_provider"
    DNS_RESOLVER = "dns_resolver"
    #: Sites the collectors fetch. Distinct from the others: a site learning it
    #: was visited is inherent to fetching a public page, not a choice the
    #: operator made about a vendor.
    FETCHED_SITES = "fetched_sites"


@dataclass(frozen=True, slots=True)
class Disclosure:
    """One party, and what it learns.

    `what` is written in terms of the subject rather than of the system —
    "the subject's name and any search terms derived from it", not "query
    strings". An operator weighing a privacy decision is thinking about the
    person, and a description in system vocabulary makes them do the
    translation at exactly the moment it matters most.
    """

    destination: Destination
    #: The vendor or endpoint, where one is configured. Empty when the
    #: destination is inherent rather than chosen.
    via: str
    what: str

    @property
    def is_third_party(self) -> bool:
        return self.destination is not Destination.LOCAL


@dataclass(slots=True)
class DisclosureReport:
    """Everything that leaves the machine under the current configuration."""

    disclosures: list[Disclosure] = field(default_factory=list)
    mode: PrivacyMode = PrivacyMode.STRICT_LOCAL
    #: True when the mode is strict_local and a provider it should refuse can
    #: run anyway. The guards make that unreachable, so it reports a fault.
    mode_is_contradicted: bool = False

    def __len__(self) -> int:
        return len(self.third_parties)

    @property
    def third_parties(self) -> list[Disclosure]:
        """Disclosures to someone other than the operator's own machine."""
        return [item for item in self.disclosures if item.is_third_party]

    @property
    def is_local_only(self) -> bool:
        """Whether nothing about the subject leaves this machine."""
        return not self.third_parties

    def summary(self) -> str:
        """The line an operator reads before starting a run."""
        if self.is_local_only:
            line = (
                "Nothing about the subject leaves this machine under the "
                "current configuration."
            )
            return f"{line} {self._refusals()}".rstrip()

        parties = len(self.third_parties)
        line = (
            f"{parties} third part{'y' if parties == 1 else 'ies'} will see "
            "some of the subject's data under the current configuration."
        )

        if self.mode_is_contradicted:
            return (
                f"{line} Privacy mode is {self.mode.value}, which should have "
                "refused a provider listed below and did not. Treat this as a "
                "fault, not a setting."
            )

        if refusals := self._refusals():
            line += (
                f" {refusals} Collectors still request public pages and look up "
                "domains; that is what is listed below."
            )
        return line

    def _refusals(self) -> str:
        """What the mode keeps from running, or empty if it refuses nothing."""
        if self.mode is not PrivacyMode.STRICT_LOCAL:
            return ""
        return (
            f"Privacy mode {self.mode.value} refuses cloud AI models, search "
            "providers and a remote Ollama server: none of them is sent anything."
        )

    def caveat(self) -> str:
        """What no configuration of this platform changes."""
        return (
            "This platform sends nothing to its developers: no telemetry, no "
            "analytics, no target data. Third parties listed here are ones "
            "you configured, and they see only what their own role requires."
        )


def describe_disclosures(
    settings: AppSettings,
    *,
    search_ready: bool = False,
    ai_ready: bool = False,
    will_fetch: bool = True,
) -> DisclosureReport:
    """Report where the subject's data goes under `settings`.

    Readiness is passed in rather than read from the environment here. A
    provider named in configuration but missing its key does not run, and
    listing it would train an operator to ignore the list — the same reason
    §47 reports collector readiness rather than collector configuration.

    `will_fetch` is true by default because every depth runs collectors that
    fetch. It is a parameter rather than a constant so a caller reporting on a
    run that collected nothing does not claim disclosures that never happened.
    """
    disclosures: list[Disclosure] = []

    if search_ready:
        disclosures.append(
            Disclosure(
                destination=Destination.SEARCH_PROVIDER,
                via=settings.search_provider or "configured provider",
                what=(
                    "the subject's name, handles, and any search terms derived "
                    "from them"
                ),
            )
        )

    # Who would be used, not who was named: the two differ when the named
    # provider has no key and another one does.
    model = selected_provider() if ai_ready else None
    if ai_ready and (model is None or model.leaves_machine()):
        disclosures.append(
            Disclosure(
                destination=Destination.AI_PROVIDER,
                via=(
                    model.name
                    if model
                    else settings.ai_provider or "configured provider"
                ),
                what=(
                    "collected evidence about the subject, including text from "
                    "pages and profiles"
                ),
            )
        )

    if will_fetch:
        # A DoH resolver learns which domains an investigation is interested
        # in, which is a profile of the subject's infrastructure even though no
        # page content passes through it.
        if _is_remote_resolver(settings.doh_endpoint):
            disclosures.append(
                Disclosure(
                    destination=Destination.DNS_RESOLVER,
                    via=_host_of(settings.doh_endpoint),
                    what="which domains this investigation looks up",
                )
            )

        disclosures.append(
            Disclosure(
                destination=Destination.FETCHED_SITES,
                via="",
                what=(
                    "that someone requested the pages — sites see the request, "
                    "as they would for any visitor"
                ),
            )
        )

    if not disclosures:
        disclosures.append(
            Disclosure(
                destination=Destination.LOCAL,
                via="",
                what="everything stays in the local database",
            )
        )

    third_party = [item for item in disclosures if item.is_third_party]

    return DisclosureReport(
        disclosures=disclosures,
        mode=settings.privacy_mode,
        # Fetching public pages is inherent to OSINT and does not contradict a
        # local-processing claim. Sending the subject's name to a vendor does.
        mode_is_contradicted=(
            settings.privacy_mode is PrivacyMode.STRICT_LOCAL
            and any(
                item.destination
                in {
                    Destination.SEARCH_PROVIDER,
                    Destination.AI_PROVIDER,
                }
                for item in third_party
            )
        ),
    )


#: Hosts that are the operator's own machine. A resolver here discloses
#: nothing. Anything else is a third party — including a resolver on the
#: operator's LAN, since "trusted" is a judgement this module has no basis to
#: make and guessing wrong understates a disclosure.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", ""})


def _is_remote_resolver(endpoint: str) -> bool:
    """Whether the configured resolver is someone else's."""
    if not endpoint:
        return False
    return _host_of(endpoint) not in _LOCAL_HOSTS


def _host_of(url: str) -> str:
    """The host part of a URL, without scheme, port, path or brackets.

    The port has to come off before comparison, or `127.0.0.1:5353` — an
    operator running their own resolver on a non-default port — reads as a
    third party. Stripping it needs the IPv6 bracket form handled first, since
    an IPv6 literal is full of the colon the split would otherwise key on.
    """
    remainder = url.split("://", 1)[-1]
    host = remainder.split("/", 1)[0]

    if host.startswith("["):
        # [::1]:5353 → ::1
        return host[1:].split("]", 1)[0]

    # Only strip a trailing :port. A bare IPv6 literal has several colons and
    # no port, and cutting at the first one would mangle it.
    if host.count(":") == 1:
        host = host.split(":", 1)[0]

    return host
