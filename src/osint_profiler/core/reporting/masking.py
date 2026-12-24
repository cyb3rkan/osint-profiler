"""Withholding what an export does not need to carry (§49, §52).

An export is the moment intelligence stops being local. §6 keeps everything on
the operator's machine right up until someone runs this command, and from there
the file travels — into a ticket, an email, a client's shared drive. Whatever
this module leaves intact is what travels.

The instinct is to redact the obvious identifiers and call it done. That gets
the threat model backwards. §49 asks for masking *options*, which means the
choice of what to withhold belongs to the operator, and the job here is to make
each choice honest rather than to pick one:

**A masked field must still be visibly present.** Deleting an email and leaving
an email produce the same JSON to a reader who does not know the schema — one
says "no contact was found", the other says "contact was found and withheld".
Those are opposite intelligence findings, so masking replaces the value and
leaves the key, and every masked value carries a marker saying so.

**Masking is not anonymisation.** A report whose emails are starred but whose
graph still names the subject, their employer and their city identifies them
completely. Pretending otherwise is worse than not masking, because it invites
sharing the file more widely than its contents warrant. So the export states
what its masking does and does not accomplish, and that sentence travels in the
file itself rather than in this docstring.

**Raw values are dropped before normalised ones.** §17 asks for raw source text
to be kept to a minimum, and raw is where incidental personal data hides — a
scraped page carrying a phone number nothing asked for. The normalised value is
what the platform actually reasons over, so dropping raw costs the reader very
little and removes the bulk of what was never wanted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

#: What replaces a withheld value. Distinct from an empty string and from null
#: so a reader can tell "withheld" from "not found" without the schema.
MASK_MARKER = "[masked]"

_EMAIL = re.compile(r"([^@\s]+)@([^@\s]+)")


class MaskPolicy(StrEnum):
    """How much of an export's content to withhold.

    Three levels rather than a set of per-field switches. Switches read as
    flexibility but produce exports whose coverage nobody can state — a file
    masked with an arbitrary combination needs its own explanation, and the
    person receiving it has none.
    """

    #: Nothing withheld. The default, because an export whose contents differ
    #: silently from the local investigation is a worse trap than a full one.
    NONE = "none"
    #: Contact details partially withheld, raw source text dropped. The subject
    #: remains identifiable — this reduces incidental spill, not identity.
    STANDARD = "standard"
    #: Contact details fully withheld, raw text dropped, source URLs reduced to
    #: their host. Identity still travels through names and relations.
    STRICT = "strict"

    @property
    def masks_contact(self) -> bool:
        """Whether contact values are withheld at all."""
        return self is not MaskPolicy.NONE

    @property
    def drops_raw(self) -> bool:
        """Whether raw source text is dropped in favour of normalised values."""
        return self is not MaskPolicy.NONE

    @property
    def reduces_urls(self) -> bool:
        """Whether source URLs keep only their host.

        A full URL is often the finding — a profile path names the account it
        was found at. Reducing it costs real intelligence, so only STRICT does.
        """
        return self is MaskPolicy.STRICT


@dataclass(frozen=True, slots=True)
class MaskingNote:
    """What a policy did, in words the recipient of the file can read.

    Travels in the export rather than being printed by the CLI. The person who
    runs the command is rarely the person who opens the file later, and a
    caveat that stays in the terminal does not reach them.
    """

    policy: MaskPolicy
    applied: tuple[str, ...]
    #: Stated in every export, including unmasked ones. Masking narrows what
    #: spills; it never makes a report anonymous, and a file that implies
    #: otherwise gets shared further than its contents justify.
    limitation: str = (
        "Masking withholds specific values. It does not anonymise this "
        "report: names, relations, locations and employers remain, and they "
        "identify the subject. Handle this file at the sensitivity of its "
        "unmasked contents."
    )


def describe(policy: MaskPolicy) -> MaskingNote:
    """State what a policy withholds, for the export to carry."""
    if policy is MaskPolicy.NONE:
        return MaskingNote(policy=policy, applied=())

    applied = [
        "raw source text dropped",
        "contact values partially withheld",
        "claims the critic faulted withheld",
    ]
    if policy.reduces_urls:
        applied[1] = "contact values withheld"
        applied.append("source URLs reduced to host")

    return MaskingNote(policy=policy, applied=tuple(applied))


def mask_value(value: str, *, policy: MaskPolicy, data_type: str) -> str:
    """Withhold a value if its type warrants it under `policy`.

    Dispatches on the evidence's own type rather than sniffing the string for
    things that look like emails. Sniffing produces both errors in the
    directions that matter: it masks a username containing an @ that was the
    finding, and it misses a phone number written in a format the pattern did
    not anticipate. The platform already classified this data on the way in,
    and that classification is more reliable than a regex over the result.
    """
    if not policy.masks_contact or not value:
        return value

    if data_type == "email":
        return _mask_email(value, policy)
    if data_type in _CONTACT_TYPES:
        return MASK_MARKER
    return value


#: Evidence types whose values are contact details. Kept narrow deliberately:
#: masking a value that was not contact data costs a finding and buys nothing,
#: so anything not listed here travels intact.
_CONTACT_TYPES = frozenset({"email", "phone", "contact"})


def _mask_email(value: str, policy: MaskPolicy) -> str:
    """Withhold an address, keeping its domain under STANDARD.

    The domain is usually the intelligence — `@company.com` establishes
    employment, `@university.edu` establishes enrolment — while the local part
    is what makes the address contactable. STANDARD keeps the finding and drops
    the reachability. STRICT keeps neither, since a domain plus a name is often
    enough to reconstruct the address.
    """
    if policy.reduces_urls:  # STRICT
        return MASK_MARKER

    match = _EMAIL.search(value)
    if match is None:
        return MASK_MARKER
    return f"{MASK_MARKER}@{match.group(2)}"


def mask_url(url: str | None, *, policy: MaskPolicy) -> str | None:
    """Reduce a source URL to its host under STRICT.

    Returns None unchanged. An absent URL is a real fact about evidence — §18
    and §22 both rely on knowing which observations can be traced back — and
    inventing a masked placeholder for one would make unciteable evidence look
    withheld instead.
    """
    if url is None or not policy.reduces_urls:
        return url

    match = re.match(r"(https?://[^/?#]+)", url)
    if match is None:
        return MASK_MARKER
    return f"{match.group(1)}/{MASK_MARKER}"
