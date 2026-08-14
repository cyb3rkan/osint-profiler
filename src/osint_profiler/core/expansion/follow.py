"""Turning a followed lead into the seed a collector can work from.

The expansion engine decides what is worth following. Until now nothing acted
on that decision: the plan named its leads, the phase reported the count, and
the run ended having collected exactly what the operator's own seeds produced.
DEEP and STANDARD came out identical for that reason — a deeper ceiling over a
pipeline that never took a second hop changes nothing.

This is the missing step. A lead is a thing to look at; a seed is what the
collectors read. Converting between them is the whole job here, and the
conversion is deliberately narrow.

**Not every lead becomes a seed.** `FETCH_URL`, `SEARCH`, and `IMAGE` are
excluded. A URL fetch is a collector instruction rather than an identifier, a
search query is a question rather than a fact about the subject, and an image
lead points at a file already in hand. Feeding any of those back as a seed
would make the run treat its own question as an established identity — which
is how an investigation ends up confirming what it went looking for.

**A derived seed never joins the operator's seed list.** `Seed` carries no
provenance field, so a derived one written onto the investigation would be
indistinguishable from something the operator asserted — and the seed list is
what every later run, and the strength gate, reads as ground truth. These seeds
live for one collector pass and are then discarded; what survives is the
evidence they produced, which cites its own source. The provenance an operator
needs is reported as a run note instead, where it belongs to the hop rather
than to the subject.
"""

from __future__ import annotations

from uuid import uuid4

from osint_profiler.core.expansion.model import Lead, LeadKind
from osint_profiler.core.models import Seed, SeedType

#: Which lead kinds name something a collector can treat as an identifier.
#: The absent kinds are absent on purpose — see the module docstring.
SEED_TYPE_BY_LEAD: dict[LeadKind, SeedType] = {
    LeadKind.USERNAME: SeedType.USERNAME,
    LeadKind.DOMAIN: SeedType.DOMAIN,
    LeadKind.PROFILE: SeedType.PUBLIC_SOCIAL_PROFILE,
    LeadKind.DOCUMENT: SeedType.PUBLIC_DOCUMENT,
}


def seed_from_lead(lead: Lead) -> Seed | None:
    """The seed a followed lead becomes, or None when it becomes nothing.

    Returning None rather than raising: a lead kind with no seed form is an
    ordinary outcome of expansion, not an error, and a caller forced to catch
    exceptions for the ordinary case will end up catching real ones with it.
    """
    seed_type = SEED_TYPE_BY_LEAD.get(lead.kind)
    if seed_type is None:
        return None

    target = lead.target.strip()
    if not target:
        return None

    return Seed(id=str(uuid4()), seed_type=seed_type, value=target)


def describe_hop(lead: Lead) -> str:
    """Where a followed lead came from, in a line an operator can read."""
    hop = lead.depth if lead.depth else 1
    origin = lead.origin.strip()
    where = f" — {origin}" if origin else ""
    return f"hop {hop}: {lead.kind.value} {lead.target}{where}"
