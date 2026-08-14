"""How the investigation got from its seeds to its findings (§48).

Every other view in this platform answers "what did we find". This one answers
"how did we get here", and the difference matters because a finding an operator
cannot retrace is a finding they can only accept or reject wholesale. §18 gave
provenance for a single claim — *why is this edge here* — and that is the right
tool when someone doubts one line. §48 is the other question: *what did this
run actually do*, from the operator's own inputs outward.

The chain the prompt asks for is:

    seed → source → evidence → entity → onward research

and each arrow is a real link in stored state rather than a narrative:

**seed → source.** A seed is what the operator supplied. Sources are the
collectors that ran. The link between them is which collector could act on
that seed at all — a handle feeds the username collector, a domain feeds the
domain collector — so a seed with no reachable collector is visible as a dead
input rather than silently doing nothing.

**source → evidence.** Recorded directly: every evidence record names the
collector that produced it.

**evidence → entity.** Recorded directly: every entity cites the evidence
behind it.

**entity → onward research.** The expansion decisions §27 already made. This
is the branch an operator most needs to see, because it is where the run chose
what to do with what it found, and a run that pruned forty leads is a different
object from one that only ever found three.

One property governs the whole module: **the tree shows the run's own work, not
a reconstruction of what it should have done.** Where a link cannot be
established from stored state, it is reported as unattributed rather than
guessed at. A plausible-looking chain that the run did not actually follow
would be worse than no tree, because it would be indistinguishable from a real
one and would let an operator vouch for reasoning that never happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.models import Seed, SourceReliability


class BranchKind(StrEnum):
    """What one node of the investigation tree represents.

    These are the stages of the prompt's own chain, named so an operator
    reading the tree sees the same vocabulary the architecture uses.
    """

    #: Something the operator supplied.
    SEED = "seed"
    #: A collector that ran.
    SOURCE = "source"
    #: An observation a collector produced.
    EVIDENCE = "evidence"
    #: A thing the observations resolved to.
    ENTITY = "entity"
    #: A decision about what to look at next.
    LEAD = "lead"


@dataclass(slots=True)
class Branch:
    """One step in how the investigation got somewhere.

    `children` is the onward chain. `detail` carries whatever that stage's own
    vocabulary needs — a collector's name, an evidence value, a prune reason —
    because a schema wide enough for all five kinds would be mostly empty
    columns, and this is a display structure rather than a stored one.
    """

    kind: BranchKind
    label: str
    detail: str = ""
    #: Where this stands, for a reader scanning rather than reading. Kept as a
    #: small vocabulary rather than free text so a renderer can colour it.
    note: str = ""
    children: list[Branch] = field(default_factory=list)
    #: How firmly this step is held, where that means anything.
    confidence: float | None = None
    #: What produced this, when it is worth naming separately from the label.
    evidence_ids: tuple[str, ...] = ()

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def size(self) -> int:
        """This branch and everything under it."""
        return 1 + sum(child.size for child in self.children)

    def add(self, branch: Branch) -> Branch:
        """Attach a child and return it, so callers can keep building down."""
        self.children.append(branch)
        return branch

    def describe(self) -> str:
        parts = [f"{self.kind.value}: {self.label}"]
        if self.detail:
            parts.append(self.detail)
        return " — ".join(parts)


@dataclass(slots=True)
class InvestigationTree:
    """The whole route from seeds to findings.

    `unattributed` is as important as `roots`. Evidence that cannot be traced
    to any seed is not a rendering inconvenience — it means something entered
    the investigation by a path the tree cannot show, and hiding it would let
    the tree claim a completeness it does not have.
    """

    roots: list[Branch] = field(default_factory=list)
    #: Evidence no seed can account for, as source-name → count.
    unattributed: dict[str, int] = field(default_factory=dict)
    #: Seeds nothing could act on. A dead input, visible rather than silent.
    barren_seeds: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(root.size for root in self.roots)

    @property
    def unattributed_count(self) -> int:
        return sum(self.unattributed.values())

    @property
    def is_complete(self) -> bool:
        """Whether every observation can be traced back to an input."""
        return not self.unattributed

    def describe(self) -> str:
        """The line a reader sees first."""
        if not self.roots:
            return "no seeds — this investigation has no route to show"

        line = f"{len(self.roots)} seed(s), {self.size} step(s)"
        if self.unattributed:
            line += (
                f" · {self.unattributed_count} observation(s) no seed accounts for"
            )
        return line

    def caveat(self) -> str:
        """What the tree can and cannot vouch for."""
        if not self.is_complete:
            return (
                "Some observations could not be traced to a seed. The tree "
                "shows the route it can establish from stored state, not a "
                "reconstruction of what the run may have done."
            )
        return (
            "This is the route the run recorded, not a justification of it. "
            "A step appearing here means it happened, not that it was right."
        )


#: Which collectors a seed of each type can actually start.
#:
#: This is the one link in the chain that stored state does not record: an
#: evidence record names its collector but not which seed set it going. Rather
#: than guess, the mapping declares what each seed type can reach, and evidence
#: from a collector no seed could have started is reported as unattributed.
#:
#: Keyed by seed type value so it stays readable beside the SeedType enum
#: without importing collector internals — the tree is a view, and a view that
#: imported the collector registry would couple display to execution.
COLLECTORS_FOR_SEED: dict[str, frozenset[str]] = {
    "username": frozenset({"username", "github"}),
    "email": frozenset({"username", "github"}),
    "full_name": frozenset({"username", "website"}),
    "known_alias": frozenset({"username", "github"}),
    "domain": frozenset({"domain", "website"}),
    "website": frozenset({"website", "domain"}),
    "public_social_profile": frozenset({"website", "github", "username"}),
    "public_document": frozenset({"document", "website"}),
    "image": frozenset({"visual"}),
    "company": frozenset({"website", "username"}),
    "school": frozenset({"website", "username"}),
    "city": frozenset({"website"}),
    "country": frozenset({"website"}),
}


def collectors_for(seed: Seed) -> frozenset[str]:
    """Which collectors this seed could have started.

    An unknown seed type reaches nothing rather than everything. Defaulting to
    the full roster would attribute every observation to every seed, which
    would make the tree look complete precisely when it understands least.
    """
    return COLLECTORS_FOR_SEED.get(seed.seed_type.value, frozenset())


#: How reliable a source has to be before the tree stops flagging it. Not a
#: judgement about the finding — §9's own reliability scale already made that
#: call — but a reader tracing a route needs to see where it passed through
#: something thin.
_THIN_RELIABILITY: frozenset[SourceReliability] = frozenset(
    {SourceReliability.LOW}
)


def reliability_note(reliability: SourceReliability) -> str:
    """A short mark for a source worth noticing while tracing."""
    return "low-reliability source" if reliability in _THIN_RELIABILITY else ""
