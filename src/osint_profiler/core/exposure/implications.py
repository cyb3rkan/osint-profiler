"""What a public exposure means for the person it describes (§46).

§45 counts what is findable. This module answers the question a reader asks
immediately afterwards — *so what?* — and that question has a safe answer and
a dangerous one that are separated by a single word.

The dangerous answer is a **procedure**: "your employer is public, so a mail
appearing to come from their IT desk citing your team would likely succeed."
That is an attack written in the second person. It carries the same
information whether the reader is the subject or someone hunting them, and
§9's list of forbidden techniques would be defeated by a module that describes
them fluently as long as it declines to run them. §46's own last line —
*actual exploitation yok* — is not only about executing; a text plan is the
exploitation step that happens in someone's head.

The safe answer is a **consequence with a remedy**: "your employer is readable
from a public profile, so a stranger can open a conversation already knowing
where you work. Messages that lead with correct details about you are not
therefore trustworthy." That tells the subject what changed about their world
and what to do differently. It is useless as a plan because it names no
pretext, no channel, and no sequence — it names a fact and a habit.

Every implication in this module is built to the second shape. Concretely:

**An implication is derived from evidence, never invented.** Each one is
triggered by scored dimensions from §45, and it inherits their evidence ids.
An implication citing nothing would be the platform speculating about a
person's life, which is what §16 exists to stop.

**Nothing is predicted.** No likelihood, no "attackers will", no ranking of
which implication is most dangerous. Those numbers would be fabricated — the
platform has never met this person and knows nothing about who is looking at
them — and a fabricated number is more persuasive than an honest sentence.

**The remedy belongs to the subject.** Each implication carries guidance the
person can act on themselves, phrased as something to do rather than something
to fear. Where the honest answer is "this cannot be undone, so know it about
yourself", it says that instead of inventing a fix.

**Combinations are the real finding.** One public fact is rarely the story.
A name plus an employer plus a reused handle is what turns scattered records
into a profile, and implications keyed on more than one dimension are how that
gets said. This is also where the module is most exposed to the failure above,
so combination text stays at the level of "these link together", never at the
level of what the linkage enables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from osint_profiler.core.exposure.model import Dimension


class ImplicationKind(StrEnum):
    """What sort of consequence an implication describes.

    These name what a *reader* can conclude, not what an adversary can do.
    The distinction is load-bearing and easy to lose: `CONTACTABILITY` is
    "people can reach you knowing who you are", which is a fact about the
    subject's world. A kind called `PHISHING_RISK` would be a fact about an
    attack, and once such a kind existed something would have to populate it.

    §46 lists five example implications. They are honoured here by what they
    are *about* — being reachable, being correlatable, being locatable — with
    the technique names dropped, because the technique is the part that turns
    a self-assessment into a briefing.
    """

    #: Strangers can start a conversation already holding true details.
    CONTACTABILITY = "contactability"
    #: Separate accounts can be tied to one person.
    CORRELATION = "correlation"
    #: A real name is attached to online activity.
    ATTRIBUTION = "attribution"
    #: Roughly where the person is can be worked out from public statements.
    LOCATABILITY = "locatability"
    #: Public facts overlap with what account recovery treats as private.
    RECOVERY_SURFACE = "recovery_surface"
    #: What was published stays legible after the person moves on.
    PERSISTENCE = "persistence"


@dataclass(frozen=True, slots=True)
class Implication:
    """One consequence of what was found, with what to do about it.

    `evidence_ids` is inherited from the dimensions that triggered this, so a
    reader can walk from a sentence about their life back to the specific
    record that produced it. An implication that cannot be traced back is
    indistinguishable from an assertion about a person, and the platform does
    not make those.
    """

    kind: ImplicationKind
    #: What is now true, phrased as an observation about the world.
    consequence: str
    #: What the subject can do. Never "so an attacker could…".
    guidance: str
    #: Which §45 dimensions produced this.
    dimensions: tuple[Dimension, ...]
    evidence_ids: tuple[str, ...] = ()

    @property
    def is_supported(self) -> bool:
        """Whether observed evidence backs this."""
        return bool(self.evidence_ids)

    @property
    def is_combination(self) -> bool:
        """Whether this arises from several facts rather than one.

        Worth distinguishing in output: a combination is usually the finding a
        subject has not thought about, because each part of it looked harmless
        on its own.
        """
        return len(self.dimensions) > 1

    def describe(self) -> str:
        return f"{self.kind.value}: {self.consequence}"


@dataclass(slots=True)
class ImplicationReport:
    """Everything one run's findings imply for the subject.

    Deliberately has no total, no score and no ordering by severity. A ranked
    list would answer "which of these is worst", and the platform cannot know
    that — it depends entirely on the person's circumstances, which it has no
    access to and should not guess at.
    """

    implications: list[Implication] = field(default_factory=list)
    #: True when §45 found too little to read as a picture. Carried through
    #: because implications drawn from a thin run are about the fragment that
    #: was collected, not about the person.
    is_conclusive: bool = True

    @property
    def combinations(self) -> list[Implication]:
        """Implications arising from several facts linking together."""
        return [item for item in self.implications if item.is_combination]

    def of_kind(self, kind: ImplicationKind) -> list[Implication]:
        return [item for item in self.implications if item.kind is kind]

    def __len__(self) -> int:
        return len(self.implications)

    def describe(self) -> str:
        """The line a reader sees first."""
        if not self.implications:
            return (
                "nothing found in this run carries an implication worth "
                "stating"
            )

        line = f"{len(self.implications)} implication(s) of what is public"
        if self.combinations:
            line += f", {len(self.combinations)} from facts that link together"
        if not self.is_conclusive:
            line += " — drawn from a partial picture"
        return line

    def caveat(self) -> str:
        """What these implications are, and what they are not.

        Printed wherever they are, for the same reason §45's caveat is: the
        sentence is what stops a list of consequences from being read as a
        list of threats.
        """
        return (
            "These describe what public information makes possible for anyone, "
            "not predictions about what will happen to you. Nothing here is a "
            "measure of danger, and none of it can be acted on by the platform."
        )
