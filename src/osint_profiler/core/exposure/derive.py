"""Deriving implications from what §45 scored.

The derivation is a declared table rather than generated prose, and that is the
design decision this module exists to make. A model asked "what does this
exposure mean for the subject" writes fluent, plausible, escalating text — and
the direction it escalates in is toward specificity about how someone would use
the information, because that is what makes such text feel insightful. There
would be no reliable way to catch it, since every sentence would be new.

A table cannot escalate. Every sentence a run can print is visible here, was
written once, and is reviewable in one sitting. That property is worth more
than variety: these implications are the same for everyone precisely because
they follow from the facts rather than from the person.

Rules are keyed on §45 dimensions. A rule fires only when all of its
dimensions were actually scored, so nothing is said about a subject on the
strength of what a run failed to look at. Evidence ids are inherited from the
triggering dimensions, which is what lets a reader walk from a sentence about
their life back to the record that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass

from osint_profiler.core.exposure.implications import (
    Implication,
    ImplicationKind,
    ImplicationReport,
)
from osint_profiler.core.exposure.model import Dimension, ExposureReport


@dataclass(frozen=True, slots=True)
class Rule:
    """One implication and the findings that trigger it.

    `requires` is a conjunction: every dimension must have been scored. A
    disjunctive rule would fire on a partial match and then describe a
    situation that was not observed — the combination rules are exactly where
    that would matter most, since their whole claim is that several things are
    true at once.
    """

    kind: ImplicationKind
    requires: frozenset[Dimension]
    consequence: str
    guidance: str


#: Every implication the platform can state, and what has to be found first.
#:
#: Read these as consequences with remedies. None names a technique, a channel
#: or a sequence of steps; each says what became possible for anyone and what
#: the subject can do about it. Where nothing can be done, the guidance says
#: to know it rather than inventing a fix — an unactionable truth stated
#: plainly is more useful than an actionable-sounding one that is wrong.
RULES: tuple[Rule, ...] = (
    # --- Single-dimension implications -----------------------------------
    Rule(
        kind=ImplicationKind.ATTRIBUTION,
        requires=frozenset({Dimension.IDENTITY}),
        consequence=(
            "your real name is readable from public sources, so activity "
            "under it can be attributed to you by anyone who looks"
        ),
        guidance=(
            "Decide deliberately which activity you want carrying your legal "
            "name. Where you would rather it did not, a separate handle with "
            "no shared details is the thing that keeps them apart."
        ),
    ),
    Rule(
        kind=ImplicationKind.CORRELATION,
        requires=frozenset({Dimension.HANDLE_REUSE}),
        consequence=(
            "the same handle appears across platforms, so accounts you may "
            "think of as separate can be read as one person's"
        ),
        guidance=(
            "Accounts you want kept apart need distinct handles. Note that "
            "renaming going forward does not unlink what has already been "
            "archived — the older the reuse, the less reversible it is."
        ),
    ),
    Rule(
        kind=ImplicationKind.CONTACTABILITY,
        requires=frozenset({Dimension.AFFILIATION}),
        consequence=(
            "where you work or studied is stated publicly, so a stranger can "
            "open a conversation already knowing it"
        ),
        guidance=(
            "Treat correct details about you as no evidence of who is "
            "writing. Knowing your employer is not proof of belonging to it, "
            "and it is worth verifying unexpected approaches through a "
            "channel you chose rather than one you were given."
        ),
    ),
    Rule(
        kind=ImplicationKind.LOCATABILITY,
        requires=frozenset({Dimension.LOCATION}),
        consequence=(
            "a place associated with you is stated publicly, so roughly "
            "where you are is not private"
        ),
        guidance=(
            "Review whether the profiles stating it need to. A city on a "
            "professional profile is often a deliberate trade; the same city "
            "on an account you use for something unrelated usually is not."
        ),
    ),
    Rule(
        kind=ImplicationKind.PERSISTENCE,
        requires=frozenset({Dimension.WORK}),
        consequence=(
            "work published under your identity stays legible and dated long "
            "after you have moved on from it"
        ),
        guidance=(
            "Worth knowing rather than fixing: published work is usually "
            "mirrored and archived, so removing the original rarely removes "
            "the record. What remains in your control is what you attach your "
            "identity to next."
        ),
    ),
    Rule(
        kind=ImplicationKind.CONTACTABILITY,
        requires=frozenset({Dimension.PRESENCE}),
        consequence=(
            "you maintain public web surfaces, so there is a documented way "
            "to reach you and a record of what you have said"
        ),
        guidance=(
            "Check what the registration and page details behind those "
            "surfaces disclose — contact fields and site footers commonly "
            "carry more than their owner remembers putting there."
        ),
    ),
    # --- Combination implications ----------------------------------------
    # These are the findings a subject has usually not considered, because
    # each part looked harmless alone. They stay at the level of "these link
    # together": what the linkage would let someone do is the sentence this
    # module refuses to write.
    Rule(
        kind=ImplicationKind.CORRELATION,
        requires=frozenset({Dimension.IDENTITY, Dimension.HANDLE_REUSE}),
        consequence=(
            "your real name and a reused handle are both public, so the "
            "handle resolves to you and everything it has posted resolves "
            "with it"
        ),
        guidance=(
            "This is the link worth breaking first if any of those accounts "
            "were meant to be unconnected to your name. Breaking it means a "
            "new handle, not a renamed one."
        ),
    ),
    Rule(
        kind=ImplicationKind.RECOVERY_SURFACE,
        requires=frozenset({Dimension.IDENTITY, Dimension.LOCATION}),
        consequence=(
            "your name and a place associated with you are both public, and "
            "details of that kind are what account recovery questions have "
            "historically treated as private"
        ),
        guidance=(
            "Where a service still offers knowledge-based recovery, its "
            "questions are answerable from public sources for you. Prefer "
            "recovery methods based on something you hold — an authenticator "
            "or a security key — over something you know."
        ),
    ),
    Rule(
        kind=ImplicationKind.CONTACTABILITY,
        requires=frozenset({Dimension.IDENTITY, Dimension.AFFILIATION}),
        consequence=(
            "your name and your organisation are both public and connected, "
            "so someone can address you correctly by both without having met "
            "you"
        ),
        guidance=(
            "The practical consequence is that correctness proves nothing "
            "about a sender. Requests arriving with accurate details about "
            "you deserve the same verification as ones without them."
        ),
    ),
    Rule(
        kind=ImplicationKind.ATTRIBUTION,
        requires=frozenset({Dimension.HANDLE_REUSE, Dimension.WORK}),
        consequence=(
            "a reused handle is attached to published work, so that handle "
            "carries a dated, public history wherever else it appears"
        ),
        guidance=(
            "Worth knowing when deciding where to use it next: the handle now "
            "arrives somewhere carrying everything it has already done."
        ),
    ),
)


def derive_implications(exposure: ExposureReport) -> ImplicationReport:
    """State what an exposure report means for its subject.

    Only dimensions that were actually scored can trigger a rule. A dimension
    §45 listed as unexamined says nothing about the subject — it says the run
    did not look — and drawing an implication from it would turn a gap in
    collection into a claim about a person.
    """
    scored = {item.dimension: item for item in exposure.scored}

    report = ImplicationReport(is_conclusive=exposure.is_conclusive)

    for rule in RULES:
        if not rule.requires <= scored.keys():
            continue

        evidence: set[str] = set()
        for dimension in rule.requires:
            evidence.update(scored[dimension].evidence_ids)

        report.implications.append(
            Implication(
                kind=rule.kind,
                consequence=rule.consequence,
                guidance=rule.guidance,
                dimensions=tuple(sorted(rule.requires)),
                evidence_ids=tuple(sorted(evidence)),
            )
        )

    return report
