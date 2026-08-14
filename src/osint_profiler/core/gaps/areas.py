"""The intelligence categories an investigation is expected to cover.

This catalogue is what makes an *unknown* possible. Gaps of the other three
kinds can be derived from what the graph holds — a thin claim is visibly thin.
An unknown cannot: an absent employer looks exactly like an area nobody thought
to look at. Declaring the areas up front is what separates the two.

The catalogue is deliberately short. Every entry here becomes a line in a
report that says "we found nothing", and a catalogue of forty areas produces a
report whose gaps section is mostly noise about things nobody expected to find.
Each area below is something the existing collectors can genuinely populate.

Priorities describe the effect on the *investigation*, not how interesting the
fact is. Identity anchors rank highest because everything downstream depends on
them: an investigation that cannot tie its findings to one person has a problem
no amount of technical footprint will fix.
"""

from __future__ import annotations

from osint_profiler.core.gaps.model import GapPriority, IntelligenceArea
from osint_profiler.core.graph.model import RelationType

#: The areas an investigation is expected to reach, and what would fill each.
#:
#: Relations are named by their stored string rather than the enum so that this
#: stays readable next to a report, and so an area can name a relation the
#: graph does not yet emit without breaking.
DEFAULT_AREAS: tuple[IntelligenceArea, ...] = (
    IntelligenceArea(
        name="identity",
        relations=frozenset({RelationType.USES_ALIAS.value}),
        priority=GapPriority.HIGH,
        suggestion="Add a username or known-alias seed to anchor the identity.",
    ),
    IntelligenceArea(
        name="digital_presence",
        relations=frozenset(
            {RelationType.OWNS_PROFILE.value, RelationType.OWNS_WEBSITE.value}
        ),
        priority=GapPriority.HIGH,
        suggestion="Run the username collector to find public profiles.",
    ),
    IntelligenceArea(
        name="employment",
        relations=frozenset({RelationType.CLAIMS_EMPLOYER.value}),
        priority=GapPriority.MEDIUM,
        suggestion="Check public professional profiles and company pages.",
    ),
    IntelligenceArea(
        name="education",
        relations=frozenset({RelationType.CLAIMS_EDUCATION.value}),
        priority=GapPriority.MEDIUM,
        suggestion="Check public institution pages and profile biographies.",
    ),
    IntelligenceArea(
        name="location",
        relations=frozenset({RelationType.CLAIMS_LOCATION.value}),
        priority=GapPriority.MEDIUM,
        suggestion="Check profile metadata for a stated city or country.",
    ),
    IntelligenceArea(
        name="technical_footprint",
        relations=frozenset(
            {RelationType.USES_TECHNOLOGY.value, RelationType.CREATED.value}
        ),
        priority=GapPriority.LOW,
        suggestion="Run the GitHub collector against a known handle.",
    ),
    IntelligenceArea(
        name="domains",
        relations=frozenset({RelationType.OWNS_DOMAIN.value}),
        priority=GapPriority.LOW,
        suggestion="Run the domain collector against any known personal domain.",
    ),
    IntelligenceArea(
        name="contact",
        relations=frozenset({RelationType.HAS_EMAIL.value}),
        priority=GapPriority.LOW,
        suggestion="Check public contact pages and commit metadata.",
    ),
    IntelligenceArea(
        name="publications",
        relations=frozenset({RelationType.AUTHORED.value}),
        priority=GapPriority.LOW,
        suggestion="Search for public articles, papers or conference material.",
    ),
    IntelligenceArea(
        name="affiliations",
        relations=frozenset(
            {RelationType.MEMBER_OF.value, RelationType.ATTENDED.value}
        ),
        priority=GapPriority.LOW,
        suggestion="Check public organization membership and event listings.",
    ),
)


def area_for_relation(
    relation: str, areas: tuple[IntelligenceArea, ...] = DEFAULT_AREAS
) -> IntelligenceArea | None:
    """Return the area a relation populates, if any.

    Relations outside the catalogue — `SAME_AS`, `LINKS_TO`, `RESOLVES_TO` —
    return None on purpose. They are structural: they connect the graph rather
    than telling an operator anything about the subject, so a thin one is not
    an intelligence gap worth a line in a report.
    """
    name = relation.strip().lower()
    for area in areas:
        if name in area.relations:
            return area
    return None
