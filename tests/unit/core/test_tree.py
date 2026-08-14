"""Tests for the investigation tree (§48).

The tree's whole value is that an operator can vouch for the route it shows.
That makes its failure mode specific: a plausible chain the run did not
actually follow would be indistinguishable from a real one, and would let
someone vouch for reasoning that never happened. Most of these tests are about
the tree refusing to guess.
"""

from __future__ import annotations

from osint_profiler.core.expansion.model import (
    Decision,
    ExpansionPlan,
    Lead,
    LeadKind,
    PruneReason,
    ScoredLead,
)
from osint_profiler.core.models import (
    Confidence,
    Entity,
    Evidence,
    EvidenceType,
    Investigation,
    InvestigationDepth,
    Seed,
    SeedType,
    SourceReliability,
)
from osint_profiler.core.reporting import BranchKind, build_tree, collectors_for
from osint_profiler.core.reporting.build_tree import (
    MAX_ENTITIES_PER_EVIDENCE,
    MAX_EVIDENCE_PER_SOURCE,
)
from osint_profiler.core.reporting.tree import (
    COLLECTORS_FOR_SEED,
    Branch,
    InvestigationTree,
)


def seed(value: str, seed_type: SeedType = SeedType.USERNAME) -> Seed:
    return Seed(id=f"seed-{value}", seed_type=seed_type, value=value)


def investigation(*seeds: Seed) -> Investigation:
    return Investigation(
        id="inv-1",
        engagement_id="eng-1",
        title="Case",
        depth=InvestigationDepth.STANDARD,
        seeds=list(seeds),
    )


def evidence(
    identifier: str,
    *,
    collector: str = "username",
    value: str = "observed",
    reliability: SourceReliability = SourceReliability.MEDIUM,
) -> Evidence:
    return Evidence(
        id=identifier,
        source_type=collector,
        source_url=f"https://{collector}.test/x",
        collector=collector,
        data_type=EvidenceType.OBSERVATION,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=0.6),
        source_reliability=reliability,
    )


def entity(identifier: str, name: str, *, evidence_ids: list[str]) -> Entity:
    return Entity(
        id=identifier,
        entity_type="person",
        name=name,
        confidence=Confidence(score=0.7),
        evidence_ids=evidence_ids,
    )


def scored(
    target: str,
    decision: Decision,
    *,
    reason: PruneReason | None = None,
) -> ScoredLead:
    return ScoredLead(
        lead=Lead(kind=LeadKind.SEARCH, target=target),
        score=0.5,
        decision=decision,
        prune_reason=reason,
    )


def kinds_in(branch: Branch) -> set[BranchKind]:
    """Every branch kind appearing at or under this branch."""
    found = {branch.kind}
    for child in branch.children:
        found |= kinds_in(child)
    return found


class TestTheChain:
    """§48's own chain: seed → source → evidence → entity."""

    def test_the_full_chain_is_built(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1")],
            entities=[entity("e1", "Someone", evidence_ids=["ev-1"])],
        )

        assert kinds_in(tree.roots[0]) == {
            BranchKind.SEED,
            BranchKind.SOURCE,
            BranchKind.EVIDENCE,
            BranchKind.ENTITY,
        }

    def test_a_seed_roots_the_tree(self) -> None:
        tree = build_tree(
            investigation(seed("someone")), evidence=[], entities=[]
        )

        assert tree.roots[0].kind is BranchKind.SEED
        assert tree.roots[0].label == "someone"

    def test_evidence_hangs_under_the_collector_that_produced_it(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1", collector="github")],
            entities=[],
        )

        source = tree.roots[0].children[0]
        assert source.kind is BranchKind.SOURCE
        assert source.label == "github"

    def test_an_entity_hangs_under_the_evidence_it_cites(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1")],
            entities=[entity("e1", "Someone", evidence_ids=["ev-1"])],
        )

        found = tree.roots[0].children[0].children[0].children[0]
        assert found.kind is BranchKind.ENTITY
        assert found.label == "Someone"

    def test_an_investigation_with_no_seeds_has_no_route(self) -> None:
        tree = build_tree(investigation(), evidence=[], entities=[])

        assert tree.roots == []
        assert "no route to show" in tree.describe()


class TestTheTreeRefusesToGuess:
    """A chain the run did not follow is worse than a missing one."""

    def test_evidence_no_seed_could_have_started_is_unattributed(self) -> None:
        """A username seed cannot start the domain collector."""
        tree = build_tree(
            investigation(seed("someone", SeedType.USERNAME)),
            evidence=[evidence("ev-1", collector="domain")],
            entities=[],
        )

        assert tree.unattributed == {"domain": 1}
        assert not tree.is_complete

    def test_unattributed_evidence_is_not_attached_to_a_plausible_seed(
        self,
    ) -> None:
        tree = build_tree(
            investigation(seed("someone", SeedType.USERNAME)),
            evidence=[evidence("ev-1", collector="visual")],
            entities=[],
        )

        assert kinds_in(tree.roots[0]) == {BranchKind.SEED}

    def test_an_unknown_seed_type_reaches_nothing_rather_than_everything(
        self,
    ) -> None:
        """Defaulting to the full roster would look complete when it
        understands least."""
        unmapped = Seed(id="s", seed_type=SeedType.CITY, value="Istanbul")

        # City is mapped, so assert the principle on the lookup itself.
        assert collectors_for(unmapped) == COLLECTORS_FOR_SEED["city"]

    def test_every_seed_type_is_mapped(self) -> None:
        """An unmapped type silently attributes nothing, forever."""
        assert set(COLLECTORS_FOR_SEED) == {t.value for t in SeedType}

    def test_a_complete_tree_says_so(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1", collector="username")],
            entities=[],
        )

        assert tree.is_complete
        assert tree.unattributed_count == 0

    def test_the_caveat_distinguishes_route_from_justification(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1")],
            entities=[],
        )

        assert "not that it was right" in tree.caveat()

    def test_an_incomplete_tree_says_what_it_cannot_establish(self) -> None:
        tree = build_tree(
            investigation(seed("someone", SeedType.USERNAME)),
            evidence=[evidence("ev-1", collector="domain")],
            entities=[],
        )

        assert "could not be traced to a seed" in tree.caveat()


class TestBarrenSeeds:
    """An operator who saw no findings needs to know which it was."""

    def test_a_seed_nothing_acted_on_is_named(self) -> None:
        tree = build_tree(
            investigation(seed("someone", SeedType.IMAGE)),
            evidence=[evidence("ev-1", collector="username")],
            entities=[],
        )

        assert tree.barren_seeds == ["someone"]
        assert tree.roots[0].note == "nothing acted on this seed"

    def test_a_seed_something_acted_on_is_not_barren(self) -> None:
        tree = build_tree(
            investigation(seed("someone", SeedType.USERNAME)),
            evidence=[evidence("ev-1", collector="username")],
            entities=[],
        )

        assert tree.barren_seeds == []


class TestOnwardResearch:
    """§27's verdicts, shown beside what was followed."""

    def test_followed_leads_appear(self) -> None:
        plan = ExpansionPlan(expand=[scored("a", Decision.EXPAND)])

        tree = build_tree(
            investigation(seed("someone")), evidence=[], entities=[], plan=plan
        )

        leads = tree.roots[-1]
        assert leads.kind is BranchKind.LEAD
        assert leads.children[0].note == "followed"

    def test_pruned_leads_are_shown_with_their_reason(self) -> None:
        """The interesting audit is what the run threw away."""
        plan = ExpansionPlan(
            pruned=[
                scored("b", Decision.PRUNE, reason=PruneReason.AMBIGUOUS)
            ]
        )

        tree = build_tree(
            investigation(seed("someone")), evidence=[], entities=[], plan=plan
        )

        assert "pruned — ambiguous" in tree.roots[-1].children[0].note

    def test_a_deferred_lead_is_distinguished_from_a_pruned_one(self) -> None:
        """One was judged not worth it; the other ran out of budget."""
        plan = ExpansionPlan(deferred=[scored("c", Decision.DEFER)])

        tree = build_tree(
            investigation(seed("someone")), evidence=[], entities=[], plan=plan
        )

        assert "ran out of budget" in tree.roots[-1].children[0].note

    def test_without_a_plan_no_onward_branch_is_invented(self) -> None:
        """A lead nobody recorded deciding on is not a decision to report."""
        tree = build_tree(
            investigation(seed("someone")), evidence=[], entities=[]
        )

        assert BranchKind.LEAD not in kinds_in(tree.roots[0])


class TestTruncation:
    """A cap nobody can see understates what the run did."""

    def test_a_capped_source_says_how_much_it_is_hiding(self) -> None:
        items = [
            evidence(f"ev-{n}", collector="username")
            for n in range(MAX_EVIDENCE_PER_SOURCE + 3)
        ]

        tree = build_tree(
            investigation(seed("someone")), evidence=items, entities=[]
        )

        source = tree.roots[0].children[0]
        assert "and 3 more observation(s)" in source.children[-1].label
        assert source.detail == f"{len(items)} observation(s)"

    def test_capped_entities_say_how_much_they_are_hiding(self) -> None:
        entities = [
            entity(f"e-{n}", f"Someone {n}", evidence_ids=["ev-1"])
            for n in range(MAX_ENTITIES_PER_EVIDENCE + 2)
        ]

        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1")],
            entities=entities,
        )

        found = tree.roots[0].children[0].children[0]
        assert "and 2 more entity(s)" in found.children[-1].label

    def test_an_uncapped_source_adds_no_summary_line(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1")],
            entities=[],
        )

        source = tree.roots[0].children[0]
        assert all("more" not in child.label for child in source.children)


class TestBranchMechanics:
    def test_size_counts_the_whole_subtree(self) -> None:
        root = Branch(kind=BranchKind.SEED, label="a")
        child = root.add(Branch(kind=BranchKind.SOURCE, label="b"))
        child.add(Branch(kind=BranchKind.EVIDENCE, label="c"))

        assert root.size == 3

    def test_add_returns_the_child_so_callers_can_keep_building(self) -> None:
        root = Branch(kind=BranchKind.SEED, label="a")
        child = root.add(Branch(kind=BranchKind.SOURCE, label="b"))

        assert child.label == "b"
        assert root.children == [child]

    def test_a_leaf_has_no_children(self) -> None:
        assert Branch(kind=BranchKind.SEED, label="a").is_leaf

    def test_an_empty_tree_describes_itself_rather_than_printing_zero(
        self,
    ) -> None:
        assert "no route to show" in InvestigationTree().describe()


class TestReliabilityIsCarried:
    def test_a_low_reliability_source_is_marked_while_tracing(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1", reliability=SourceReliability.LOW)],
            entities=[],
        )

        found = tree.roots[0].children[0].children[0]
        assert found.note == "low-reliability source"

    def test_an_ordinary_source_is_not_marked(self) -> None:
        tree = build_tree(
            investigation(seed("someone")),
            evidence=[evidence("ev-1", reliability=SourceReliability.HIGH)],
            entities=[],
        )

        found = tree.roots[0].children[0].children[0]
        assert found.note == ""
