"""Tests for exposure implications (§46).

The arithmetic here is trivial — a rule fires when its dimensions were scored.
Almost every test below is instead about the text, because the text is the
whole risk: an implication that drifts from "this is now true about your world"
toward "here is how someone would use it" turns a self-assessment into a
briefing, and nothing about the data structures would notice.

So the linguistic guards are treated as unit tests of the module's purpose,
not as style checks.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.exposure import (
    Dimension,
    Implication,
    ImplicationKind,
    ImplicationReport,
    derive_implications,
    score_exposure,
)
from osint_profiler.core.exposure.derive import RULES
from osint_profiler.core.exposure.model import DimensionScore, ExposureReport
from osint_profiler.core.graph.model import NodeType
from osint_profiler.core.graph.service import KnowledgeGraph


def exposure_with(*dimensions: Dimension) -> ExposureReport:
    """An exposure report where exactly these dimensions scored."""
    return ExposureReport(
        dimensions=[
            DimensionScore(
                dimension=dimension,
                score=0.6,
                finding="found",
                evidence_ids=(f"ev-{dimension.value}",),
            )
            for dimension in dimensions
        ],
        unexamined=[d for d in Dimension if d not in dimensions],
        evidence_count=len(dimensions),
    )


def all_text() -> list[str]:
    """Every sentence any run could print, lowered."""
    return [rule.consequence.lower() for rule in RULES] + [
        rule.guidance.lower() for rule in RULES
    ]


class TestWhatImplicationsRefuseToSay:
    """§46's last line is `actual exploitation yok`, and a written plan is
    the exploitation step performed in someone's head."""

    def test_no_rule_names_a_forbidden_technique(self) -> None:
        """§9's list, which a fluent module would describe rather than run."""
        forbidden = {
            "phish",
            "spray",
            "brute",
            "credential stuffing",
            "mfa bypass",
            "captcha",
            "harvest",
            "hijack",
            "exploit",
            "payload",
            "pretext",
            "impersonat",
        }
        for text in all_text():
            for word in forbidden:
                assert word not in text, f"{word!r} appears in: {text}"

    def test_no_rule_addresses_an_attacker(self) -> None:
        """Second-person instructions to someone hunting the subject."""
        for text in all_text():
            assert "an attacker could" not in text
            assert "an attacker can" not in text
            assert "you could use" not in text

    def test_no_rule_predicts_what_will_happen(self) -> None:
        """A prediction would be fabricated: the platform knows nobody's odds."""
        predictive = {
            "will likely",
            "is likely to",
            "probability",
            "expect to be",
            "you will be targeted",
        }
        for text in all_text():
            for phrase in predictive:
                assert phrase not in text, f"{phrase!r} appears in: {text}"

    def test_no_implication_carries_a_severity_score(self) -> None:
        """A ranking would answer a question the platform cannot answer."""
        item = Implication(
            kind=ImplicationKind.ATTRIBUTION,
            consequence="x",
            guidance="y",
            dimensions=(Dimension.IDENTITY,),
        )

        assert not hasattr(item, "severity")
        assert not hasattr(item, "risk")
        assert not hasattr(ImplicationReport(), "score")

    def test_no_kind_names_an_attack(self) -> None:
        """A kind called `phishing_risk` would need populating by something."""
        for kind in ImplicationKind:
            assert "phish" not in kind.value
            assert "attack" not in kind.value
            assert "risk" not in kind.value

    def test_the_caveat_denies_being_a_prediction(self) -> None:
        caveat = ImplicationReport().caveat().lower()

        assert "not predictions" in caveat
        assert "nothing here is a measure of danger" in caveat


class TestNothingIsSaidThatWasNotObserved:
    def test_an_unexamined_dimension_triggers_nothing(self) -> None:
        """A gap in collection must not become a claim about a person."""
        report = derive_implications(exposure_with(Dimension.IDENTITY))

        for item in report.implications:
            assert Dimension.AFFILIATION not in item.dimensions

    def test_an_empty_exposure_implies_nothing(self) -> None:
        report = derive_implications(ExposureReport())

        assert len(report) == 0
        assert "nothing found" in report.describe()

    def test_every_implication_cites_evidence(self) -> None:
        report = derive_implications(
            exposure_with(Dimension.IDENTITY, Dimension.HANDLE_REUSE)
        )

        assert report.implications
        for item in report.implications:
            assert item.is_supported

    def test_evidence_is_inherited_from_the_triggering_dimensions(self) -> None:
        """A reader must be able to walk back to the record behind a sentence."""
        report = derive_implications(
            exposure_with(Dimension.IDENTITY, Dimension.HANDLE_REUSE)
        )

        combination = next(item for item in report.combinations)
        assert set(combination.evidence_ids) == {
            "ev-identity",
            "ev-handle_reuse",
        }

    def test_an_unscored_dimension_in_the_exposure_does_not_fire(self) -> None:
        """§45 puts unsupported dimensions outside `scored`; §46 honours that."""
        exposure = ExposureReport(
            dimensions=[
                DimensionScore(
                    dimension=Dimension.IDENTITY,
                    score=0.6,
                    finding="found",
                    evidence_ids=(),
                )
            ]
        )

        assert len(derive_implications(exposure)) == 0


class TestRulesRequireAllTheirDimensions:
    def test_a_partial_match_does_not_fire(self) -> None:
        """A combination rule describes several things being true at once."""
        report = derive_implications(exposure_with(Dimension.IDENTITY))

        for item in report.implications:
            assert not item.is_combination

    def test_a_full_match_fires(self) -> None:
        report = derive_implications(
            exposure_with(Dimension.IDENTITY, Dimension.LOCATION)
        )

        assert report.of_kind(ImplicationKind.RECOVERY_SURFACE)

    def test_combinations_are_marked_as_such(self) -> None:
        report = derive_implications(
            exposure_with(Dimension.IDENTITY, Dimension.HANDLE_REUSE)
        )

        assert report.combinations
        for item in report.combinations:
            assert len(item.dimensions) > 1


class TestEveryRuleIsUsable:
    """A rule nobody can trigger, or one with no remedy, is dead weight."""

    @pytest.mark.parametrize("rule", RULES, ids=lambda r: r.kind.value)
    def test_a_rule_has_both_a_consequence_and_guidance(self, rule: object) -> None:
        """A consequence with no remedy is a warning, not an assessment."""
        assert rule.consequence  # type: ignore[attr-defined]
        assert rule.guidance  # type: ignore[attr-defined]

    @pytest.mark.parametrize("rule", RULES, ids=lambda r: r.kind.value)
    def test_a_rule_requires_at_least_one_dimension(self, rule: object) -> None:
        assert rule.requires  # type: ignore[attr-defined]

    def test_every_dimension_can_produce_something(self) -> None:
        """A dimension §45 scores but §46 never speaks to is a silent hole."""
        covered = {d for rule in RULES for d in rule.requires}

        assert covered == set(Dimension)

    def test_every_rule_can_be_reached(self) -> None:
        """Firing on all six dimensions must trigger the whole table."""
        report = derive_implications(exposure_with(*Dimension))

        assert len(report) == len(RULES)


class TestConclusiveness:
    def test_a_thin_exposure_marks_its_implications_as_partial(self) -> None:
        """Implications from a fragment are about the fragment."""
        report = derive_implications(exposure_with(Dimension.IDENTITY))

        assert not report.is_conclusive
        assert "partial picture" in report.describe()

    def test_a_full_exposure_is_not_marked_partial(self) -> None:
        report = derive_implications(
            exposure_with(
                Dimension.IDENTITY, Dimension.LOCATION, Dimension.WORK
            )
        )

        assert report.is_conclusive
        assert "partial picture" not in report.describe()


class TestAgainstARealGraph:
    """The path an operator actually takes: graph → §45 → §46."""

    def test_a_scored_graph_produces_implications(self) -> None:
        graph = KnowledgeGraph()
        for index, (node_type, label) in enumerate(
            [
                (NodeType.PERSON, "Someone"),
                (NodeType.PROFILE, "x.test/a"),
                (NodeType.PROFILE, "y.test/a"),
            ]
        ):
            graph.add_node(
                node_type, label, evidence_ids=[f"ev-{index}"], confidence=0.5
            )

        report = derive_implications(score_exposure(graph, evidence_count=3))

        kinds = {item.kind for item in report.implications}
        assert ImplicationKind.ATTRIBUTION in kinds
        assert ImplicationKind.CORRELATION in kinds

    def test_an_empty_graph_implies_nothing(self) -> None:
        report = derive_implications(score_exposure(KnowledgeGraph()))

        assert len(report) == 0
