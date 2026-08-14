"""Contradiction engine tests.

Most apparent contradictions are not contradictions, and reporting them as
such trains a reader to skip the section — which is what makes the genuine
ones useless. So the tests that matter most here are the ones asserting the
engine stays quiet: about someone who moved, someone with two email addresses,
someone whose evidence simply does not say when.
"""

from __future__ import annotations

from datetime import UTC, datetime

from osint_profiler.core.contradiction.engine import ContradictionEngine
from osint_profiler.core.contradiction.model import (
    Cardinality,
    Claim,
    ConflictKind,
    ContradictionReport,
    Severity,
    cardinality_of,
)
from osint_profiler.core.timeline.model import TimeBasis, TimePoint, TimePrecision

engine = ContradictionEngine()


def point(
    year: int,
    month: int = 1,
    day: int = 1,
    *,
    precision: TimePrecision = TimePrecision.DAY,
) -> TimePoint:
    return TimePoint(
        when=datetime(year, month, day, tzinfo=UTC),
        basis=TimeBasis.VALID_FROM,
        precision=precision,
    )


def claim(
    attribute: str,
    value: str,
    *,
    confidence: float = 0.8,
    valid_from: TimePoint | None = None,
    valid_to: TimePoint | None = None,
    evidence_ids: list[str] | None = None,
) -> Claim:
    return Claim(
        attribute=attribute,
        value=value,
        evidence_ids=evidence_ids if evidence_ids is not None else ["ev-1"],
        confidence=confidence,
        valid_from=valid_from,
        valid_to=valid_to,
    )


class TestChangeOverTimeIsNotAConflict:
    """The platform's own example: Elazığ, then İstanbul."""

    def test_a_relocation_reads_as_succession(self) -> None:
        elazig = claim(
            "location", "Elazığ", valid_from=point(2022), valid_to=point(2023, 6)
        )
        istanbul = claim("location", "İstanbul", valid_from=point(2023, 7))

        conflict = engine.compare(elazig, istanbul)

        assert conflict is not None
        assert conflict.kind is ConflictKind.SUCCESSION
        assert conflict.is_contradiction is False

    def test_a_succession_explains_itself_as_change_over_time(self) -> None:
        elazig = claim(
            "location", "Elazığ", valid_from=point(2022), valid_to=point(2023, 6)
        )
        istanbul = claim("location", "İstanbul", valid_from=point(2023, 7))

        conflict = engine.compare(elazig, istanbul)

        assert conflict is not None
        assert "change over time" in conflict.explanation

    def test_a_succession_needs_no_attention(self) -> None:
        """Filling the conflicts section with career moves buries the real ones."""
        conflict = engine.compare(
            claim("employer", "A Corp", valid_from=point(2019), valid_to=point(2022)),
            claim("employer", "B Corp", valid_from=point(2022, 7)),
        )

        assert conflict is not None
        assert conflict.needs_attention is False

    def test_two_open_ended_claims_at_different_times_are_probable_succession(
        self,
    ) -> None:
        conflict = engine.compare(
            claim("employer", "A Corp", valid_from=point(2019)),
            claim("employer", "B Corp", valid_from=point(2024)),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.SUCCESSION
        # Weaker reading than a closed window, and the confidence says so.
        assert conflict.classification_confidence < 0.8

    def test_overlapping_windows_are_not_succession(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", valid_from=point(2022), valid_to=point(2024)),
            claim("location", "İstanbul", valid_from=point(2023), valid_to=point(2025)),
        )

        assert conflict is not None
        assert conflict.kind is not ConflictKind.SUCCESSION

    def test_consecutive_months_are_a_succession(self) -> None:
        """The most ordinary succession there is: one period ends, the next begins.

        These are 30 days apart, which is inside a month-precision window —
        refusing them would report every job change as unresolved.
        """
        conflict = engine.compare(
            claim(
                "employer",
                "A Corp",
                valid_to=point(2023, 6, precision=TimePrecision.MONTH),
            ),
            claim(
                "employer",
                "B Corp",
                valid_from=point(2023, 7, precision=TimePrecision.MONTH),
            ),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.SUCCESSION

    def test_two_dates_within_one_month_are_not_ordered(self) -> None:
        """Month precision cannot say which came first inside that month."""
        conflict = engine.compare(
            claim(
                "employer",
                "A Corp",
                valid_to=point(2023, 6, 3, precision=TimePrecision.MONTH),
            ),
            claim(
                "employer",
                "B Corp",
                valid_from=point(2023, 6, 20, precision=TimePrecision.MONTH),
            ),
        )

        assert conflict is not None
        assert conflict.kind is not ConflictKind.SUCCESSION

    def test_consecutive_days_are_a_succession_at_day_precision(self) -> None:
        conflict = engine.compare(
            claim("employer", "A Corp", valid_to=point(2023, 6, 15)),
            claim("employer", "B Corp", valid_from=point(2023, 6, 16)),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.SUCCESSION

    def test_a_later_end_than_start_is_never_a_succession(self) -> None:
        """Overlapping windows are overlapping, whatever the precision."""
        conflict = engine.compare(
            claim("location", "Elazığ", valid_from=point(2022), valid_to=point(2024, 6)),
            claim("location", "İstanbul", valid_from=point(2023, 1)),
        )

        assert conflict is not None
        assert conflict.kind is not ConflictKind.SUCCESSION

    def test_same_year_claims_are_not_ordered_into_a_succession(self) -> None:
        """Year precision cannot establish which came first."""
        conflict = engine.compare(
            claim(
                "location",
                "Elazığ",
                valid_to=point(2023, 3, precision=TimePrecision.YEAR),
            ),
            claim(
                "location",
                "İstanbul",
                valid_from=point(2023, 9, precision=TimePrecision.YEAR),
            ),
        )

        assert conflict is not None
        assert conflict.kind is not ConflictKind.SUCCESSION


class TestMultiValuedAttributesCoexist:
    """A second address is not a competing address."""

    def test_two_email_addresses_coexist(self) -> None:
        conflict = engine.compare(
            claim("email", "erkan@work.example"),
            claim("email", "erkan@personal.example"),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.COEXISTENCE
        assert conflict.needs_attention is False

    def test_two_usernames_coexist(self) -> None:
        conflict = engine.compare(
            claim("username", "erkan-dev"), claim("username", "esahin")
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.COEXISTENCE

    def test_two_technologies_coexist(self) -> None:
        conflict = engine.compare(
            claim("technology", "Python"), claim("technology", "Go")
        )

        assert conflict is not None
        assert conflict.severity is Severity.INFORMATIONAL

    def test_coexistence_holds_even_without_dates(self) -> None:
        """Nothing about time matters when both values can be true at once."""
        conflict = engine.compare(
            claim("email", "a@x.example"), claim("email", "b@x.example")
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.COEXISTENCE

    def test_a_sequential_attribute_is_not_treated_as_multi_valued(self) -> None:
        assert cardinality_of("employer") is Cardinality.SEQUENTIAL
        assert cardinality_of("email") is Cardinality.MULTIPLE

    def test_an_unknown_attribute_defaults_to_sequential(self) -> None:
        """Assuming single-valued would manufacture conflicts out of change."""
        assert cardinality_of("some_new_attribute") is Cardinality.SEQUENTIAL


class TestSubjectNamespacing:
    """Claims are namespaced by subject; that must not leak or change meaning."""

    def test_cardinality_is_read_from_the_bare_attribute(self) -> None:
        """Otherwise every namespaced attribute falls into the unknown branch.

        Two email addresses would then read as a disagreement rather than as
        two things that are both true.
        """
        conflict = engine.compare(
            claim("n-abc123::email", "a@x.example"),
            claim("n-abc123::email", "b@x.example"),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.COEXISTENCE

    def test_the_namespace_never_reaches_the_reader(self) -> None:
        conflict = engine.compare(
            claim("n-abc123::location", "Elazığ"),
            claim("n-abc123::location", "İstanbul"),
        )

        assert conflict is not None
        assert "n-abc123" not in conflict.explanation
        assert "n-abc123" not in " ".join(conflict.describe())

    def test_a_claim_describes_itself_without_the_namespace(self) -> None:
        described = claim("n-abc123::location", "Elazığ").describe()

        assert described == "location=Elazığ"

    def test_identity_critical_severity_survives_namespacing(self) -> None:
        conflict = engine.compare(
            claim("n-abc::graduation_year", "2024", valid_from=point(2024)),
            claim("n-abc::graduation_year", "2019", valid_from=point(2024)),
        )

        assert conflict is not None
        assert conflict.severity is Severity.HIGH


class TestUndatedDisagreementsAreUnresolved:
    """A gap in the evidence must not become a finding about the subject."""

    def test_two_undated_claims_are_unresolved_not_contradictory(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ"), claim("location", "İstanbul")
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.UNRESOLVED

    def test_the_explanation_names_the_missing_dates(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ"), claim("location", "İstanbul")
        )

        assert conflict is not None
        assert "nothing dates them" in conflict.explanation

    def test_one_dated_and_one_undated_claim_is_unresolved(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", valid_from=point(2022)),
            claim("location", "İstanbul"),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.UNRESOLVED

    def test_an_unsupported_claim_makes_it_unresolved(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", valid_from=point(2022), evidence_ids=[]),
            claim("location", "İstanbul", valid_from=point(2022)),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.UNRESOLVED
        assert "cites no evidence" in conflict.explanation

    def test_a_weak_claim_makes_it_unresolved(self) -> None:
        """A poor source disagreeing is a poor source, not a conflict."""
        conflict = engine.compare(
            claim("location", "Elazığ", confidence=0.2, valid_from=point(2022)),
            claim("location", "İstanbul", confidence=0.9, valid_from=point(2022)),
        )

        assert conflict is not None
        assert conflict.kind is ConflictKind.UNRESOLVED
        assert "weak evidence" in conflict.explanation

    def test_unresolved_conflicts_still_need_attention(self) -> None:
        """'We cannot tell' is a finding; hiding it would look settled."""
        conflict = engine.compare(
            claim("location", "Elazığ"), claim("location", "İstanbul")
        )

        assert conflict is not None
        assert conflict.needs_attention is True


class TestGenuineContradictions:
    """Rare, and worth attention precisely because they are rare."""

    def test_overlapping_supported_claims_contradict(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", valid_from=point(2022), valid_to=point(2024)),
            claim("location", "İstanbul", valid_from=point(2022), valid_to=point(2024)),
        )

        assert conflict is not None
        assert conflict.is_contradiction is True

    def test_a_contradiction_explains_why_both_cannot_hold(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", valid_from=point(2022), valid_to=point(2024)),
            claim("location", "İstanbul", valid_from=point(2022), valid_to=point(2024)),
        )

        assert conflict is not None
        assert "cannot both describe the subject" in conflict.explanation

    def test_identity_critical_attributes_are_high_severity(self) -> None:
        """Two graduation years more likely means two people than one error."""
        conflict = engine.compare(
            claim("graduation_year", "2024", valid_from=point(2024)),
            claim("graduation_year", "2019", valid_from=point(2024)),
        )

        assert conflict is not None
        assert conflict.severity is Severity.HIGH

    def test_an_unbalanced_contradiction_is_lower_severity(self) -> None:
        """One side far better supported is a weak source, not an open question."""
        conflict = engine.compare(
            claim("location", "Elazığ", confidence=0.95, valid_from=point(2022),
                  valid_to=point(2024)),
            claim("location", "İstanbul", confidence=0.5, valid_from=point(2022),
                  valid_to=point(2024)),
        )

        assert conflict is not None
        assert conflict.severity is Severity.LOW

    def test_two_strong_claims_are_high_severity(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", confidence=0.85, valid_from=point(2022),
                  valid_to=point(2024)),
            claim("location", "İstanbul", confidence=0.85, valid_from=point(2022),
                  valid_to=point(2024)),
        )

        assert conflict is not None
        assert conflict.severity is Severity.HIGH


class TestAgreementIsNotAFinding:
    def test_identical_values_produce_nothing(self) -> None:
        assert engine.compare(claim("location", "Elazığ"), claim("location", "Elazığ")) is None

    def test_casing_differences_are_not_a_conflict(self) -> None:
        assert engine.compare(claim("location", "elazığ"), claim("location", "Elazığ")) is None

    def test_turkish_casing_folds_correctly(self) -> None:
        """`İSTANBUL` and `istanbul` are the same city."""
        assert engine.compare(
            claim("location", "İSTANBUL"), claim("location", "istanbul")
        ) is None

    def test_whitespace_differences_are_not_a_conflict(self) -> None:
        assert engine.compare(
            claim("employer", "Example  Corp"), claim("employer", "Example Corp")
        ) is None


class TestExplanationsAreInferences:
    """A guess must never become a fact the graph can cite."""

    def test_every_conflict_is_marked_as_inference(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", valid_from=point(2022), valid_to=point(2023)),
            claim("location", "İstanbul", valid_from=point(2024)),
        )

        assert conflict is not None
        assert any("[inference, not evidence]" in line for line in conflict.describe())

    def test_classification_confidence_is_separate_from_claim_confidence(self) -> None:
        """Being sure it is a succession is not being sure either date is right."""
        conflict = engine.compare(
            claim("location", "Elazığ", confidence=0.4, valid_from=point(2022),
                  valid_to=point(2023)),
            claim("location", "İstanbul", confidence=0.4, valid_from=point(2024)),
        )

        assert conflict is not None
        assert conflict.classification_confidence > max(
            conflict.left.confidence, conflict.right.confidence
        )

    def test_a_conflict_names_the_evidence_behind_both_claims(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ", evidence_ids=["ev-1"]),
            claim("location", "İstanbul", evidence_ids=["ev-2"]),
        )

        assert conflict is not None
        assert conflict.evidence_ids == ["ev-1", "ev-2"]


class TestReportAcrossClaims:
    def test_claims_are_compared_within_each_attribute(self) -> None:
        report = engine.analyse(
            [
                claim("location", "Elazığ"),
                claim("location", "İstanbul"),
                claim("employer", "A Corp"),
                claim("employer", "B Corp"),
            ]
        )

        assert len(report.conflicts) == 2
        assert set(report.by_attribute()) == {"location", "employer"}

    def test_claims_about_different_attributes_never_conflict(self) -> None:
        report = engine.analyse(
            [claim("location", "Elazığ"), claim("employer", "Elazığ")]
        )

        assert report.conflicts == []

    def test_a_report_separates_the_four_outcomes(self) -> None:
        report = engine.analyse(
            [
                # Succession.
                claim("employer", "A Corp", valid_from=point(2019),
                      valid_to=point(2021)),
                claim("employer", "B Corp", valid_from=point(2022)),
                # Coexistence.
                claim("email", "a@x.example"),
                claim("email", "b@x.example"),
                # Unresolved.
                claim("location", "Elazığ"),
                claim("location", "İstanbul"),
            ]
        )

        assert len(report.successions) == 1
        assert len(report.coexistences) == 1
        assert len(report.unresolved) == 1
        assert report.contradictions == []

    def test_only_contradictions_and_unresolved_need_attention(self) -> None:
        report = engine.analyse(
            [
                claim("employer", "A Corp", valid_from=point(2019),
                      valid_to=point(2021)),
                claim("employer", "B Corp", valid_from=point(2022)),
                claim("location", "Elazığ"),
                claim("location", "İstanbul"),
            ]
        )

        assert len(report.needs_attention) == 1
        assert report.is_consistent is False

    def test_a_clean_set_of_claims_is_consistent(self) -> None:
        report = engine.analyse(
            [
                claim("employer", "A Corp", valid_from=point(2019),
                      valid_to=point(2021)),
                claim("employer", "B Corp", valid_from=point(2022)),
                claim("email", "a@x.example"),
                claim("email", "b@x.example"),
            ]
        )

        assert report.is_consistent is True

    def test_an_empty_set_is_consistent(self) -> None:
        assert engine.analyse([]).is_consistent is True

    def test_a_single_claim_conflicts_with_nothing(self) -> None:
        assert engine.analyse([claim("location", "Elazığ")]).conflicts == []

    def test_three_claims_produce_every_pairing(self) -> None:
        report = engine.analyse(
            [
                claim("location", "Elazığ"),
                claim("location", "İstanbul"),
                claim("location", "Ankara"),
            ]
        )

        assert len(report.conflicts) == 3


class TestClaimDescription:
    def test_a_dated_claim_describes_its_window(self) -> None:
        described = claim(
            "location", "Elazığ", valid_from=point(2022), valid_to=point(2023, 6)
        ).describe()

        assert "from 2022-01-01" in described
        assert "to 2023-06-01" in described

    def test_an_undated_claim_describes_only_its_value(self) -> None:
        assert claim("location", "Elazığ").describe() == "location=Elazığ"

    def test_a_conflict_renders_both_claims(self) -> None:
        conflict = engine.compare(
            claim("location", "Elazığ"), claim("location", "İstanbul")
        )

        assert conflict is not None
        rendered = " ".join(conflict.describe())
        assert "Elazığ" in rendered
        assert "İstanbul" in rendered

    def test_an_empty_report_groups_nothing(self) -> None:
        assert ContradictionReport().by_attribute() == {}
