"""CLI tests for entity resolution inspection.

These commands exist so the resolver's judgement is auditable before a run.
They answer entirely from local tables — a command that needed the network to
explain a weighting would defeat its own purpose.
"""

from __future__ import annotations

from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.entities.claims import ClaimType
from osint_profiler.core.entities.resolver import SAME_THRESHOLD, Verdict

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match on content, not width."""
    return " ".join(output.split())


class TestWeights:
    def test_lists_every_claim_type(self) -> None:
        result = runner.invoke(app, ["entities", "weights"])

        assert result.exit_code == 0
        for claim_type in ClaimType:
            assert claim_type.value in flat(result.output)

    def test_shows_the_merge_threshold(self) -> None:
        result = runner.invoke(app, ["entities", "weights"])

        assert f"{SAME_THRESHOLD:.2f}" in flat(result.output)

    def test_states_that_weak_agreement_never_merges(self) -> None:
        """The rule that keeps strangers apart must be visible."""
        result = runner.invoke(app, ["entities", "weights"])

        assert "Weak agreement alone never merges" in flat(result.output)

    def test_states_that_a_conflict_is_not_proof_of_two_people(self) -> None:
        result = runner.invoke(app, ["entities", "weights"])

        assert "never proof of two people" in flat(result.output)

    def test_marks_which_types_are_distinctive(self) -> None:
        result = runner.invoke(app, ["entities", "weights"])

        assert "Distinctive" in flat(result.output)


class TestVerdicts:
    def test_lists_every_verdict(self) -> None:
        result = runner.invoke(app, ["entities", "verdicts"])

        assert result.exit_code == 0
        for verdict in Verdict:
            assert verdict.value in flat(result.output)

    def test_states_that_only_same_person_merges(self) -> None:
        result = runner.invoke(app, ["entities", "verdicts"])

        assert "Only same_person permits a merge" in flat(result.output)

    def test_explains_why_ambiguity_favours_uncertainty(self) -> None:
        result = runner.invoke(app, ["entities", "verdicts"])

        assert "gap in a report" in flat(result.output)


class TestClaimTypes:
    def test_lists_the_identifier_kinds(self) -> None:
        result = runner.invoke(app, ["entities", "claim-types"])

        assert result.exit_code == 0
        assert "profile_url" in flat(result.output)
        assert "display_name" in flat(result.output)
