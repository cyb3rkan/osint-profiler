"""CLI tests for collector inspection.

These commands exist so an operator can see what would be queried before
anything is. They must therefore answer entirely from local data — a command
that reached the network to describe the roster would defeat its own purpose,
and the suite's network guard would fail it.
"""

from __future__ import annotations

from typer.testing import CliRunner

from osint_profiler.cli.main import app
from osint_profiler.core.collectors.username.collector import PLATFORM_LIMIT_BY_DEPTH
from osint_profiler.core.collectors.username.platforms import DEFAULT_PLATFORMS
from osint_profiler.core.models import InvestigationDepth

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse Rich's line wrapping so assertions match on content, not width.

    Rich wraps to the terminal width, which under CliRunner is narrow enough to
    split sentences mid-phrase. Asserting on the wrapped form would make these
    tests fail on a change to terminal size rather than to behaviour.
    """
    return " ".join(output.split())


class TestPlatformListing:
    def test_lists_the_full_roster_without_a_handle(self) -> None:
        result = runner.invoke(app, ["collectors", "platforms"])

        assert result.exit_code == 0
        for platform in DEFAULT_PLATFORMS:
            assert platform.display_name in result.output

    def test_a_handle_produces_concrete_profile_urls(self) -> None:
        result = runner.invoke(
            app, ["collectors", "platforms", "--username", "erkan", "--depth", "deep"]
        )

        assert result.exit_code == 0
        assert "github.com/erkan" in flat(result.output)

    def test_quick_depth_narrows_the_roster(self) -> None:
        result = runner.invoke(
            app, ["collectors", "platforms", "--username", "erkan", "--depth", "quick"]
        )

        limit = PLATFORM_LIMIT_BY_DEPTH[InvestigationDepth.QUICK]
        assert result.exit_code == 0
        assert f"{limit} of {len(DEFAULT_PLATFORMS)} platforms" in flat(result.output)

    def test_platforms_that_cannot_issue_the_handle_are_reported_as_such(self) -> None:
        """A handle longer than a platform allows is not worth a request."""
        result = runner.invoke(
            app,
            ["collectors", "platforms", "--username", "a" * 20, "--depth", "deep"],
        )

        assert result.exit_code == 0
        assert "cannot issue this handle" in flat(result.output)

    def test_depth_capping_is_named_separately_from_ineligibility(self) -> None:
        """Different reasons need different fixes, so they are not merged."""
        result = runner.invoke(
            app, ["collectors", "platforms", "--username", "erkan", "--depth", "quick"]
        )

        assert "beyond the quick depth limit" in flat(result.output)
        assert "cannot issue this handle" not in flat(result.output)

    def test_invalid_handle_is_rejected_not_queried(self) -> None:
        result = runner.invoke(
            app, ["collectors", "platforms", "--username", "not a username!"]
        )

        assert result.exit_code == 1
        assert "Invalid username" in result.output

    def test_output_states_that_a_match_is_not_ownership(self) -> None:
        """The caveat is the point; an operator must not read a hit as an account."""
        result = runner.invoke(app, ["collectors", "platforms"])

        assert "not evidence the target owns" in flat(result.output)

    def test_budgets_lists_every_depth_level(self) -> None:
        result = runner.invoke(app, ["collectors", "budgets"])

        assert result.exit_code == 0
        for level in InvestigationDepth:
            assert level.value in flat(result.output)

    def test_budgets_states_that_only_rel_me_links_are_followed(self) -> None:
        result = runner.invoke(app, ["collectors", "budgets"])

        assert "never followed" in flat(result.output)

    def test_handle_is_normalized_before_use(self) -> None:
        result = runner.invoke(
            app, ["collectors", "platforms", "--username", "ERKAN", "--depth", "deep"]
        )

        assert "github.com/erkan" in flat(result.output)
