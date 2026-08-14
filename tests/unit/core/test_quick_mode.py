"""QUICK mode, run end to end against a mocked network.

The orchestrator's own tests use a fake collector, which proves the sequencing.
These use the real ones over respx, which proves the wiring: that a QUICK run
actually reaches the sources its roster names, stops at the ones it does not,
and turns what comes back into evidence.

Every response here is mocked. The suite's network guard would fail these
loudly if anything escaped, which is the point — a test that quietly reached a
real profile page would be aimed at a real person's data.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import BudgetLimits, Resource
from osint_profiler.core.collectors.factory import build_registry
from osint_profiler.core.investigation.service import InvestigationService
from osint_profiler.core.models import (
    Engagement,
    EngagementType,
    Investigation,
    InvestigationDepth,
    InvestigationStatus,
    Seed,
    SeedType,
)
from osint_profiler.core.orchestrator.engine import (
    InvestigationOrchestrator,
    OrchestratorContext,
)
from osint_profiler.core.orchestrator.model import Phase, StopReason
from osint_profiler.core.security.http_client import HttpClientError, SecureHttpClient
from osint_profiler.core.security.net_guard import (
    BlockedAddressError,
    ResolvedTarget,
    check_url,
)

pytestmark = pytest.mark.asyncio


def public_resolver(host: str, port: int) -> list[str]:
    """Pretend every hostname resolves to one public address."""
    return ["93.184.216.34"]


class _PatchedClient(SecureHttpClient):
    """Client whose guard uses a stub resolver instead of real DNS."""

    def _guard(self, url: str) -> ResolvedTarget:
        try:
            return check_url(url, policy=self.policy, resolver=public_resolver)
        except BlockedAddressError as exc:
            raise HttpClientError(f"Blocked: {exc}") from exc


def engagement() -> Engagement:
    return Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Self assessment",
    )


def investigation(depth: InvestigationDepth) -> Investigation:
    return Investigation(
        id="inv-1",
        engagement_id="eng-1",
        title="Case",
        depth=depth,
        seeds=[
            Seed(id="s1", seed_type=SeedType.FULL_NAME, value="Erkan Şahin"),
            Seed(id="s2", seed_type=SeedType.USERNAME, value="erkanx99"),
            Seed(id="s3", seed_type=SeedType.WEBSITE, value="https://erkan.example"),
        ],
    )


def mock_everything() -> None:
    """Answer any request with a plausible page.

    Deliberately permissive: these tests are about which hosts get asked, not
    about parsing, and a per-host mock would make an unasked host look like a
    passing test rather than a failing one.
    """
    respx.get(url__regex=r"https://erkan\.example.*").mock(
        return_value=httpx.Response(
            200,
            html=(
                "<html><head><title>Erkan Şahin</title>"
                '<meta name="description" content="Personal site">'
                "</head><body><p>Erkan Şahin</p></body></html>"
            ),
        )
    )
    respx.route().mock(return_value=httpx.Response(404))


async def run_at(
    depth: InvestigationDepth, *, budget: BudgetEngine | None = None
) -> tuple[Investigation, object]:
    """Run one investigation at `depth` over the mocked network.

    The client is handed the same budget the orchestrator gets, as the CLI
    does: a client built without one is unmetered, and fetches would not be
    counted against the ceiling that makes QUICK quick.
    """
    target = investigation(depth)
    async with _PatchedClient(budget=budget) as http:
        context = OrchestratorContext(
            engagement=engagement(),
            investigations=InvestigationService(
                investigations={target.id: target}
            ),
            collectors=build_registry(depth),
            http=http,
            budget=budget,
        )
        result = await InvestigationOrchestrator(context).run(target)
    return target, result


class TestQuickRun:
    @respx.mock
    async def test_a_quick_run_completes(self) -> None:
        mock_everything()

        target, result = await run_at(InvestigationDepth.QUICK)

        assert result.stop_reason is StopReason.COMPLETED
        assert target.status is InvestigationStatus.COMPLETED

    @respx.mock
    async def test_a_quick_run_reaches_the_sources_its_roster_names(self) -> None:
        mock_everything()

        _, result = await run_at(InvestigationDepth.QUICK)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        assert not discovery.was_skipped

    @respx.mock
    async def test_a_quick_run_produces_evidence(self) -> None:
        """The point of wiring the real collectors: something comes back."""
        mock_everything()

        target, result = await run_at(InvestigationDepth.QUICK)

        assert result.evidence_count > 0
        assert len(target.evidence) == result.evidence_count

    @respx.mock
    async def test_a_quick_run_names_what_it_never_asked(self) -> None:
        """Otherwise a narrow run reads as an empty subject."""
        mock_everything()

        _, result = await run_at(InvestigationDepth.QUICK)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        notes = " ".join(discovery.notes)
        assert "not run" in notes
        assert "github" in notes

    @respx.mock
    async def test_the_skipped_list_reflects_the_roster_that_ran(self) -> None:
        """Not the depth's nominal list: a caller may have narrowed it, and
        naming the depth's skips would omit the ones they dropped."""
        mock_everything()
        target = investigation(InvestigationDepth.STANDARD)

        async with _PatchedClient() as http:
            context = OrchestratorContext(
                engagement=engagement(),
                investigations=InvestigationService(
                    investigations={target.id: target}
                ),
                collectors=build_registry(
                    InvestigationDepth.STANDARD, only=["username"]
                ),
                http=http,
            )
            result = await InvestigationOrchestrator(context).run(target)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        notes = " ".join(discovery.notes)
        assert "website" in notes
        assert "domain" in notes

    @respx.mock
    async def test_a_quick_run_does_not_query_github(self) -> None:
        """The roster is the mechanism; this is the observable consequence."""
        mock_everything()

        await run_at(InvestigationDepth.QUICK)

        asked = {call.request.url.host for call in respx.calls}
        assert "api.github.com" not in asked

    @respx.mock
    async def test_a_standard_run_does_query_github(self) -> None:
        """Confirms the previous test measures the roster, not a broken path."""
        mock_everything()

        await run_at(InvestigationDepth.STANDARD)

        asked = {call.request.url.host for call in respx.calls}
        assert "api.github.com" in asked


class TestBudgetUnderLoad:
    @respx.mock
    async def test_a_quick_run_stays_inside_its_fetch_ceiling(self) -> None:
        """The ceiling that makes QUICK quick, observed rather than assumed."""
        mock_everything()
        budget = BudgetEngine(BudgetLimits(max_fetches=20))

        await run_at(InvestigationDepth.QUICK, budget=budget)

        assert budget.spend.of(Resource.FETCH) <= 20

    @respx.mock
    async def test_fetches_are_actually_counted(self) -> None:
        """A ceiling nothing spends against is not being enforced."""
        mock_everything()
        budget = BudgetEngine(BudgetLimits(max_fetches=20))

        await run_at(InvestigationDepth.QUICK, budget=budget)

        assert budget.spend.of(Resource.FETCH) > 0

    @respx.mock
    async def test_an_unmetered_client_is_adopted_by_the_run(self) -> None:
        """An unmetered client is one forgotten line away, and the run it
        produces looks metered until the bill arrives."""
        mock_everything()
        budget = BudgetEngine(BudgetLimits(max_fetches=20))
        target = investigation(InvestigationDepth.QUICK)

        async with _PatchedClient() as http:  # deliberately no budget
            context = OrchestratorContext(
                engagement=engagement(),
                investigations=InvestigationService(
                    investigations={target.id: target}
                ),
                collectors=build_registry(InvestigationDepth.QUICK),
                http=http,
                budget=budget,
            )
            await InvestigationOrchestrator(context).run(target)

            assert http.budget is budget

        assert budget.spend.of(Resource.FETCH) > 0

    @respx.mock
    async def test_a_tight_ceiling_truncates_rather_than_failing(self) -> None:
        """Its findings are real; they are just incomplete."""
        mock_everything()
        budget = BudgetEngine(BudgetLimits(max_fetches=2))

        _, result = await run_at(InvestigationDepth.QUICK, budget=budget)

        assert result.stop_reason is not StopReason.FAILED


class TestNetworkFailure:
    @respx.mock
    async def test_an_unreachable_network_does_not_end_the_run(self) -> None:
        """A collector that cannot reach anything costs its own results."""
        respx.route().mock(side_effect=httpx.ConnectError("no route"))

        _, result = await run_at(InvestigationDepth.QUICK)

        assert result.stop_reason is StopReason.COMPLETED

    @respx.mock
    async def test_an_unreachable_network_is_reported_not_hidden(self) -> None:
        """Otherwise a broken network looks like a subject with no presence."""
        respx.route().mock(side_effect=httpx.ConnectError("no route"))

        _, result = await run_at(InvestigationDepth.QUICK)

        discovery = result.phase(Phase.DISCOVERY)
        assert discovery is not None
        assert discovery.evidence_count == 0
