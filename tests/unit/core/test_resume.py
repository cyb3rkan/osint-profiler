"""Tests for resuming a partially run investigation (§44).

The bug these exist to prevent recurring: a run stopped part-way — by
`--until`, by a pause, by a crash — could not be continued at all. The
pipeline always started from the top, the state machine correctly refused to
move an investigation backwards, and the second run failed on an illegal
transition with the first run's evidence stranded on disk.
"""

from __future__ import annotations

import httpx
import pytest
import respx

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
    _RESTART_STATES,
    PIPELINE,
    RESUME_AFTER,
    STATE_BY_PHASE,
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


def public_resolver(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


class _PatchedClient(SecureHttpClient):
    """Client whose guard uses a stub resolver instead of real DNS."""

    def _guard(self, url: str) -> ResolvedTarget:
        try:
            return check_url(url, policy=self.policy, resolver=public_resolver)
        except BlockedAddressError as exc:
            raise HttpClientError(f"Blocked: {exc}") from exc


def make_investigation() -> Investigation:
    return Investigation(
        id="inv-1",
        engagement_id="eng-1",
        title="Case",
        depth=InvestigationDepth.STANDARD,
        seeds=[
            Seed(id="s1", seed_type=SeedType.FULL_NAME, value="Erkan Şahin"),
            Seed(id="s2", seed_type=SeedType.USERNAME, value="erkanx99"),
            Seed(id="s3", seed_type=SeedType.WEBSITE, value="https://erkan.example"),
        ],
    )


def mock_everything() -> None:
    respx.get(url__regex=r"https://erkan\.example.*").mock(
        return_value=httpx.Response(
            200,
            html=(
                "<html><head><title>Erkan Şahin</title></head>"
                "<body><p>Erkan Şahin</p></body></html>"
            ),
        )
    )
    respx.route().mock(return_value=httpx.Response(404))


async def run(
    target: Investigation, *, until: Phase | None = None
) -> tuple[Investigation, object]:
    """Run the real pipeline over a mocked network."""
    async with _PatchedClient() as http:
        context = OrchestratorContext(
            engagement=Engagement(
                id="eng-1",
                engagement_type=EngagementType.SELF_ASSESSMENT,
                name="Self assessment",
            ),
            investigations=InvestigationService(
                investigations={target.id: target}
            ),
            collectors=build_registry(target.depth),
            http=http,
        )
        result = await InvestigationOrchestrator(context).run(target, until=until)
    return target, result


class TestResumeTable:
    """The table has to agree with the pipeline it indexes into."""

    def test_every_resume_target_is_a_real_pipeline_phase(self) -> None:
        for phase in RESUME_AFTER.values():
            assert phase in PIPELINE

    def test_each_phase_state_resumes_at_the_phase_after_it(self) -> None:
        """A state names the phase that ran; the next one is what is left."""
        for index, phase in enumerate(PIPELINE[:-1]):
            state = STATE_BY_PHASE[phase]
            assert RESUME_AFTER[state] is PIPELINE[index + 1], (
                f"{state.value} should resume at {PIPELINE[index + 1].value}"
            )

    def test_the_last_phase_has_no_resume_point(self) -> None:
        """Analysis is the end of the pipeline; there is nothing after it."""
        assert STATE_BY_PHASE[PIPELINE[-1]] not in RESUME_AFTER

    def test_identity_confirmed_resumes_into_discovery(self) -> None:
        """It is an outcome rather than a phase's own state."""
        assert RESUME_AFTER[InvestigationStatus.IDENTITY_CONFIRMED] is Phase.DISCOVERY

    def test_no_state_both_restarts_and_resumes(self) -> None:
        """Two answers for one state is a bug waiting for the right input."""
        assert not (_RESTART_STATES & RESUME_AFTER.keys())


class TestRestartStates:
    def test_a_new_investigation_runs_the_whole_pipeline(self) -> None:
        assert InvestigationStatus.CREATED in _RESTART_STATES

    def test_a_refused_gate_reruns_the_check_that_refused_it(self) -> None:
        """The operator added a seed to get here; seed resolution is the point."""
        assert InvestigationStatus.INSUFFICIENT_SEED in _RESTART_STATES

    def test_a_raised_ceiling_reruns_from_the_top(self) -> None:
        assert InvestigationStatus.BUDGET_EXHAUSTED in _RESTART_STATES

    def test_a_completed_investigation_neither_restarts_nor_resumes(self) -> None:
        """Re-running a finished run must say so, not silently redo the work."""
        assert InvestigationStatus.COMPLETED not in _RESTART_STATES
        assert InvestigationStatus.COMPLETED not in RESUME_AFTER

    def test_a_failed_investigation_is_not_resumed_automatically(self) -> None:
        assert InvestigationStatus.FAILED not in _RESTART_STATES
        assert InvestigationStatus.FAILED not in RESUME_AFTER

    def test_a_cancelled_investigation_is_not_resumed(self) -> None:
        assert InvestigationStatus.CANCELLED not in _RESTART_STATES
        assert InvestigationStatus.CANCELLED not in RESUME_AFTER

    def test_paused_is_handled_before_the_tables_are_consulted(self) -> None:
        """It resolves to whatever it was paused from, so it is in neither."""
        assert InvestigationStatus.PAUSED not in _RESTART_STATES
        assert InvestigationStatus.PAUSED not in RESUME_AFTER


class TestNoWorkIsRepeated:
    """The property that makes resuming worth having: nothing refetches."""

    def test_resuming_after_discovery_does_not_include_discovery(self) -> None:
        resume_at = RESUME_AFTER[InvestigationStatus.DISCOVERY]
        remaining = PIPELINE[PIPELINE.index(resume_at) :]

        assert Phase.DISCOVERY not in remaining

    def test_resuming_after_discovery_still_runs_everything_later(self) -> None:
        resume_at = RESUME_AFTER[InvestigationStatus.DISCOVERY]
        remaining = PIPELINE[PIPELINE.index(resume_at) :]

        assert remaining == (
            Phase.CORRELATION,
            Phase.EXPANSION,
            Phase.VERIFICATION,
            Phase.ANALYSIS,
        )

    def test_resuming_never_reruns_a_phase_the_state_says_is_done(self) -> None:
        for state, resume_at in RESUME_AFTER.items():
            remaining = PIPELINE[PIPELINE.index(resume_at) :]
            for phase in PIPELINE[: PIPELINE.index(resume_at)]:
                assert phase not in remaining, (
                    f"resuming from {state.value} would rerun {phase.value}"
                )


@pytest.mark.asyncio
class TestResumingARealRun:
    """The behaviour, not the table. These are what actually broke."""

    @respx.mock
    async def test_a_partial_run_can_be_continued(self) -> None:
        """The exact failure this phase fixes: the second run used to fail."""
        mock_everything()
        target = make_investigation()

        await run(target, until=Phase.DISCOVERY)
        assert target.status is InvestigationStatus.DISCOVERY

        _, second = await run(target)

        assert second.stop_reason is StopReason.COMPLETED  # type: ignore[attr-defined]
        assert target.status is InvestigationStatus.COMPLETED

    @respx.mock
    async def test_a_resumed_run_does_not_recollect(self) -> None:
        """The reason resuming is worth having: sources are not refetched."""
        mock_everything()
        target = make_investigation()

        await run(target, until=Phase.DISCOVERY)
        collected = len(target.evidence)
        assert collected > 0

        _, second = await run(target)
        ran = {phase.phase for phase in second.phases}  # type: ignore[attr-defined]

        assert Phase.DISCOVERY not in ran
        assert len(target.evidence) == collected

    @respx.mock
    async def test_a_resumed_run_still_runs_everything_left(self) -> None:
        mock_everything()
        target = make_investigation()

        await run(target, until=Phase.DISCOVERY)
        _, second = await run(target)

        ran = {phase.phase for phase in second.phases}  # type: ignore[attr-defined]
        assert ran == {
            Phase.CORRELATION,
            Phase.EXPANSION,
            Phase.VERIFICATION,
            Phase.ANALYSIS,
        }

    @respx.mock
    async def test_a_resumed_run_says_what_it_skipped(self) -> None:
        """A short phase table and a skipped one look identical without this."""
        mock_everything()
        target = make_investigation()

        await run(target, until=Phase.DISCOVERY)
        _, second = await run(target)

        notes = " ".join(second.notes)  # type: ignore[attr-defined]
        assert "resuming at correlation" in notes
        assert "discovery" in notes

    @respx.mock
    async def test_rerunning_a_finished_investigation_is_not_a_failure(self) -> None:
        """It used to fail on an illegal transition; it should just say so."""
        mock_everything()
        target = make_investigation()

        await run(target)
        assert target.status is InvestigationStatus.COMPLETED

        _, again = await run(target)

        assert again.stop_reason is StopReason.NOTHING_LEFT  # type: ignore[attr-defined]
        assert again.phases == []  # type: ignore[attr-defined]
        assert target.status is InvestigationStatus.COMPLETED

    @respx.mock
    async def test_a_paused_investigation_resumes_and_continues(self) -> None:
        mock_everything()
        target = make_investigation()

        await run(target, until=Phase.DISCOVERY)
        InvestigationService(investigations={target.id: target}).pause(
            target, reason="operator stepped away"
        )
        assert target.status is InvestigationStatus.PAUSED
        assert target.paused_from is InvestigationStatus.DISCOVERY

        _, second = await run(target)

        assert target.status is InvestigationStatus.COMPLETED
        ran = {phase.phase for phase in second.phases}  # type: ignore[attr-defined]
        assert Phase.DISCOVERY not in ran

    @respx.mock
    async def test_a_resumed_pause_says_where_it_came_from(self) -> None:
        mock_everything()
        target = make_investigation()

        await run(target, until=Phase.DISCOVERY)
        InvestigationService(investigations={target.id: target}).pause(target)

        _, second = await run(target)

        notes = " ".join(second.notes)  # type: ignore[attr-defined]
        assert "resumed from discovery" in notes

    @respx.mock
    async def test_a_fresh_run_reports_no_resume_notes(self) -> None:
        """The note must mean something; a run from CREATED skipped nothing."""
        mock_everything()

        _, result = await run(make_investigation())

        assert result.notes == []  # type: ignore[attr-defined]
