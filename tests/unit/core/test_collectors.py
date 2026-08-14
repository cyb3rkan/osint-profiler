"""Collector framework tests.

Two properties dominate: a failing collector must not end the run, and no
collector may place evidence from outside the engagement into the graph.
"""

from __future__ import annotations

import asyncio

import pytest

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.engagement.service import (
    EngagementService,
    ScopeViolationError,
)
from osint_profiler.core.models import (
    Confidence,
    Engagement,
    EngagementType,
    Evidence,
    EvidenceType,
    Seed,
    SeedType,
)

pytestmark = pytest.mark.asyncio


def make_engagement(*, allowed_sources: list[str] | None = None) -> Engagement:
    return Engagement(
        id="eng-1",
        engagement_type=EngagementType.SELF_ASSESSMENT,
        name="Test engagement",
        allowed_sources=allowed_sources or [],
    )


def make_context(
    *,
    seeds: list[Seed] | None = None,
    allowed_sources: list[str] | None = None,
) -> CollectorContext:
    return CollectorContext(
        investigation_id="inv-1",
        engagement=make_engagement(allowed_sources=allowed_sources),
        seeds=seeds or [],
        engagements=EngagementService(),
    )


def make_evidence(evidence_id: str, source_url: str | None = None) -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="website",
        source_url=source_url,
        collector="test",
        data_type=EvidenceType.WEBSITE,
        raw_value=f"raw-{evidence_id}",
        normalized_value=f"norm-{evidence_id}",
        confidence=Confidence(score=0.5),
    )


class WorkingCollector(Collector):
    name = "working"

    def __init__(self, evidence: list[Evidence] | None = None) -> None:
        self._evidence = evidence or [make_evidence("ev-1")]

    async def collect(self, context: CollectorContext) -> CollectorResult:
        return CollectorResult(collector_name=self.name, evidence=list(self._evidence))


class FailingCollector(Collector):
    name = "failing"

    def __init__(self, exc: Exception | None = None) -> None:
        self._exc = exc or RuntimeError("upstream exploded")

    async def collect(self, context: CollectorContext) -> CollectorResult:
        raise self._exc


class SeedDependentCollector(Collector):
    name = "needs-username"
    required_seed_types = frozenset({SeedType.USERNAME})

    async def collect(self, context: CollectorContext) -> CollectorResult:
        return CollectorResult(collector_name=self.name, evidence=[make_evidence("ev-u")])


class TestFailureIsolation:
    """One broken adapter must not end an investigation."""

    async def test_a_failing_collector_does_not_stop_the_others(self) -> None:
        registry = CollectorRegistry()
        registry.register(FailingCollector())
        registry.register(WorkingCollector())

        run = await registry.run(make_context())

        assert len(run.results) == 2
        assert len(run.succeeded) == 1
        assert len(run.failed) == 1

    async def test_the_failure_is_recorded_not_swallowed(self) -> None:
        registry = CollectorRegistry()
        registry.register(FailingCollector())

        run = await registry.run(make_context())

        assert run.failed[0].error is not None
        assert "upstream exploded" in run.failed[0].error

    async def test_evidence_from_healthy_collectors_survives(self) -> None:
        registry = CollectorRegistry()
        registry.register(FailingCollector())
        registry.register(WorkingCollector())

        run = await registry.run(make_context())

        assert len(run.evidence) == 1

    @pytest.mark.parametrize(
        "exc",
        [
            RuntimeError("boom"),
            ValueError("bad parse"),
            KeyError("missing"),
            TimeoutError("slow"),
        ],
    )
    async def test_any_exception_type_is_contained(self, exc: Exception) -> None:
        registry = CollectorRegistry()
        registry.register(FailingCollector(exc))

        run = await registry.run(make_context())

        assert len(run.failed) == 1

    async def test_cancellation_still_propagates(self) -> None:
        """Cancellation is the caller shutting down, not a collector failing."""
        registry = CollectorRegistry()
        registry.register(FailingCollector(asyncio.CancelledError()))

        with pytest.raises(asyncio.CancelledError):
            await registry.run(make_context())

    async def test_total_failure_is_distinguishable(self) -> None:
        """Everything failing usually means something shared is broken."""
        registry = CollectorRegistry()
        registry.register(FailingCollector())

        run = await registry.run(make_context())

        assert run.all_failed is True

    async def test_partial_failure_is_not_total_failure(self) -> None:
        registry = CollectorRegistry()
        registry.register(FailingCollector())
        registry.register(WorkingCollector())

        run = await registry.run(make_context())

        assert run.all_failed is False


class TestScopeEnforcement:
    """The engagement is the authorization record; nothing outside it counts."""

    async def test_out_of_scope_evidence_is_dropped(self) -> None:
        """Backstop for a collector that forgot to check its own targets."""
        registry = CollectorRegistry()
        registry.register(
            WorkingCollector(
                [
                    make_evidence("in", "https://example.com/a"),
                    make_evidence("out", "https://unrelated.org/b"),
                ]
            )
        )

        run = await registry.run(make_context(allowed_sources=["example.com"]))

        assert [e.id for e in run.evidence] == ["in"]
        assert run.results[0].out_of_scope == ["https://unrelated.org/b"]

    async def test_subdomains_of_scope_are_kept(self) -> None:
        registry = CollectorRegistry()
        registry.register(
            WorkingCollector([make_evidence("sub", "https://blog.example.com/a")])
        )

        run = await registry.run(make_context(allowed_sources=["example.com"]))

        assert len(run.evidence) == 1

    async def test_lookalike_host_is_dropped(self) -> None:
        registry = CollectorRegistry()
        registry.register(
            WorkingCollector([make_evidence("fake", "https://example.com.attacker.net/x")])
        )

        run = await registry.run(make_context(allowed_sources=["example.com"]))

        assert run.evidence == []

    async def test_unrestricted_engagement_keeps_everything(self) -> None:
        registry = CollectorRegistry()
        registry.register(
            WorkingCollector([make_evidence("any", "https://anywhere.example/x")])
        )

        run = await registry.run(make_context())

        assert len(run.evidence) == 1

    async def test_context_check_scope_raises_for_unauthorized_target(self) -> None:
        context = make_context(allowed_sources=["example.com"])

        with pytest.raises(ScopeViolationError):
            context.check_scope("https://unrelated.org/page")

    async def test_context_in_scope_filters_without_raising(self) -> None:
        context = make_context(allowed_sources=["example.com"])

        assert context.in_scope("https://example.com/a") is True
        assert context.in_scope("https://unrelated.org/b") is False

    async def test_scope_violation_from_a_collector_is_recorded(self) -> None:
        class Overreaching(Collector):
            name = "overreaching"

            async def collect(self, ctx: CollectorContext) -> CollectorResult:
                ctx.check_scope("https://unrelated.org/page")
                return CollectorResult(collector_name=self.name)

        registry = CollectorRegistry()
        registry.register(Overreaching())

        run = await registry.run(make_context(allowed_sources=["example.com"]))

        assert len(run.failed) == 1
        assert "out-of-scope" in (run.failed[0].error or "")


class TestApplicability:
    """A collector with nothing to work from is skipped, not silently empty."""

    async def test_collector_without_its_seed_type_is_skipped(self) -> None:
        registry = CollectorRegistry()
        registry.register(SeedDependentCollector())

        run = await registry.run(
            make_context(seeds=[Seed(id="s", seed_type=SeedType.CITY, value="Elazığ")])
        )

        assert len(run.skipped) == 1
        assert run.evidence == []

    async def test_collector_with_its_seed_type_runs(self) -> None:
        registry = CollectorRegistry()
        registry.register(SeedDependentCollector())

        run = await registry.run(
            make_context(seeds=[Seed(id="s", seed_type=SeedType.USERNAME, value="erkan")])
        )

        assert len(run.succeeded) == 1

    async def test_collector_without_requirements_always_runs(self) -> None:
        registry = CollectorRegistry()
        registry.register(WorkingCollector())

        run = await registry.run(make_context())

        assert len(run.succeeded) == 1

    async def test_skipped_is_not_failed(self) -> None:
        """Reporting a skip as a failure would invent a malfunction."""
        registry = CollectorRegistry()
        registry.register(SeedDependentCollector())

        run = await registry.run(make_context())

        assert run.failed == []
        assert run.all_failed is False


class TestRegistry:
    async def test_registers_and_finds_collectors(self) -> None:
        registry = CollectorRegistry()
        registry.register(WorkingCollector())

        assert "working" in registry
        assert registry.get("working") is not None
        assert registry.names() == ["working"]

    async def test_re_registering_replaces_rather_than_duplicates(self) -> None:
        registry = CollectorRegistry()
        registry.register(WorkingCollector())
        registry.register(WorkingCollector())

        assert len(registry) == 1

    async def test_can_run_a_named_subset(self) -> None:
        registry = CollectorRegistry()
        registry.register(WorkingCollector())
        registry.register(FailingCollector())

        run = await registry.run(make_context(), only=["working"])

        assert [r.collector_name for r in run.results] == ["working"]

    async def test_running_an_empty_registry_is_not_an_error(self) -> None:
        run = await CollectorRegistry().run(make_context())

        assert run.results == []
        assert run.all_failed is False

    async def test_run_one_isolates_failure_too(self) -> None:
        registry = CollectorRegistry()
        result = await registry.run_one(FailingCollector(), make_context())

        assert result.error is not None

    async def test_collectors_run_concurrently(self) -> None:
        """Collectors are I/O-bound; running them in series wastes the budget."""

        class Slow(Collector):
            def __init__(self, name: str) -> None:
                self.name = name

            async def collect(self, ctx: CollectorContext) -> CollectorResult:
                await asyncio.sleep(0.05)
                return CollectorResult(collector_name=self.name)

        registry = CollectorRegistry(max_concurrency=4)
        for index in range(4):
            registry.register(Slow(f"slow-{index}"))

        run = await registry.run(make_context())

        assert len(run.succeeded) == 4
        assert run.duration_seconds < 0.15


class TestContextHelpers:
    async def test_seeds_of_filters_by_type(self) -> None:
        context = make_context(
            seeds=[
                Seed(id="1", seed_type=SeedType.USERNAME, value="erkan"),
                Seed(id="2", seed_type=SeedType.CITY, value="Elazığ"),
            ]
        )

        assert context.seed_values(SeedType.USERNAME) == ["erkan"]

    async def test_seeds_of_accepts_several_types(self) -> None:
        context = make_context(
            seeds=[
                Seed(id="1", seed_type=SeedType.USERNAME, value="erkan"),
                Seed(id="2", seed_type=SeedType.EMAIL, value="a@example.com"),
                Seed(id="3", seed_type=SeedType.CITY, value="Elazığ"),
            ]
        )

        found = context.seeds_of(SeedType.USERNAME, SeedType.EMAIL)

        assert len(found) == 2

    async def test_engagement_id_is_exposed(self) -> None:
        assert make_context().engagement_id == "eng-1"


class TestResultReporting:
    async def test_timing_is_recorded(self) -> None:
        registry = CollectorRegistry()
        registry.register(WorkingCollector())

        run = await registry.run(make_context())

        assert run.results[0].duration_seconds >= 0
        assert run.duration_seconds >= 0

    async def test_empty_and_failed_are_distinguishable(self) -> None:
        """A collector that found nothing is not one that malfunctioned."""

        class EmptyCollector(Collector):
            name = "empty"

            async def collect(self, ctx: CollectorContext) -> CollectorResult:
                return CollectorResult(collector_name=self.name)

        registry = CollectorRegistry()
        registry.register(EmptyCollector())
        registry.register(FailingCollector())

        run = await registry.run(make_context())

        empty = next(r for r in run.results if r.collector_name == "empty")
        failed = next(r for r in run.results if r.collector_name == "failing")

        assert empty.succeeded is True
        assert empty.evidence == []
        assert failed.succeeded is False
