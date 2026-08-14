"""Running collectors without letting any one of them end the run.

Collectors are adapters onto other people's systems: APIs that change shape,
pages that stop existing, services that rate-limit. Treating any of those as
fatal would make an investigation only as reliable as its least reliable
source, so every failure is caught, recorded against the collector that
produced it, and reported alongside the results that did arrive.

The registry is also where scope is enforced as a backstop. Collectors are
expected to check their own derived targets, but a collector that forgets
should not be able to place out-of-scope evidence into the graph.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from osint_profiler.core.collectors.base import (
    Collector,
    CollectorContext,
    CollectorResult,
)
from osint_profiler.core.engagement.service import ScopeViolationError

#: How many collectors may run at once. Collectors are I/O-bound, but each is
#: already rate-limited per host by the HTTP client; this bounds the total.
DEFAULT_MAX_CONCURRENCY = 4


@dataclass(slots=True)
class CollectionRun:
    """The outcome of running a set of collectors."""

    results: list[CollectorResult] = field(default_factory=list)
    duration_seconds: float = 0.0

    @property
    def evidence(self) -> list:  # type: ignore[type-arg]
        """Every piece of evidence gathered, across all collectors."""
        return [item for result in self.results for item in result.evidence]

    @property
    def succeeded(self) -> list[CollectorResult]:
        return [r for r in self.results if r.succeeded]

    @property
    def failed(self) -> list[CollectorResult]:
        return [r for r in self.results if r.error is not None]

    @property
    def skipped(self) -> list[CollectorResult]:
        return [r for r in self.results if r.was_skipped]

    @property
    def all_failed(self) -> bool:
        """Whether every collector that ran failed.

        Worth distinguishing: one failure is a gap, total failure usually
        means something shared is broken — no network, no credentials.
        """
        ran = [r for r in self.results if not r.was_skipped]
        return bool(ran) and all(r.error is not None for r in ran)


class CollectorRegistry:
    """Holds collectors and runs them with failures isolated."""

    def __init__(self, *, max_concurrency: int = DEFAULT_MAX_CONCURRENCY) -> None:
        self._collectors: list[Collector] = []
        self.max_concurrency = max_concurrency

    def register(self, collector: Collector) -> None:
        """Add a collector, replacing any earlier one with the same name."""
        self._collectors = [c for c in self._collectors if c.name != collector.name]
        self._collectors.append(collector)

    def get(self, name: str) -> Collector | None:
        """Return a registered collector by name."""
        return next((c for c in self._collectors if c.name == name), None)

    def names(self) -> list[str]:
        return [c.name for c in self._collectors]

    def __len__(self) -> int:
        return len(self._collectors)

    def __contains__(self, name: str) -> bool:
        return any(c.name == name for c in self._collectors)

    async def run(
        self,
        context: CollectorContext,
        *,
        only: list[str] | None = None,
    ) -> CollectionRun:
        """Run the applicable collectors concurrently.

        Never raises on collector failure: each result reports its own outcome.
        """
        started = time.monotonic()
        selected = self._select(only)

        semaphore = asyncio.Semaphore(self.max_concurrency)
        results = await asyncio.gather(
            *(self._run_one(collector, context, semaphore) for collector in selected)
        )

        return CollectionRun(
            results=list(results),
            duration_seconds=time.monotonic() - started,
        )

    async def run_one(
        self, collector: Collector, context: CollectorContext
    ) -> CollectorResult:
        """Run a single collector with the same isolation."""
        return await self._run_one(collector, context, asyncio.Semaphore(1))

    def _select(self, only: list[str] | None) -> list[Collector]:
        """Return the collectors to run for this request."""
        if only is None:
            return list(self._collectors)
        wanted = set(only)
        return [c for c in self._collectors if c.name in wanted]

    async def _run_one(
        self,
        collector: Collector,
        context: CollectorContext,
        semaphore: asyncio.Semaphore,
    ) -> CollectorResult:
        """Run one collector, converting any failure into a recorded result."""
        if not collector.supports(context):
            return CollectorResult.skipped(
                collector.name, "no seeds this collector can work from"
            )

        started = time.monotonic()

        async with semaphore:
            try:
                result = await collector.collect(context)
            except ScopeViolationError as exc:
                # Not a malfunction: the collector correctly refused a target
                # outside the engagement. Recorded so it is visible.
                return self._finish(
                    CollectorResult.failure(
                        collector.name, f"refused out-of-scope target: {exc}"
                    ),
                    started,
                )
            except asyncio.CancelledError:
                # Cancellation is the caller shutting things down, not a
                # collector failing; it must keep propagating.
                raise
            except Exception as exc:
                return self._finish(
                    CollectorResult.failure(
                        collector.name, f"{type(exc).__name__}: {exc}"
                    ),
                    started,
                )

        result.collector_name = result.collector_name or collector.name
        return self._finish(self._enforce_scope(result, context), started)

    @staticmethod
    def _enforce_scope(
        result: CollectorResult, context: CollectorContext
    ) -> CollectorResult:
        """Drop evidence whose source falls outside the engagement.

        A backstop, not the primary control: collectors check their own
        targets. This catches the one that forgot, so unauthorized material
        cannot reach the graph through an oversight.
        """
        if not context.engagement.allowed_sources:
            return result

        kept = []
        for evidence in result.evidence:
            source = evidence.source_url
            if source and not context.in_scope(source):
                result.out_of_scope.append(source)
                continue
            kept.append(evidence)

        result.evidence = kept
        return result

    @staticmethod
    def _finish(result: CollectorResult, started: float) -> CollectorResult:
        """Stamp how long the collector took."""
        result.duration_seconds = time.monotonic() - started
        return result
