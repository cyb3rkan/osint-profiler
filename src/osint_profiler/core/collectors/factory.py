"""Which collectors an investigation runs, and why depth changes the answer.

The orchestrator needs a roster. Building it here rather than inside the
orchestrator keeps one decision in one place: adding a collector means adding
it to this module and nowhere else.

Depth selects the roster, and that selection is what QUICK actually *is*. A
QUICK run is not a STANDARD run in a hurry — it is a narrower one. The
distinction matters because the two ways of being fast have different failure
modes:

**Narrowing the roster** produces a run that did less and knows which sources
it never asked. That absence is reportable: the gaps engine sees an area with
nothing in it, and an operator reads "we did not look there".

**Rushing every collector** produces a run that asked everything badly — a
truncated fetch here, a skipped page there — and the resulting thinness is
scattered across every area with nothing to point at. Nobody can tell which
findings are thin because the source was thin and which because the run was.

So QUICK drops collectors rather than hurrying them, and the ones it keeps run
under the same rules as everywhere else. Each collector's own per-depth limits
still apply on top: this module decides *whether* a source is asked, and the
collector decides how deeply.

The one collector every depth keeps is the username sweep. It is the cheapest
way to turn a handle into corroboration, and an investigation that skipped it
would be missing the thing most likely to anchor an identity.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from osint_profiler.core.collectors.base import Collector
from osint_profiler.core.collectors.document.collector import DocumentCollector
from osint_profiler.core.collectors.domain.collector import DomainCollector
from osint_profiler.core.collectors.github.collector import GitHubCollector
from osint_profiler.core.collectors.registry import CollectorRegistry
from osint_profiler.core.collectors.username.collector import UsernameCollector
from osint_profiler.core.collectors.visual.collector import VisualCollector
from osint_profiler.core.collectors.web.collector import WebsiteCollector
from osint_profiler.core.models import InvestigationDepth

#: Every collector the platform knows how to run, by name. Constructors take
#: no arguments: a collector reads what it needs from the context it is given,
#: which is what keeps an unguarded client or an unmetered budget out of them.
COLLECTOR_FACTORIES: dict[str, Callable[[], Collector]] = {
    "username": UsernameCollector,
    "website": WebsiteCollector,
    "github": GitHubCollector,
    "domain": DomainCollector,
    "document": DocumentCollector,
    "visual": VisualCollector,
}

#: Which collectors each depth runs.
#:
#: QUICK keeps the three that turn a supplied identifier into corroboration
#: directly — a handle checked across platforms, a page the operator already
#: named, and an image they already handed over. All three work from what the
#: operator gave rather than from anything derived, which is what makes them
#: cheap and what makes them safe to run before an identity is well
#: established. Images earn their place at every depth because a local one
#: costs a file read and no requests at all, and because an operator who
#: supplied a photograph is asking about that photograph.
#:
#: STANDARD adds the sources that need a derived starting point: GitHub from a
#: handle, domains from a website. DEEP adds documents, which are the most
#: expensive to fetch and parse and the least likely to be about the subject.
COLLECTORS_BY_DEPTH: dict[InvestigationDepth, tuple[str, ...]] = {
    InvestigationDepth.QUICK: ("username", "website", "visual"),
    InvestigationDepth.STANDARD: ("username", "website", "github", "domain", "visual"),
    InvestigationDepth.DEEP: (
        "username",
        "website",
        "github",
        "domain",
        "document",
        "visual",
    ),
}


def build_registry(
    depth: InvestigationDepth = InvestigationDepth.STANDARD,
    *,
    only: list[str] | None = None,
    image_root: Path | None = None,
) -> CollectorRegistry:
    """Build the roster for a depth.

    `only` narrows it further, for an operator who wants one source. Names it
    does not recognize are refused rather than ignored: a typo that silently
    ran nothing would look exactly like a source with nothing to say.

    `image_root` is the one piece of configuration a collector cannot read from
    its context, because it is not about this run — it is the boundary the
    operator draws around what the platform may read off their disk. Absent, no
    local image is read at all: an image seed is operator text that becomes a
    filesystem read, and defaulting that to "anywhere" is not a default anybody
    should get by accident.
    """
    registry = CollectorRegistry()

    selected = COLLECTORS_BY_DEPTH[depth]
    if only is not None:
        unknown = [name for name in only if name not in COLLECTOR_FACTORIES]
        if unknown:
            raise ValueError(
                f"Unknown collector(s): {', '.join(sorted(unknown))}. "
                f"Known: {', '.join(sorted(COLLECTOR_FACTORIES))}"
            )
        wanted = set(only)
        selected = tuple(name for name in selected if name in wanted)

    for name in selected:
        collector = COLLECTOR_FACTORIES[name]()
        if isinstance(collector, VisualCollector):
            collector.image_root = image_root
        registry.register(collector)

    return registry


def collector_names(depth: InvestigationDepth) -> tuple[str, ...]:
    """The collectors this depth would run."""
    return COLLECTORS_BY_DEPTH[depth]


def skipped_at(depth: InvestigationDepth) -> tuple[str, ...]:
    """The collectors this depth does not run.

    Reported so an operator reading a thin QUICK result can tell a source that
    found nothing from one that was never asked — the two are the same shape
    in a report that does not separate them.
    """
    running = set(COLLECTORS_BY_DEPTH[depth])
    return tuple(
        name for name in COLLECTOR_FACTORIES if name not in running
    )
