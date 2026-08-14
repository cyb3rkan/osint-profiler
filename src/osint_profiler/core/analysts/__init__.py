"""AI analysts: what a model may do with what the collectors observed.

Every analyst here reads evidence and produces inferences or opinions. None of
them produces evidence — §16 holds, and the domain model enforces it: an
`Inference` cannot be constructed without citing something.

None of them decides, either. The evidence analyst records inferences beside
the observations they rest on; the identity analyst records a second opinion
beside the resolver's verdict, and never in place of it (§38).
"""

from __future__ import annotations

from osint_profiler.core.analysts.evidence import (
    AnalysisReport,
    AnalyzedFinding,
    EvidenceAnalyst,
)
from osint_profiler.core.analysts.identity import (
    IdentityAnalyst,
    IdentityReport,
    SecondOpinion,
)
from osint_profiler.core.analysts.planner import (
    PlanningAnalyst,
    PlanningReport,
    Suggestion,
)
from osint_profiler.core.analysts.timeline import (
    TemporalReading,
    TimelineAnalysisReport,
    TimelineAnalyst,
)

__all__ = [
    "AnalysisReport",
    "AnalyzedFinding",
    "EvidenceAnalyst",
    "IdentityAnalyst",
    "IdentityReport",
    "PlanningAnalyst",
    "PlanningReport",
    "SecondOpinion",
    "Suggestion",
    "TemporalReading",
    "TimelineAnalysisReport",
    "TimelineAnalyst",
]
