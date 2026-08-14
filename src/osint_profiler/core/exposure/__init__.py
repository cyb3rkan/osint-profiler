"""Scoring how much of a person is findable from public sources (§45),
and what that means for them (§46)."""

from osint_profiler.core.exposure.derive import RULES, Rule, derive_implications
from osint_profiler.core.exposure.engine import score_exposure
from osint_profiler.core.exposure.implications import (
    Implication,
    ImplicationKind,
    ImplicationReport,
)
from osint_profiler.core.exposure.model import (
    Dimension,
    DimensionScore,
    ExposureReport,
    Level,
    level_for,
)

__all__ = [
    "RULES",
    "Dimension",
    "DimensionScore",
    "ExposureReport",
    "Implication",
    "ImplicationKind",
    "ImplicationReport",
    "Level",
    "Rule",
    "derive_implications",
    "level_for",
    "score_exposure",
]
