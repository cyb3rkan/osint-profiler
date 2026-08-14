"""Seed intake — normalization, validation and deduplication.

Seeds are the starting points of an investigation. Two seeds that normalize to
the same value are one seed: counting them twice would inflate the seed
strength score and could open intelligence mode on evidence that isn't there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from osint_profiler.core.models import Seed, SeedType
from osint_profiler.core.seed.normalize import SeedValidationError, normalize_seed


class SeedError(ValueError):
    """Raised when seed input is invalid."""


class DuplicateSeedError(SeedError):
    """Raised when a seed with the same type and value already exists."""


@dataclass(slots=True)
class SeedService:
    """Normalizes, validates and stores seeds for a single investigation."""

    seeds: list[Seed] = field(default_factory=list)

    def create_seed(self, *, seed_type: SeedType, value: str) -> Seed:
        """Create a normalized seed from user input.

        Raises SeedError if the value is empty, malformed for its type, or a
        duplicate of a seed already supplied.
        """
        try:
            normalized = normalize_seed(seed_type, value)
        except SeedValidationError as exc:
            raise SeedError(str(exc)) from exc

        existing = self.find(seed_type=seed_type, value=normalized)
        if existing is not None:
            raise DuplicateSeedError(
                f"{seed_type.value} {normalized!r} was already supplied"
            )

        seed = Seed(id=str(uuid4()), seed_type=seed_type, value=normalized)
        self.seeds.append(seed)
        return seed

    def find(self, *, seed_type: SeedType, value: str) -> Seed | None:
        """Return an existing seed with this exact type and normalized value."""
        return next(
            (s for s in self.seeds if s.seed_type is seed_type and s.value == value),
            None,
        )

    def list_seeds(self, *, seed_type: SeedType | None = None) -> list[Seed]:
        """Return stored seeds, optionally filtered by type."""
        if seed_type is None:
            return list(self.seeds)
        return [s for s in self.seeds if s.seed_type is seed_type]

    def remove_seed(self, seed_id: str) -> bool:
        """Remove a seed by ID. Returns whether anything was removed."""
        for index, seed in enumerate(self.seeds):
            if seed.id == seed_id:
                del self.seeds[index]
                return True
        return False

    @classmethod
    def from_seeds(cls, seeds: list[Seed]) -> SeedService:
        """Build a service around seeds already attached to an investigation."""
        return cls(seeds=list(seeds))
