"""Unit tests for the seed intake service."""

from __future__ import annotations

import pytest

from osint_profiler.core.models import Seed, SeedType
from osint_profiler.core.seed.service import (
    DuplicateSeedError,
    SeedError,
    SeedService,
)


def test_seed_service_normalizes_username_and_full_name() -> None:
    service = SeedService()
    username = service.create_seed(seed_type=SeedType.USERNAME, value="ERKAN")
    full_name = service.create_seed(seed_type=SeedType.FULL_NAME, value="erkan sahin")

    assert username.value == "erkan"
    assert full_name.value == "Erkan Sahin"


def test_seed_service_rejects_empty_values() -> None:
    service = SeedService()

    with pytest.raises(SeedError, match="required"):
        service.create_seed(seed_type=SeedType.EMAIL, value="   ")


def test_seed_service_lists_created_seeds() -> None:
    service = SeedService()
    service.create_seed(seed_type=SeedType.DOMAIN, value="Example.COM")

    assert len(service.list_seeds()) == 1


class TestDeduplication:
    """Two seeds that normalize alike are one seed.

    Counting them twice would inflate seed strength and could open
    intelligence mode on distinctiveness that isn't there.
    """

    def test_identical_seed_is_rejected(self) -> None:
        service = SeedService()
        service.create_seed(seed_type=SeedType.USERNAME, value="erkan")

        with pytest.raises(DuplicateSeedError, match="already supplied"):
            service.create_seed(seed_type=SeedType.USERNAME, value="erkan")

    def test_duplicate_after_normalization_is_rejected(self) -> None:
        service = SeedService()
        service.create_seed(seed_type=SeedType.USERNAME, value="erkan")

        with pytest.raises(DuplicateSeedError):
            service.create_seed(seed_type=SeedType.USERNAME, value="  ERKAN  ")

    def test_duplicate_is_not_stored(self) -> None:
        service = SeedService()
        service.create_seed(seed_type=SeedType.EMAIL, value="a@example.com")
        with pytest.raises(DuplicateSeedError):
            service.create_seed(seed_type=SeedType.EMAIL, value="A@EXAMPLE.COM")

        assert len(service.list_seeds()) == 1

    def test_same_value_under_different_type_is_allowed(self) -> None:
        """'erkan' as a username and as an alias are distinct claims."""
        service = SeedService()
        service.create_seed(seed_type=SeedType.USERNAME, value="erkan")
        service.create_seed(seed_type=SeedType.KNOWN_ALIAS, value="erkan")

        assert len(service.list_seeds()) == 2


class TestFiltering:
    def test_list_by_type(self) -> None:
        service = SeedService()
        service.create_seed(seed_type=SeedType.USERNAME, value="erkan")
        service.create_seed(seed_type=SeedType.CITY, value="Elazığ")

        usernames = service.list_seeds(seed_type=SeedType.USERNAME)
        assert [s.value for s in usernames] == ["erkan"]

    def test_find_locates_existing_seed(self) -> None:
        service = SeedService()
        service.create_seed(seed_type=SeedType.CITY, value="Elazığ")

        assert service.find(seed_type=SeedType.CITY, value="Elazığ") is not None
        assert service.find(seed_type=SeedType.CITY, value="Ankara") is None


class TestRemoval:
    def test_remove_existing_seed(self) -> None:
        service = SeedService()
        seed = service.create_seed(seed_type=SeedType.USERNAME, value="erkan")

        assert service.remove_seed(seed.id) is True
        assert service.list_seeds() == []

    def test_remove_unknown_seed_reports_false(self) -> None:
        service = SeedService()
        assert service.remove_seed("nope") is False

    def test_removed_value_can_be_added_again(self) -> None:
        service = SeedService()
        seed = service.create_seed(seed_type=SeedType.USERNAME, value="erkan")
        service.remove_seed(seed.id)

        assert service.create_seed(seed_type=SeedType.USERNAME, value="erkan")


class TestFromSeeds:
    def test_wraps_existing_investigation_seeds(self) -> None:
        existing = [Seed(id="s-1", seed_type=SeedType.USERNAME, value="erkan")]
        service = SeedService.from_seeds(existing)

        assert len(service.list_seeds()) == 1
        with pytest.raises(DuplicateSeedError):
            service.create_seed(seed_type=SeedType.USERNAME, value="erkan")

    def test_does_not_mutate_the_source_list(self) -> None:
        existing = [Seed(id="s-1", seed_type=SeedType.USERNAME, value="erkan")]
        service = SeedService.from_seeds(existing)
        service.create_seed(seed_type=SeedType.CITY, value="Elazığ")

        assert len(existing) == 1
