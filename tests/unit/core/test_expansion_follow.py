"""Tests for turning followed leads into collector seeds (§43)."""

from __future__ import annotations

from osint_profiler.core.expansion.follow import (
    SEED_TYPE_BY_LEAD,
    describe_hop,
    seed_from_lead,
)
from osint_profiler.core.expansion.model import Lead, LeadKind
from osint_profiler.core.models import SeedType


def make_lead(kind: LeadKind, target: str = "example.test", **kwargs: object) -> Lead:
    return Lead(kind=kind, target=target, **kwargs)  # type: ignore[arg-type]


class TestSeedConversion:
    def test_a_username_lead_becomes_a_username_seed(self) -> None:
        seed = seed_from_lead(make_lead(LeadKind.USERNAME, "cyb3rkan"))

        assert seed is not None
        assert seed.seed_type is SeedType.USERNAME
        assert seed.value == "cyb3rkan"

    def test_a_domain_lead_becomes_a_domain_seed(self) -> None:
        seed = seed_from_lead(make_lead(LeadKind.DOMAIN, "example.org"))

        assert seed is not None
        assert seed.seed_type is SeedType.DOMAIN

    def test_a_profile_lead_becomes_a_social_profile_seed(self) -> None:
        seed = seed_from_lead(make_lead(LeadKind.PROFILE, "github.com/someone"))

        assert seed is not None
        assert seed.seed_type is SeedType.PUBLIC_SOCIAL_PROFILE

    def test_each_seed_gets_its_own_id(self) -> None:
        first = seed_from_lead(make_lead(LeadKind.USERNAME, "a"))
        second = seed_from_lead(make_lead(LeadKind.USERNAME, "a"))

        assert first is not None and second is not None
        assert first.id != second.id

    def test_surrounding_whitespace_is_dropped(self) -> None:
        seed = seed_from_lead(make_lead(LeadKind.DOMAIN, "  example.org  "))

        assert seed is not None
        assert seed.value == "example.org"


class TestKindsWithNoSeedForm:
    """Not every lead is an identifier, and treating one as such is the risk."""

    def test_a_search_lead_becomes_nothing(self) -> None:
        """A query is a question, not a fact about the subject."""
        assert seed_from_lead(make_lead(LeadKind.SEARCH, "erkan sahin ankara")) is None

    def test_a_url_fetch_lead_becomes_nothing(self) -> None:
        """A fetch instruction is not an identity claim."""
        assert seed_from_lead(make_lead(LeadKind.FETCH_URL, "https://x.test/p")) is None

    def test_an_image_lead_becomes_nothing(self) -> None:
        """The file is already in hand; re-seeding it collects nothing new."""
        assert seed_from_lead(make_lead(LeadKind.IMAGE, "photo.jpg")) is None

    def test_the_excluded_kinds_are_absent_by_construction(self) -> None:
        """A later edit adding one of these should have to be deliberate."""
        for kind in (LeadKind.SEARCH, LeadKind.FETCH_URL, LeadKind.IMAGE):
            assert kind not in SEED_TYPE_BY_LEAD

    def test_an_empty_target_becomes_nothing(self) -> None:
        assert seed_from_lead(make_lead(LeadKind.USERNAME, "   ")) is None


class TestHopDescription:
    def test_a_hop_names_the_lead_and_its_origin(self) -> None:
        lead = make_lead(
            LeadKind.PROFILE,
            "github.com/someone",
            depth=2,
            origin="named on the PyPI profile",
        )

        line = describe_hop(lead)

        assert "hop 2" in line
        assert "github.com/someone" in line
        assert "named on the PyPI profile" in line

    def test_a_depth_zero_lead_still_reads_as_a_hop(self) -> None:
        """It is being followed, so calling it hop 0 would read as a seed."""
        assert describe_hop(make_lead(LeadKind.USERNAME, "a")).startswith("hop 1")

    def test_a_lead_with_no_origin_still_describes(self) -> None:
        line = describe_hop(make_lead(LeadKind.DOMAIN, "example.org"))

        assert "example.org" in line
        assert not line.rstrip().endswith("—")
