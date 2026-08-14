"""Tests for export masking (§49, §52).

Masking is the only place in the platform that deliberately destroys data, and
it can fail in two opposite directions. Withhold too little and contact details
leave the machine in a file the operator thought was safe. Withhold too much and
a finding is silently lost — a username that happened to contain an `@`, a
profile URL that *was* the discovery.

The tests below pin both edges, plus the property that matters more than either:
a withheld value must stay visibly withheld. A masked field that vanishes is
indistinguishable from a field nothing found, and those are opposite
intelligence findings.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.reporting.masking import (
    MASK_MARKER,
    MaskPolicy,
    describe,
    mask_url,
    mask_value,
)


class TestPolicyCapabilities:
    """Each level's promises, stated once so callers need not infer them."""

    def test_none_withholds_nothing(self) -> None:
        assert MaskPolicy.NONE.masks_contact is False
        assert MaskPolicy.NONE.drops_raw is False
        assert MaskPolicy.NONE.reduces_urls is False

    def test_standard_withholds_contact_and_raw_but_keeps_urls(self) -> None:
        """A profile URL is often the finding itself."""
        assert MaskPolicy.STANDARD.masks_contact is True
        assert MaskPolicy.STANDARD.drops_raw is True
        assert MaskPolicy.STANDARD.reduces_urls is False

    def test_strict_also_reduces_urls(self) -> None:
        assert MaskPolicy.STRICT.reduces_urls is True


class TestEmailMasking:
    """The domain is usually the intelligence; the local part is what makes
    the address contactable."""

    def test_none_leaves_the_address_intact(self) -> None:
        assert (
            mask_value("erkan@example.com", policy=MaskPolicy.NONE, data_type="email")
            == "erkan@example.com"
        )

    def test_standard_keeps_the_domain(self) -> None:
        """`@university.edu` establishes enrolment; the local part does not."""
        assert (
            mask_value(
                "erkan@example.com", policy=MaskPolicy.STANDARD, data_type="email"
            )
            == f"{MASK_MARKER}@example.com"
        )

    def test_strict_keeps_neither(self) -> None:
        """A domain plus a name often reconstructs the address."""
        assert (
            mask_value(
                "erkan@example.com", policy=MaskPolicy.STRICT, data_type="email"
            )
            == MASK_MARKER
        )

    def test_a_malformed_address_is_fully_withheld(self) -> None:
        """Failing closed: an unparseable value must not be assumed harmless."""
        assert (
            mask_value(
                "not-an-address", policy=MaskPolicy.STANDARD, data_type="email"
            )
            == MASK_MARKER
        )

    def test_an_empty_value_stays_empty(self) -> None:
        """Nothing found must not become something withheld."""
        assert mask_value("", policy=MaskPolicy.STRICT, data_type="email") == ""


class TestOnlyContactTypesAreMasked:
    """Masking a value that was not contact data costs a finding and buys
    nothing."""

    @pytest.mark.parametrize("policy", [MaskPolicy.STANDARD, MaskPolicy.STRICT])
    @pytest.mark.parametrize(
        "data_type", ["username", "profile", "website", "observation", "document"]
    )
    def test_non_contact_values_travel_intact(
        self, policy: MaskPolicy, data_type: str
    ) -> None:
        assert (
            mask_value("erkan-sahin", policy=policy, data_type=data_type)
            == "erkan-sahin"
        )

    def test_a_username_containing_an_at_sign_is_not_mistaken_for_an_email(
        self,
    ) -> None:
        """Dispatch is on the platform's own classification, not on a regex —
        sniffing would mask the handle that was the discovery."""
        assert (
            mask_value("@erkan", policy=MaskPolicy.STRICT, data_type="username")
            == "@erkan"
        )

    @pytest.mark.parametrize("data_type", ["email", "phone", "contact"])
    def test_contact_types_are_withheld(self, data_type: str) -> None:
        masked = mask_value("value", policy=MaskPolicy.STRICT, data_type=data_type)
        assert MASK_MARKER in masked


class TestUrlMasking:
    def test_none_and_standard_leave_urls_intact(self) -> None:
        url = "https://github.com/user/repo?x=1"
        assert mask_url(url, policy=MaskPolicy.NONE) == url
        assert mask_url(url, policy=MaskPolicy.STANDARD) == url

    def test_strict_keeps_only_the_host(self) -> None:
        assert (
            mask_url("https://github.com/user/repo?x=1", policy=MaskPolicy.STRICT)
            == f"https://github.com/{MASK_MARKER}"
        )

    def test_a_missing_url_stays_missing(self) -> None:
        """§22: unciteable evidence must not be dressed up as withheld."""
        assert mask_url(None, policy=MaskPolicy.STRICT) is None

    def test_an_unparseable_url_is_fully_withheld(self) -> None:
        assert mask_url("not a url", policy=MaskPolicy.STRICT) == MASK_MARKER


class TestTheNoteDescribesWhatHappened:
    def test_an_unmasked_export_claims_nothing(self) -> None:
        note = describe(MaskPolicy.NONE)
        assert note.applied == ()

    def test_strict_names_every_step_it_took(self) -> None:
        applied = describe(MaskPolicy.STRICT).applied

        assert any("raw source text" in line for line in applied)
        assert any("contact values" in line for line in applied)
        assert any("URLs" in line for line in applied)

    def test_standard_does_not_claim_to_have_reduced_urls(self) -> None:
        """Overstating what was withheld invites sharing the file too widely."""
        applied = describe(MaskPolicy.STANDARD).applied
        assert not any("URL" in line for line in applied)

    @pytest.mark.parametrize("policy", list(MaskPolicy))
    def test_the_limitation_is_stated_at_every_level(
        self, policy: MaskPolicy
    ) -> None:
        """Including NONE. Masking never anonymises, and a file that implies
        otherwise gets shared further than its contents justify."""
        assert "does not anonymise" in describe(policy).limitation
