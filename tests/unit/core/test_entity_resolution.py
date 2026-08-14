"""Entity resolution tests.

Merging two people is the worst failure this platform can produce: the report
that results reads as coherent and is wrong throughout, and nothing downstream
can detect it. So the tests that matter most here are the ones asserting the
resolver *refuses* to merge — on a common name, on a shared city, on a generic
handle, on accumulated weak agreement.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.entities.claims import (
    ClaimType,
    IdentityClaim,
    claims_from_evidence,
)
from osint_profiler.core.entities.resolver import (
    EntityResolver,
    IdentityCandidate,
    Verdict,
)
from osint_profiler.core.models import (
    Confidence,
    Evidence,
    EvidenceType,
    SourceReliability,
)


def evidence(
    value: str,
    *,
    data_type: EvidenceType = EvidenceType.OBSERVATION,
    evidence_id: str = "",
    confidence: float = 0.8,
    source_url: str | None = None,
) -> Evidence:
    return Evidence(
        id=evidence_id or f"ev-{abs(hash(value)) % 100000}",
        source_type="test",
        source_url=source_url,
        collector="test",
        data_type=data_type,
        raw_value=value,
        normalized_value=value,
        confidence=Confidence(score=confidence),
        source_reliability=SourceReliability.MEDIUM,
    )


def candidate(key: str, *records: Evidence) -> IdentityCandidate:
    return IdentityCandidate.from_evidence(key, list(records))


def claim(
    claim_type: ClaimType, value: str, *, confidence: float = 0.8
) -> IdentityClaim:
    return IdentityClaim(
        claim_type=claim_type,
        value=value,
        raw_value=value,
        evidence_id=f"ev-{value}",
        source_confidence=confidence,
    )


def from_claims(key: str, *claims: IdentityClaim) -> IdentityCandidate:
    return IdentityCandidate(
        key=key,
        claims=list(claims),
        evidence_ids=[c.evidence_id for c in claims],
    )


resolver = EntityResolver()


class TestRefusesToMergeStrangers:
    """The failure this component exists to prevent."""

    def test_a_shared_common_name_is_not_a_merge(self) -> None:
        """Thousands of people are called Mehmet Yılmaz."""
        left = from_claims("a", claim(ClaimType.DISPLAY_NAME, "mehmet yılmaz"))
        right = from_claims("b", claim(ClaimType.DISPLAY_NAME, "mehmet yılmaz"))

        assert resolver.resolve(left, right).is_merge is False

    def test_a_shared_city_is_not_a_merge(self) -> None:
        left = from_claims("a", claim(ClaimType.LOCATION, "istanbul"))
        right = from_claims("b", claim(ClaimType.LOCATION, "istanbul"))

        assert resolver.resolve(left, right).is_merge is False

    def test_a_shared_technology_is_not_a_merge(self) -> None:
        left = from_claims("a", claim(ClaimType.TECHNOLOGY, "python"))
        right = from_claims("b", claim(ClaimType.TECHNOLOGY, "python"))

        assert resolver.resolve(left, right).is_merge is False

    def test_a_generic_handle_is_not_a_merge(self) -> None:
        """Everyone's `admin` account is not one person's."""
        left = from_claims("a", claim(ClaimType.USERNAME, "admin"))
        right = from_claims("b", claim(ClaimType.USERNAME, "admin"))

        assert resolver.resolve(left, right).is_merge is False

    def test_a_very_short_handle_is_not_a_merge(self) -> None:
        left = from_claims("a", claim(ClaimType.USERNAME, "eks"))
        right = from_claims("b", claim(ClaimType.USERNAME, "eks"))

        assert resolver.resolve(left, right).is_merge is False

    def test_piles_of_weak_agreement_do_not_reach_a_merge(self) -> None:
        """The central rule: accumulation is not corroboration.

        Same common name, same city, same country, same employer, same
        languages. This describes a large fraction of an engineering team, and
        summing it is exactly how a resolver joins strangers.
        """
        weak = [
            claim(ClaimType.DISPLAY_NAME, "mehmet yılmaz"),
            claim(ClaimType.LOCATION, "istanbul"),
            claim(ClaimType.LOCATION, "türkiye"),
            claim(ClaimType.AFFILIATION, "example corp"),
            claim(ClaimType.TECHNOLOGY, "python"),
            claim(ClaimType.TECHNOLOGY, "docker"),
            claim(ClaimType.TECHNOLOGY, "kubernetes"),
        ]
        left = from_claims("a", *weak)
        right = from_claims("b", *weak)

        resolution = resolver.resolve(left, right)

        assert resolution.is_merge is False
        # No distinctive match among them, which is the reason it cannot merge
        # however many weak signals agree.
        assert resolution.signals
        assert all(
            s.claim_type not in {ClaimType.EMAIL, ClaimType.DOMAIN}
            for s in resolution.matches
        )

    def test_weak_agreement_cannot_merge_even_when_it_scores_highly(self) -> None:
        """The guard that catches a high score built from nothing distinctive."""
        weak = [claim(ClaimType.DISPLAY_NAME, "mehmet yılmaz")] + [
            claim(ClaimType.LOCATION, city)
            for city in ("istanbul", "türkiye", "marmara")
        ] + [
            claim(ClaimType.AFFILIATION, org)
            for org in ("example corp", "example uni", "example club")
        ] + [
            claim(ClaimType.TECHNOLOGY, tech)
            for tech in ("python", "go", "rust", "docker", "k8s", "aws", "linux")
        ]
        resolution = resolver.resolve(from_claims("a", *weak), from_claims("b", *weak))

        assert resolution.score >= resolver.same_threshold
        assert resolution.is_merge is False
        assert "nothing distinctive enough" in resolution.summary

    def test_that_refusal_is_still_reported_as_probably_same(self) -> None:
        """Refusing to merge is not the same as claiming they differ."""
        weak = [
            claim(ClaimType.DISPLAY_NAME, "mehmet yılmaz"),
            claim(ClaimType.LOCATION, "istanbul"),
            claim(ClaimType.AFFILIATION, "example corp"),
            claim(ClaimType.TECHNOLOGY, "python"),
            claim(ClaimType.TECHNOLOGY, "go"),
        ]
        resolution = resolver.resolve(from_claims("a", *weak), from_claims("b", *weak))

        assert resolution.verdict is Verdict.PROBABLY_SAME


class TestMergesOnDistinctiveEvidence:
    """A merge requires something that genuinely picks out one person."""

    def test_a_shared_email_reaches_the_same_person(self) -> None:
        left = from_claims(
            "a",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.DISPLAY_NAME, "erkan şahin"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.LOCATION, "elazığ"),
        )

        resolution = resolver.resolve(left, right)

        assert resolution.verdict is Verdict.SAME_PERSON
        assert resolution.is_merge is True

    def test_a_shared_profile_url_plus_a_name_reaches_the_same_person(self) -> None:
        left = from_claims(
            "a",
            claim(ClaimType.PROFILE_URL, "github.com/erkan-sahin"),
            claim(ClaimType.DISPLAY_NAME, "erkan şahin"),
            claim(ClaimType.USERNAME, "erkan-sahin"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.PROFILE_URL, "github.com/erkan-sahin"),
            claim(ClaimType.DISPLAY_NAME, "erkan şahin"),
            claim(ClaimType.USERNAME, "erkan-sahin"),
        )

        assert resolver.resolve(left, right).verdict is Verdict.SAME_PERSON

    def test_a_shared_owned_domain_is_strong(self) -> None:
        left = from_claims(
            "a",
            claim(ClaimType.DOMAIN, "erkan.example"),
            claim(ClaimType.DISPLAY_NAME, "erkan şahin"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.DOMAIN, "erkan.example"),
            claim(ClaimType.DISPLAY_NAME, "erkan şahin"),
        )

        assert resolver.resolve(left, right).verdict is Verdict.SAME_PERSON

    def test_a_distinctive_handle_alone_is_probable_not_certain(self) -> None:
        """One handle in common is a lead. It is not a person."""
        left = from_claims("a", claim(ClaimType.USERNAME, "erkan-sahin-1997"))
        right = from_claims("b", claim(ClaimType.USERNAME, "erkan-sahin-1997"))

        resolution = resolver.resolve(left, right)

        assert resolution.is_merge is False
        assert resolution.verdict in (Verdict.PROBABLY_SAME, Verdict.UNCERTAIN)


class TestConflictsAreAsymmetric:
    """A second value for an attribute is not proof of a second person."""

    def test_two_different_emails_are_not_a_conflict(self) -> None:
        """People hold several addresses at once."""
        left = from_claims(
            "a",
            claim(ClaimType.EMAIL, "erkan@work.example"),
            claim(ClaimType.USERNAME, "erkan-sahin-1997"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.EMAIL, "erkan@personal.example"),
            claim(ClaimType.USERNAME, "erkan-sahin-1997"),
        )

        resolution = resolver.resolve(left, right)

        assert resolution.conflicts == []

    def test_two_different_handles_are_not_a_conflict(self) -> None:
        left = from_claims(
            "a",
            claim(ClaimType.USERNAME, "erkan-dev"),
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.USERNAME, "esahin"),
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
        )

        assert resolver.resolve(left, right).conflicts == []

    def test_two_different_cities_are_a_weak_conflict(self) -> None:
        left = from_claims("a", claim(ClaimType.LOCATION, "elazığ"))
        right = from_claims("b", claim(ClaimType.LOCATION, "istanbul"))

        resolution = resolver.resolve(left, right)

        assert len(resolution.conflicts) == 1
        assert resolution.conflicts[0].weight < 0.2

    def test_a_location_conflict_mentions_change_over_time(self) -> None:
        """People move. The temporal layer decides; this one must not."""
        left = from_claims("a", claim(ClaimType.LOCATION, "elazığ"))
        right = from_claims("b", claim(ClaimType.LOCATION, "istanbul"))

        assert "change over time" in resolver.resolve(left, right).conflicts[0].detail

    def test_a_location_conflict_does_not_override_a_shared_email(self) -> None:
        """Moving city does not make someone a different person."""
        left = from_claims(
            "a",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.LOCATION, "elazığ"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.LOCATION, "istanbul"),
        )

        assert resolver.resolve(left, right).verdict is Verdict.SAME_PERSON

    def test_a_distinctive_match_does_not_silence_conflicts_entirely(self) -> None:
        """Softening a conflict is not the same as ignoring it.

        The conflict must still appear in the reasoning, or an operator loses
        the one visible sign that a merge deserves a second look.
        """
        left = from_claims(
            "a",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.LOCATION, "elazığ"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.LOCATION, "istanbul"),
        )

        resolution = resolver.resolve(left, right)

        assert len(resolution.conflicts) == 1
        assert any("location conflict" in line for line in resolution.explain())

    def test_a_conflict_still_lowers_the_score(self) -> None:
        agreeing = resolver.resolve(
            from_claims(
                "a",
                claim(ClaimType.EMAIL, "erkan@erkan.example"),
                claim(ClaimType.LOCATION, "elazığ"),
            ),
            from_claims(
                "b",
                claim(ClaimType.EMAIL, "erkan@erkan.example"),
                claim(ClaimType.LOCATION, "elazığ"),
            ),
        )
        conflicting = resolver.resolve(
            from_claims(
                "c",
                claim(ClaimType.EMAIL, "erkan@erkan.example"),
                claim(ClaimType.LOCATION, "elazığ"),
            ),
            from_claims(
                "d",
                claim(ClaimType.EMAIL, "erkan@erkan.example"),
                claim(ClaimType.LOCATION, "istanbul"),
            ),
        )

        assert conflicting.score < agreeing.score

    def test_conflicts_count_fully_when_nothing_distinctive_ties_the_two(self) -> None:
        """Without a strong match, a disagreement is the main evidence there is."""
        left = from_claims(
            "a",
            claim(ClaimType.TECHNOLOGY, "python"),
            claim(ClaimType.LOCATION, "elazığ"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.TECHNOLOGY, "python"),
            claim(ClaimType.LOCATION, "istanbul"),
        )

        assert resolver.resolve(left, right).is_merge is False

    def test_conflicts_across_several_attributes_reach_different(self) -> None:
        left = from_claims(
            "a",
            claim(ClaimType.DISPLAY_NAME, "erkan şahin"),
            claim(ClaimType.LOCATION, "elazığ"),
            claim(ClaimType.AFFILIATION, "example corp"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.DISPLAY_NAME, "ayşe demir"),
            claim(ClaimType.LOCATION, "berlin"),
            claim(ClaimType.AFFILIATION, "other gmbh"),
        )

        assert resolver.resolve(left, right).verdict is Verdict.DIFFERENT


class TestAmbiguityFavoursUncertainty:
    """Given doubt the answer is UNCERTAIN, never a guess."""

    def test_nothing_in_common_is_uncertain_not_different(self) -> None:
        """No overlap means nothing was established, either way."""
        left = from_claims("a", claim(ClaimType.USERNAME, "erkan"))
        right = from_claims("b", claim(ClaimType.TECHNOLOGY, "rust"))

        assert resolver.resolve(left, right).verdict is Verdict.UNCERTAIN

    def test_two_empty_candidates_are_uncertain(self) -> None:
        resolution = resolver.resolve(from_claims("a"), from_claims("b"))

        assert resolution.verdict is Verdict.UNCERTAIN
        assert resolution.score == 0.0

    def test_no_comparable_evidence_says_so(self) -> None:
        resolution = resolver.resolve(from_claims("a"), from_claims("b"))

        assert "share no identifier" in resolution.summary

    def test_the_score_never_goes_negative(self) -> None:
        left = from_claims(
            "a",
            claim(ClaimType.DISPLAY_NAME, "erkan şahin"),
            claim(ClaimType.LOCATION, "elazığ"),
            claim(ClaimType.AFFILIATION, "a corp"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.DISPLAY_NAME, "ayşe demir"),
            claim(ClaimType.LOCATION, "berlin"),
            claim(ClaimType.AFFILIATION, "b gmbh"),
        )

        assert resolver.resolve(left, right).score >= 0.0


class TestExplainability:
    """A wrong resolution must be traceable to the signal that was wrong."""

    def test_every_signal_is_reportable(self) -> None:
        left = from_claims(
            "a",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.LOCATION, "elazığ"),
        )
        right = from_claims(
            "b",
            claim(ClaimType.EMAIL, "erkan@erkan.example"),
            claim(ClaimType.LOCATION, "istanbul"),
        )

        lines = resolver.resolve(left, right).explain()

        assert any("email match" in line for line in lines)
        assert any("location conflict" in line for line in lines)

    def test_a_signal_describes_its_weight_and_direction(self) -> None:
        left = from_claims("a", claim(ClaimType.EMAIL, "erkan@erkan.example"))
        right = from_claims("b", claim(ClaimType.EMAIL, "erkan@erkan.example"))

        described = resolver.resolve(left, right).signals[0].describe()

        assert "match" in described
        assert "+" in described

    def test_a_resolution_names_the_evidence_behind_it(self) -> None:
        """An unsupported verdict is exactly what this platform refuses."""
        left = candidate("a", evidence("erkan@erkan.example", evidence_id="ev-1"))
        right = candidate("b", evidence("erkan@erkan.example", evidence_id="ev-2"))

        resolution = resolver.resolve(left, right)

        assert set(resolution.evidence_ids) == {"ev-1", "ev-2"}

    def test_the_summary_is_a_sentence_not_a_score(self) -> None:
        left = from_claims("a", claim(ClaimType.EMAIL, "erkan@erkan.example"))
        right = from_claims("b", claim(ClaimType.EMAIL, "erkan@erkan.example"))

        assert len(resolver.resolve(left, right).summary.split()) >= 4


class TestSourceTrustAffectsWeight:
    """A match on two weak sources is not a match on two strong ones."""

    def test_low_confidence_evidence_yields_a_weaker_match(self) -> None:
        strong_left = from_claims("a", claim(ClaimType.EMAIL, "e@x.example", confidence=0.9))
        strong_right = from_claims("b", claim(ClaimType.EMAIL, "e@x.example", confidence=0.9))
        weak_left = from_claims("c", claim(ClaimType.EMAIL, "e@x.example", confidence=0.3))
        weak_right = from_claims("d", claim(ClaimType.EMAIL, "e@x.example", confidence=0.3))

        strong = resolver.resolve(strong_left, strong_right).score
        weak = resolver.resolve(weak_left, weak_right).score

        assert weak < strong

    def test_the_weaker_side_governs(self) -> None:
        """One trustworthy source does not vouch for an untrustworthy one."""
        left = from_claims("a", claim(ClaimType.EMAIL, "e@x.example", confidence=0.95))
        right = from_claims("b", claim(ClaimType.EMAIL, "e@x.example", confidence=0.3))
        both_weak_l = from_claims("c", claim(ClaimType.EMAIL, "e@x.example", confidence=0.3))
        both_weak_r = from_claims("d", claim(ClaimType.EMAIL, "e@x.example", confidence=0.3))

        mixed = resolver.resolve(left, right).score
        weak = resolver.resolve(both_weak_l, both_weak_r).score

        assert mixed == pytest.approx(weak)


class TestClaimExtraction:
    """Evidence of every shape must reduce to comparable claims."""

    def test_an_email_is_recognized(self) -> None:
        claims = claims_from_evidence(evidence("erkan@example.com"))

        assert claims[0].claim_type is ClaimType.EMAIL

    def test_a_github_url_yields_a_profile_and_a_handle(self) -> None:
        """The handle is what links this account to one somewhere else."""
        claims = claims_from_evidence(
            evidence("https://github.com/erkan-sahin", data_type=EvidenceType.PROFILE)
        )

        types = {c.claim_type for c in claims}
        assert types == {ClaimType.PROFILE_URL, ClaimType.USERNAME}

    def test_a_medium_handle_prefix_is_stripped(self) -> None:
        claims = claims_from_evidence(evidence("https://medium.com/@erkan"))

        handle = next(c for c in claims if c.claim_type is ClaimType.USERNAME)
        assert handle.value == "erkan"

    def test_an_unknown_host_yields_a_domain_not_a_profile(self) -> None:
        """One URL on an unknown site is not one account."""
        claims = claims_from_evidence(evidence("https://blog.unknown.example/posts/1"))

        assert claims[0].claim_type is ClaimType.DOMAIN
        assert claims[0].value == "unknown.example"

    def test_a_lookalike_host_is_not_treated_as_the_real_platform(self) -> None:
        claims = claims_from_evidence(evidence("https://github.com.attacker.net/erkan"))

        assert all(c.claim_type is not ClaimType.PROFILE_URL for c in claims)

    def test_a_labelled_value_uses_its_prefix(self) -> None:
        claims = claims_from_evidence(evidence("author: Erkan Şahin"))

        assert claims[0].claim_type is ClaimType.DISPLAY_NAME
        assert claims[0].value == "erkan şahin"

    def test_a_technology_claim_is_recognized(self) -> None:
        claims = claims_from_evidence(evidence("uses: google-site-verification"))

        assert claims[0].claim_type is ClaimType.TECHNOLOGY

    def test_empty_evidence_yields_no_claims(self) -> None:
        assert claims_from_evidence(evidence("   ")) == []

    def test_every_claim_names_its_evidence(self) -> None:
        claims = claims_from_evidence(
            evidence("erkan@example.com", evidence_id="ev-42")
        )

        assert all(c.evidence_id == "ev-42" for c in claims)

    def test_turkish_casing_folds_names_but_not_handles(self) -> None:
        """`IŞIK` is `ışık` as a name; `ERKAN` is `erkan` as a handle."""
        name = claims_from_evidence(evidence("author: IŞIK Demir"))[0]
        handle = claims_from_evidence(evidence("https://github.com/ERKAN"))

        assert name.value == "ışık demir"
        assert any(c.value == "erkan" for c in handle)


class TestSpecificityDiscount:
    """A value many people share must count for less when it matches."""

    def test_a_generic_handle_is_discounted(self) -> None:
        generic = claim(ClaimType.USERNAME, "admin")
        specific = claim(ClaimType.USERNAME, "erkan-sahin-1997")

        assert generic.match_weight < specific.match_weight

    def test_a_short_handle_is_discounted(self) -> None:
        short = claim(ClaimType.USERNAME, "eks")
        long = claim(ClaimType.USERNAME, "erkan-sahin")

        assert short.match_weight < long.match_weight

    def test_a_freemail_address_is_slightly_discounted(self) -> None:
        """The mailbox still identifies one person; the domain says nothing."""
        free = claim(ClaimType.EMAIL, "erkan@gmail.com")
        corporate = claim(ClaimType.EMAIL, "erkan@corp.example")

        assert free.match_weight < corporate.match_weight

    def test_an_email_still_outweighs_a_location(self) -> None:
        assert (
            claim(ClaimType.EMAIL, "erkan@gmail.com").match_weight
            > claim(ClaimType.LOCATION, "istanbul").match_weight * 5
        )


class TestCandidateConstruction:
    def test_a_candidate_is_built_from_evidence(self) -> None:
        result = candidate(
            "a",
            evidence("erkan@example.com", evidence_id="ev-1"),
            evidence("https://github.com/erkan", evidence_id="ev-2"),
        )

        assert result.evidence_ids == ["ev-1", "ev-2"]
        assert ClaimType.EMAIL in result.claim_types()

    def test_values_of_returns_one_types_values(self) -> None:
        result = from_claims(
            "a",
            claim(ClaimType.LOCATION, "elazığ"),
            claim(ClaimType.LOCATION, "istanbul"),
            claim(ClaimType.EMAIL, "e@x.example"),
        )

        assert result.values_of(ClaimType.LOCATION) == {"elazığ", "istanbul"}


class TestEndToEnd:
    """Realistic evidence sets, resolved the way an investigation would."""

    def test_the_same_person_across_github_and_a_personal_site(self) -> None:
        github = candidate(
            "github",
            evidence("https://github.com/erkan-sahin", data_type=EvidenceType.PROFILE),
            evidence("author: Erkan Şahin"),
            evidence("https://erkan.example", data_type=EvidenceType.WEBSITE),
        )
        website = candidate(
            "website",
            evidence("https://erkan.example", data_type=EvidenceType.WEBSITE),
            evidence("author: Erkan Şahin"),
            evidence("https://github.com/erkan-sahin", data_type=EvidenceType.PROFILE),
        )

        assert resolver.resolve(github, website).verdict is Verdict.SAME_PERSON

    def test_two_developers_sharing_a_common_name_are_not_merged(self) -> None:
        """The realistic near-miss: same name, same city, same stack."""
        first = candidate(
            "a",
            evidence("author: Mehmet Yılmaz"),
            evidence("İstanbul"),
            evidence("Python"),
            evidence("https://github.com/myilmaz", data_type=EvidenceType.PROFILE),
        )
        second = candidate(
            "b",
            evidence("author: Mehmet Yılmaz"),
            evidence("İstanbul"),
            evidence("Python"),
            evidence("https://github.com/mehmet-y", data_type=EvidenceType.PROFILE),
        )

        assert resolver.resolve(first, second).is_merge is False
