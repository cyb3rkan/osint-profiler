"""Seed strength scoring tests.

The rule under test throughout: strength comes from distinctiveness, not from
how many seeds were supplied.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from osint_profiler.core.models import Seed, SeedType
from osint_profiler.core.scoring.distinctiveness import assess
from osint_profiler.core.scoring.seed_strength import (
    SeedStrengthLevel,
    SeedStrengthScorer,
)
from osint_profiler.core.seed.normalize import normalize_seed


def sd(seed_type: SeedType, value: str, seed_id: str = "s") -> Seed:
    return Seed(id=seed_id, seed_type=seed_type, value=value)


@pytest.fixture
def scorer() -> SeedStrengthScorer:
    return SeedStrengthScorer()


class TestPromptExamples:
    """The worked examples from the project specification, as the gate reads them."""

    def test_name_alone_is_insufficient(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score([sd(SeedType.FULL_NAME, "Erkan Şahin")])

        assert result.strength is SeedStrengthLevel.INSUFFICIENT_SEED
        assert not result.opens_intelligence_mode

    def test_name_city_username_profile_needs_one_more_seed(
        self, scorer: SeedStrengthScorer
    ) -> None:
        """The specification calls this strong. A live run showed that nothing
        in it says whose handle it is."""
        seeds = [
            sd(SeedType.FULL_NAME, "Erkan Şahin", "1"),
            sd(SeedType.CITY, "Elazığ", "2"),
            sd(SeedType.USERNAME, "erkansahin", "3"),
            sd(SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/erkansahin", "4"),
        ]

        assert not scorer.score(seeds).opens_intelligence_mode
        seeds.append(sd(SeedType.EMAIL, "erkan1987@gmail.com", "5"))
        assert scorer.score(seeds).opens_intelligence_mode


class TestDistinctivenessDominatesCount:
    def test_short_handle_scores_below_distinctive_handle(
        self, scorer: SeedStrengthScorer
    ) -> None:
        short = scorer.score([sd(SeedType.USERNAME, "ab")])
        distinctive = scorer.score([sd(SeedType.USERNAME, "x7k2m9qvz4")])

        assert short.score < distinctive.score

    def test_many_weak_seeds_do_not_open_the_gate(self, scorer: SeedStrengthScorer) -> None:
        """Five pieces of context still describe a group, not a person."""
        result = scorer.score(
            [
                sd(SeedType.FULL_NAME, "Mehmet Yılmaz", "1"),
                sd(SeedType.CITY, "İstanbul", "2"),
                sd(SeedType.COUNTRY, "Türkiye", "3"),
                sd(SeedType.SCHOOL, "Example University", "4"),
                sd(SeedType.COMPANY, "Example Corp", "5"),
            ]
        )

        assert not result.opens_intelligence_mode

    def test_corporate_email_outscores_freemail(self, scorer: SeedStrengthScorer) -> None:
        corporate = scorer.score([sd(SeedType.EMAIL, "erkan@examplecorp.com")])
        freemail = scorer.score([sd(SeedType.EMAIL, "erkan1987@gmail.com")])

        assert freemail.score < corporate.score


class TestSingleSeedCannotConfirm:
    """One seed is a lead; nothing corroborates that it is the right person."""

    @pytest.mark.parametrize(
        ("seed_type", "value"),
        [
            (SeedType.USERNAME, "x7k2m9qvz4"),
            (SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/erkansahin"),
            (SeedType.DOMAIN, "erkansahin.dev"),
            (SeedType.EMAIL, "erkan.sahin@examplecorp.com"),
        ],
    )
    def test_single_strong_seed_stays_below_the_gate(
        self, scorer: SeedStrengthScorer, seed_type: SeedType, value: str
    ) -> None:
        result = scorer.score([sd(seed_type, value)])

        assert not result.opens_intelligence_mode
        assert any("one seed" in reason for reason in result.reasons)

    def test_adding_a_corroborating_seed_opens_the_gate(
        self, scorer: SeedStrengthScorer
    ) -> None:
        alone = scorer.score([sd(SeedType.DOMAIN, "erkansahin.dev")])
        corroborated = scorer.score(
            [
                sd(SeedType.DOMAIN, "erkansahin.dev", "1"),
                sd(SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/erkansahin", "2"),
            ]
        )

        assert not alone.opens_intelligence_mode
        assert corroborated.opens_intelligence_mode


class TestOneHandleIsOneSignal:
    """A username and the URL of that same account are one fact written twice."""

    def test_a_username_and_its_own_profile_do_not_open_the_gate(
        self, scorer: SeedStrengthScorer
    ) -> None:
        url = "https://github.com/cyb3rkan"
        result = scorer.score(
            [
                sd(SeedType.USERNAME, "cyb3rkan", "1"),
                sd(SeedType.PUBLIC_SOCIAL_PROFILE, url, "2"),
            ]
        )

        assert not result.opens_intelligence_mode
        assert result.score == scorer.score([sd(SeedType.PUBLIC_SOCIAL_PROFILE, url)]).score
        assert any("same handle" in reason for reason in result.reasons)
        assert not any("independent" in reason for reason in result.reasons)
        assert len(result.contributions) == 2, "both are still shown to the operator"

    @pytest.mark.parametrize(
        ("seed_type", "url"),
        [
            (SeedType.PUBLIC_SOCIAL_PROFILE, "https://www.github.com/Cyb3rKan/"),
            (SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan?tab=repositories"),
            (SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan/some-repo"),
            (SeedType.PUBLIC_SOCIAL_PROFILE, "https://medium.com/@cyb3rkan"),
            (SeedType.PUBLIC_SOCIAL_PROFILE, "https://tr.linkedin.com/in/cyb3rkan"),
            (SeedType.PUBLIC_SOCIAL_PROFILE, "https://stackoverflow.com/users/12345/cyb3rkan"),
            (SeedType.WEBSITE, "https://github.com/cyb3rkan"),
        ],
    )
    def test_the_handle_is_found_however_the_url_is_written(
        self, scorer: SeedStrengthScorer, seed_type: SeedType, url: str
    ) -> None:
        seeds = [sd(SeedType.USERNAME, "cyb3rkan", "1"), sd(seed_type, url, "2")]

        assert not scorer.score(seeds).opens_intelligence_mode
        assert not scorer.score(seeds[::-1]).opens_intelligence_mode

    @pytest.mark.parametrize(
        ("seed_type", "value"),
        [
            (SeedType.EMAIL, "erkan@example.org"),
            (SeedType.DOMAIN, "erkan.example"),
            (SeedType.SCHOOL, "Fırat Üniversitesi"),
            (SeedType.COMPANY, "ACME"),
        ],
    )
    @pytest.mark.parametrize("name", [None, "Erkan Şahin"])
    def test_a_second_kind_of_signal_still_opens_it(
        self, scorer: SeedStrengthScorer, seed_type: SeedType, value: str, name: str | None
    ) -> None:
        named = [sd(SeedType.FULL_NAME, name, "4")] if name else []
        result = scorer.score(
            [
                sd(SeedType.USERNAME, "cyb3rkan", "1"),
                sd(SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan", "2"),
                sd(seed_type, value, "3"),
                *named,
            ]
        )

        assert result.opens_intelligence_mode
        assert any("2 independent seeds" in reason for reason in result.reasons)

    @pytest.mark.parametrize(
        "url",
        [
            "https://github.com/someone-else",
            # Not a platform where the path names an account.
            "https://erkan.example/cyb3rkan",
        ],
    )
    def test_a_url_that_names_something_else_is_its_own_signal(
        self, scorer: SeedStrengthScorer, url: str
    ) -> None:
        result = scorer.score(
            [
                sd(SeedType.USERNAME, "cyb3rkan", "1"),
                sd(SeedType.PUBLIC_SOCIAL_PROFILE, url, "2"),
            ]
        )

        assert any("2 independent seeds" in reason for reason in result.reasons)

    def test_adding_the_username_never_lowers_the_score(
        self, scorer: SeedStrengthScorer
    ) -> None:
        profiles = [
            sd(SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan", "1"),
            sd(SeedType.PUBLIC_SOCIAL_PROFILE, "https://gitlab.com/cyb3rkan", "2"),
        ]
        username = sd(SeedType.USERNAME, "cyb3rkan", "3")

        assert scorer.score([*profiles, username]).score >= scorer.score(profiles).score


class TestAWeakSeedCorroboratesNothing:
    """Found live: a handle, its own URL and a city scored 0.94 and opened the
    gate, though the city was said to identify no one."""

    HANDLE = (
        (SeedType.USERNAME, "cyb3rkan"),
        (SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan"),
    )
    WEAK = (
        (SeedType.CITY, "Elazığ"),
        (SeedType.COUNTRY, "Türkiye"),
        (SeedType.CITY, "Ankara"),
        (SeedType.FULL_NAME, "Erkan"),
        (SeedType.FULL_NAME, "Mehmet Yılmaz"),
        (SeedType.FULL_NAME, "Işılay Nur Çöpçü"),
        # A picture nobody has read.
        (SeedType.IMAGE, "photo.jpg"),
    )

    @pytest.mark.parametrize(
        "anchor",
        [
            HANDLE,
            ((SeedType.USERNAME, "adalovelace99"),),
            ((SeedType.EMAIL, "erkan@acme.example"),),
            ((SeedType.DOMAIN, "erkan.example"),),
        ],
    )
    @pytest.mark.parametrize("weak", [*((seed,) for seed in WEAK), WEAK[:2], WEAK])
    def test_it_leaves_an_anchor_where_it_was(
        self,
        scorer: SeedStrengthScorer,
        anchor: tuple[tuple[SeedType, str], ...],
        weak: tuple[tuple[SeedType, str], ...],
    ) -> None:
        alone = [sd(t, v, f"a{n}") for n, (t, v) in enumerate(anchor)]
        extra = [sd(t, v, f"w{n}") for n, (t, v) in enumerate(weak)]

        result = scorer.score(alone + extra)

        assert not result.opens_intelligence_mode
        assert result.score == scorer.score(alone).score
        assert any(
            repr(weak[0][1]) in r and "corroborates no one" in r for r in result.reasons
        )
        assert not any("independent" in r for r in result.reasons)

    def test_weak_seeds_never_open_a_gate_two_others_left_closed(
        self, scorer: SeedStrengthScorer
    ) -> None:
        closed = [
            sd(SeedType.USERNAME, "xyzqrs", "1"),
            sd(SeedType.SCHOOL, "Fırat Üniversitesi", "2"),
        ]
        weak = [sd(t, v, f"w{n}") for n, (t, v) in enumerate(self.WEAK)]

        before = scorer.score(closed)
        after = scorer.score([*closed, *weak])

        assert not before.opens_intelligence_mode
        assert after.score == before.score

    @pytest.mark.parametrize(
        ("handle", "seed_type", "value"),
        [
            ("cyb3rkan", SeedType.EMAIL, "erkan1987@gmail.com"),
            ("cyb3rkan", SeedType.EMAIL, "erkan@acme.example"),
            ("cyb3rkan", SeedType.DOMAIN, "erkan.example"),
            # A short handle is weak, but it still names an account.
            ("erk", SeedType.EMAIL, "erkan1987@gmail.com"),
        ],
    )
    def test_a_handle_and_a_distinctive_seed_open_the_gate(
        self, scorer: SeedStrengthScorer, handle: str, seed_type: SeedType, value: str
    ) -> None:
        seeds = [sd(SeedType.USERNAME, handle, "1"), sd(seed_type, value, "2")]

        assert scorer.score(seeds).opens_intelligence_mode
        assert scorer.score([*seeds, sd(SeedType.CITY, "Elazığ", "3")]).opens_intelligence_mode


class TestAFullNameCorroboratesNothing:
    """Found live: "Erkan Şahin" was said to be shared by many people, then
    counted as an independent seed and opened the gate at 0.97."""

    NAMES = (
        "Erkan Şahin",
        "Mehmet Yılmaz",
        "İBRAHİM YILDIRIM",
        "John Smith",
        # Rare or long, it still does not say whose handle it is.
        "Satılmış Çöpçü",
        "Işılay Nur Çöpçü",
        "Bartholomew Montgomery Featherstonehaugh",
    )

    @pytest.mark.parametrize("name", NAMES)
    @pytest.mark.parametrize(
        "handle",
        [
            ((SeedType.USERNAME, "cyb3rkan"),),
            ((SeedType.USERNAME, "a.very_long-handle99"),),
            ((SeedType.KNOWN_ALIAS, "cyb3rkan"),),
            ((SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan"),),
            (
                (SeedType.USERNAME, "cyb3rkan"),
                (SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan"),
            ),
        ],
    )
    def test_a_handle_and_a_name_stay_closed(
        self, scorer: SeedStrengthScorer, handle: tuple[tuple[SeedType, str], ...], name: str
    ) -> None:
        seeds = [sd(t, v, f"h{n}") for n, (t, v) in enumerate(handle)]
        value = normalize_seed(SeedType.FULL_NAME, name)

        result = scorer.score([*seeds, sd(SeedType.FULL_NAME, value, "n")])

        assert not result.opens_intelligence_mode
        assert result.score == scorer.score(seeds).score
        assert any(repr(value) in r and "corroborates no one" in r for r in result.reasons)

    def test_several_names_are_no_better_than_one(self, scorer: SeedStrengthScorer) -> None:
        names = [sd(SeedType.FULL_NAME, name, name) for name in self.NAMES]

        result = scorer.score([sd(SeedType.USERNAME, "cyb3rkan", "h"), *names])

        assert not result.opens_intelligence_mode

    def test_every_full_name_scores_the_same(self) -> None:
        """No list of common names can say that one is rare enough to count."""
        assert {assess(SeedType.FULL_NAME, name).value for name in self.NAMES} == {0.2}
        assert assess(SeedType.FULL_NAME, "Erkan").value < 0.2


class TestWhatWouldOpenIt:
    """A gate held shut by a weak seed names what would open it, and is right."""

    VALUES: ClassVar[dict[str, str]] = {
        "username": "erk",
        "email": "someone1987@gmail.com",
        "domain": "erkan.example",
        "school": "Fırat Üniversitesi",
        "company": "ACME",
    }

    @pytest.mark.parametrize(
        ("anchor", "expected"),
        [
            (
                (SeedType.PUBLIC_SOCIAL_PROFILE, "https://github.com/cyb3rkan"),
                ["email", "domain", "school", "company"],
            ),
            # Too plain a handle for a school to be enough.
            ((SeedType.USERNAME, "erkanx99"), ["email", "domain"]),
            (
                (SeedType.EMAIL, "erkan@acme.example"),
                ["username", "domain", "school", "company"],
            ),
        ],
    )
    @pytest.mark.parametrize(
        "weak", [(SeedType.FULL_NAME, "Mehmet Yılmaz"), (SeedType.CITY, "Elazığ")]
    )
    def test_each_suggestion_opens_the_gate(
        self,
        scorer: SeedStrengthScorer,
        anchor: tuple[SeedType, str],
        expected: list[str],
        weak: tuple[SeedType, str],
    ) -> None:
        seeds = [sd(*anchor, "1"), sd(*weak, "2")]

        result = scorer.score(seeds)

        assert result.missing_useful_seeds == expected
        assert f"Any one of these would open the gate: {', '.join(expected)}." in result.reasons
        for name in expected:
            added = sd(SeedType(name), self.VALUES[name], "3")
            assert scorer.score([*seeds, added]).opens_intelligence_mode, name

    def test_an_open_gate_suggests_nothing_to_open_it(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score(
            [
                sd(SeedType.USERNAME, "cyb3rkan", "1"),
                sd(SeedType.EMAIL, "erkan@acme.example", "2"),
                sd(SeedType.CITY, "Elazığ", "3"),
            ]
        )

        assert not any("would open" in reason for reason in result.reasons)


class TestAnchorRequirement:
    """Context alone cannot identify a person, however much of it there is."""

    def test_context_only_cannot_open_the_gate(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score(
            [
                sd(SeedType.CITY, "Elazığ", "1"),
                sd(SeedType.COUNTRY, "Türkiye", "2"),
                sd(SeedType.SCHOOL, "Example University", "3"),
                sd(SeedType.COMPANY, "Example Corp", "4"),
            ]
        )

        assert not result.opens_intelligence_mode
        assert any("anchoring seed" in reason for reason in result.reasons)

    def test_anchor_plus_context_opens_the_gate(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score(
            [
                sd(SeedType.USERNAME, "erkansahin", "1"),
                sd(SeedType.CITY, "Elazığ", "2"),
                sd(SeedType.SCHOOL, "Example University", "3"),
            ]
        )

        assert result.opens_intelligence_mode


class TestEmptyAndEdgeCases:
    def test_no_seeds_is_insufficient(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score([])

        assert result.strength is SeedStrengthLevel.INSUFFICIENT_SEED
        assert result.score == 0.0
        assert result.missing_useful_seeds

    def test_score_never_exceeds_one(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score(
            [sd(SeedType.DOMAIN, f"example{i}.com", str(i)) for i in range(20)]
        )

        assert result.score <= 1.0


class TestExplainability:
    """A gate decision that cannot be argued with is not usable."""

    def test_every_seed_has_a_contribution_and_reason(
        self, scorer: SeedStrengthScorer
    ) -> None:
        result = scorer.score(
            [
                sd(SeedType.FULL_NAME, "Mehmet Yılmaz", "1"),
                sd(SeedType.CITY, "İstanbul", "2"),
            ]
        )

        assert len(result.contributions) == 2
        assert all(c.reason for c in result.contributions)

    def test_verdict_carries_reasons(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score([sd(SeedType.FULL_NAME, "Mehmet Yılmaz")])
        assert result.reasons

    def test_missing_seeds_are_suggested(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score([sd(SeedType.FULL_NAME, "Mehmet Yılmaz")])

        assert "username" in result.missing_useful_seeds

    def test_supplied_types_are_not_suggested(self, scorer: SeedStrengthScorer) -> None:
        result = scorer.score([sd(SeedType.USERNAME, "erkansahin")])

        assert "username" not in result.missing_useful_seeds


class TestThresholdInjection:
    """Thresholds are tunable without rewriting the scorer."""

    def test_lenient_threshold_opens_the_gate_earlier(self) -> None:
        seeds = [
            sd(SeedType.FULL_NAME, "Erkan Şahin", "1"),
            sd(SeedType.CITY, "Elazığ", "2"),
        ]

        assert not SeedStrengthScorer().score(seeds).opens_intelligence_mode
        lenient = SeedStrengthScorer(strong_threshold=0.25, insufficient_threshold=0.1)
        assert lenient.score(seeds).opens_intelligence_mode

    def test_ceiling_is_independent_of_the_threshold(self) -> None:
        """Retuning the gate must not distort the score itself.

        The unconfirmable ceiling reflects a property of the evidence — one
        seed corroborates nothing — so it stays put when thresholds move.
        """
        seeds = [sd(SeedType.USERNAME, "erkansahin")]

        default = SeedStrengthScorer().score(seeds).score
        retuned = SeedStrengthScorer(strong_threshold=0.1).score(seeds).score

        assert default == retuned

    def test_strict_threshold_closes_the_gate(self) -> None:
        seeds = [
            sd(SeedType.SCHOOL, "Example University", "1"),
            sd(SeedType.USERNAME, "erkansahin", "2"),
        ]

        assert SeedStrengthScorer().score(seeds).opens_intelligence_mode
        strict = SeedStrengthScorer(strong_threshold=0.95)
        assert not strict.score(seeds).opens_intelligence_mode


class TestExplanationsReadAsSentences:
    """The reason is shown to the operator (§54), so it has to parse.

    Found by walking the CLI as an operator: the fragments mixed an adjective
    ("long") with verb phrases ("contains digits") behind a single "is", so any
    handle whose only distinguishing feature was digits or separators rendered
    as "handle 'erkanx99' is contains digits". The score was right; the
    sentence explaining it was not, and the sentence is the half an operator
    acts on.
    """

    @pytest.mark.parametrize(
        "handle",
        [
            "erkanx99",           # digits only
            "user_name",          # separators only
            "averylonghandle",    # length only
            "erkan_x99_dev",      # all three
            "xyzqrs",             # none of them
        ],
    )
    def test_no_handle_explanation_doubles_its_verb(self, handle: str) -> None:
        reason = assess(SeedType.USERNAME, handle).reason

        assert "is contains" not in reason, reason
        assert "is is" not in reason, reason

    def test_the_explanation_still_names_the_reason(self) -> None:
        """Grammatical and empty would be no better than ungrammatical."""
        assert "contains digits" in assess(SeedType.USERNAME, "erkanx99").reason
        assert "is long" in assess(SeedType.USERNAME, "averylonghandle").reason
