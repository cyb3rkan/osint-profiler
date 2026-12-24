"""What the budget engine must get right.

Two properties carry the weight. A ceiling must bind *before* the work, not
after — a budget that only records is an audit log. And cache hits must cost
nothing, or the cache becomes invisible in the numbers and a ceiling gets
spent on work no provider ever performed.
"""

from __future__ import annotations

import pytest

from osint_profiler.core.budget.engine import BudgetEngine
from osint_profiler.core.budget.model import (
    BudgetError,
    BudgetLimits,
    BudgetOutcome,
    Prices,
    Resource,
)
from osint_profiler.core.budget.profiles import DEPTH_LIMITS, describe, limits_for
from osint_profiler.core.models import InvestigationDepth


class FakeClock:
    """A clock a test can advance without sleeping."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestAskingBeforeSpending:
    """The check that makes a ceiling bind rather than merely report."""

    def test_an_unlimited_budget_allows_everything(self) -> None:
        engine = BudgetEngine()

        assert engine.can_afford(Resource.SEARCH, 1_000_000).allowed

    def test_work_within_the_limit_is_allowed(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=10))

        assert engine.can_afford(Resource.SEARCH, 5).allowed

    def test_work_that_would_pass_the_limit_is_refused(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=10))
        engine.record(Resource.SEARCH, 8)

        decision = engine.can_afford(Resource.SEARCH, 5)

        assert not decision.allowed
        assert decision.outcome is BudgetOutcome.RESOURCE_EXHAUSTED

    def test_work_that_exactly_reaches_the_limit_is_allowed(self) -> None:
        """A ceiling of ten means ten are permitted, not nine."""
        engine = BudgetEngine(BudgetLimits(max_searches=10))
        engine.record(Resource.SEARCH, 8)

        assert engine.can_afford(Resource.SEARCH, 2).allowed

    def test_a_refusal_names_the_resource_that_ran_out(self) -> None:
        """'Budget exhausted' alone tells an operator nothing to act on."""
        engine = BudgetEngine(BudgetLimits(max_fetches=3))
        engine.record(Resource.FETCH, 3)

        decision = engine.can_afford(Resource.FETCH)

        assert decision.resource is Resource.FETCH
        assert "fetch" in decision.reason
        assert "3" in decision.reason

    def test_a_zero_limit_forbids_the_resource_outright(self) -> None:
        """Distinct from unlimited: an operator may want no AI calls at all."""
        engine = BudgetEngine(BudgetLimits(max_ai_tokens=0))

        assert not engine.can_afford(Resource.AI_TOKENS, 1).allowed

    def test_a_decision_is_truthy_when_allowed(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=1))

        assert bool(engine.can_afford(Resource.SEARCH))
        engine.record(Resource.SEARCH)
        assert not bool(engine.can_afford(Resource.SEARCH))

    def test_a_refusal_reports_what_remained(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=10))
        engine.record(Resource.SEARCH, 7)

        decision = engine.can_afford(Resource.SEARCH, 5)

        assert decision.remaining == 3


class TestCost:
    def test_cost_accrues_from_configured_prices(self) -> None:
        engine = BudgetEngine(prices=Prices(per_search=0.01))
        engine.record(Resource.SEARCH, 3)

        assert engine.report().cost == pytest.approx(0.03)

    def test_the_cost_ceiling_refuses_before_the_charge(self) -> None:
        engine = BudgetEngine(
            BudgetLimits(max_cost=0.10), prices=Prices(per_search=0.04)
        )
        engine.record(Resource.SEARCH, 2)  # $0.08 spent

        decision = engine.can_afford(Resource.SEARCH)

        assert decision.outcome is BudgetOutcome.COST_EXCEEDED
        assert decision.estimated_cost == pytest.approx(0.04)

    def test_ai_tokens_are_priced_per_thousand(self) -> None:
        """Which is how providers quote them; dividing at each call site drifts."""
        engine = BudgetEngine(prices=Prices(per_1k_ai_tokens=2.0))
        engine.record(Resource.AI_TOKENS, 1500)

        assert engine.report().cost == pytest.approx(3.0)

    def test_a_reported_charge_overrides_the_estimate(self) -> None:
        """A provider's actual charge is better evidence than our arithmetic."""
        engine = BudgetEngine(prices=Prices(per_search=0.01))
        engine.record(Resource.SEARCH, cost=0.05)

        assert engine.report().cost == pytest.approx(0.05)

    def test_an_unpriced_run_says_so(self) -> None:
        """A $0.00 total must not read as 'cheap' when it means 'unpriced'."""
        engine = BudgetEngine()
        engine.record(Resource.SEARCH, 10)

        report = engine.report()
        assert report.cost == 0.0
        assert report.unpriced is True

    def test_an_untouched_budget_is_not_flagged_as_unpriced(self) -> None:
        """Nothing was spent, so there is no misleading zero to explain."""
        assert BudgetEngine().report().unpriced is False

    def test_a_priced_run_is_not_flagged(self) -> None:
        engine = BudgetEngine(prices=Prices(per_search=0.01))
        engine.record(Resource.SEARCH)

        assert engine.report().unpriced is False


class TestCacheIsFree:
    """The cache exists so the provider is paid once. Charging each consumer
    would spend a ceiling on work that never happened."""

    def test_a_cache_hit_costs_nothing(self) -> None:
        engine = BudgetEngine(prices=Prices(per_fetch=0.01))
        engine.record(Resource.FETCH, from_cache=True)

        assert engine.report().cost == 0.0

    def test_a_cache_hit_consumes_no_units(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_fetches=1))
        engine.record(Resource.FETCH, from_cache=True)

        assert engine.can_afford(Resource.FETCH).allowed

    def test_repeated_cache_hits_never_exhaust_a_budget(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_fetches=2))
        for _ in range(100):
            engine.record(Resource.FETCH, from_cache=True)

        assert not engine.is_exhausted()


class TestTime:
    def test_elapsed_is_read_from_the_clock(self) -> None:
        clock = FakeClock()
        engine = BudgetEngine(clock=clock)
        clock.advance(30)

        assert engine.elapsed == pytest.approx(30)

    def test_an_expired_budget_refuses_every_resource(self) -> None:
        """Not only the next time-check: the run should stop at its next act."""
        clock = FakeClock()
        engine = BudgetEngine(BudgetLimits(max_seconds=60), clock=clock)
        clock.advance(61)

        decision = engine.can_afford(Resource.SEARCH)

        assert decision.outcome is BudgetOutcome.TIME_EXPIRED

    def test_time_does_not_accumulate_from_concurrent_work(self) -> None:
        """Summing durations would spend several seconds of budget per second."""
        clock = FakeClock()
        engine = BudgetEngine(clock=clock)
        clock.advance(10)
        for _ in range(5):
            engine.record(Resource.FETCH)

        assert engine.report().status_of(Resource.TIME).used == pytest.approx(10)

    def test_a_run_inside_its_time_limit_continues(self) -> None:
        clock = FakeClock()
        engine = BudgetEngine(BudgetLimits(max_seconds=60), clock=clock)
        clock.advance(59)

        assert engine.can_afford(Resource.SEARCH).allowed


class TestRefusals:
    def test_refusals_are_counted(self) -> None:
        """A truncated run and a thorough one look identical without this."""
        engine = BudgetEngine(BudgetLimits(max_searches=0))
        engine.spend_on(Resource.SEARCH)
        engine.spend_on(Resource.SEARCH)

        assert engine.report().refusals == 2

    def test_a_refused_request_records_nothing(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=1))
        engine.spend_on(Resource.SEARCH)
        engine.spend_on(Resource.SEARCH)

        assert engine.spend.of(Resource.SEARCH) == 1

    def test_spend_on_records_when_allowed(self) -> None:
        engine = BudgetEngine(
            BudgetLimits(max_searches=5), prices=Prices(per_search=0.02)
        )
        decision = engine.spend_on(Resource.SEARCH)

        assert decision.allowed
        assert engine.report().cost == pytest.approx(0.02)


class TestRaisingApi:
    def test_require_raises_when_unaffordable(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=0))

        with pytest.raises(BudgetError, match="search"):
            engine.require(Resource.SEARCH)

    def test_require_passes_when_affordable(self) -> None:
        BudgetEngine(BudgetLimits(max_searches=1)).require(Resource.SEARCH)

    def test_a_raised_refusal_is_still_counted(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=0))

        with pytest.raises(BudgetError):
            engine.require(Resource.SEARCH)

        assert engine.report().refusals == 1


class TestReport:
    def test_every_resource_appears_even_at_zero(self) -> None:
        """A missing row is ambiguous: unused, or never wired up?"""
        report = BudgetEngine().report()

        assert {s.resource for s in report.statuses} == set(Resource)

    def test_an_unlimited_resource_reports_no_fraction(self) -> None:
        status = BudgetEngine().report().status_of(Resource.SEARCH)

        assert status.limit is None
        assert status.fraction is None
        assert status.remaining is None

    def test_a_limited_resource_reports_its_fraction(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=10))
        engine.record(Resource.SEARCH, 4)

        assert engine.report().status_of(Resource.SEARCH).fraction == pytest.approx(0.4)

    def test_exhaustion_names_the_ceiling_that_was_hit(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=2))
        engine.record(Resource.SEARCH, 2)

        report = engine.report()
        assert report.is_exhausted
        assert [s.resource for s in report.exhausted] == [Resource.SEARCH]

    def test_a_forbidden_resource_is_not_reported_as_exhausted(self) -> None:
        """QUICK permits no AI calls. That is a choice, not a shortage — and
        an untouched run must not open by saying its budget ran out."""
        engine = BudgetEngine(BudgetLimits(max_ai_tokens=0, max_searches=10))

        report = engine.report()
        assert report.is_exhausted is False
        assert report.status_of(Resource.AI_TOKENS).is_forbidden is True

    def test_a_forbidden_resource_still_refuses_work(self) -> None:
        """Not exhausted, but not permitted either."""
        engine = BudgetEngine(BudgetLimits(max_ai_tokens=0))

        assert not engine.can_afford(Resource.AI_TOKENS, 1).allowed

    def test_a_used_up_resource_is_still_exhausted(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=2))
        engine.record(Resource.SEARCH, 2)

        status = engine.report().status_of(Resource.SEARCH)
        assert status.is_exhausted is True
        assert status.is_forbidden is False

    def test_the_cost_ceiling_alone_can_exhaust_a_run(self) -> None:
        engine = BudgetEngine(
            BudgetLimits(max_cost=0.05), prices=Prices(per_search=0.05)
        )
        engine.record(Resource.SEARCH)

        assert engine.is_exhausted()

    def test_remaining_never_goes_negative(self) -> None:
        engine = BudgetEngine(BudgetLimits(max_searches=2))
        engine.record(Resource.SEARCH, 5)

        assert engine.remaining(Resource.SEARCH) == 0.0

    def test_remaining_is_none_when_unlimited(self) -> None:
        assert BudgetEngine().remaining(Resource.SEARCH) is None


class TestDepthProfiles:
    def test_every_depth_has_limits(self) -> None:
        assert set(DEPTH_LIMITS) == set(InvestigationDepth)

    def test_deep_is_bounded_not_unlimited(self) -> None:
        """The prompt's constraint, enforced rather than left to judgement."""
        deep = DEPTH_LIMITS[InvestigationDepth.DEEP]

        assert deep.max_searches is not None
        assert deep.max_seconds is not None
        assert deep.max_depth is not None

    def test_depth_ceilings_increase_with_depth(self) -> None:
        quick = DEPTH_LIMITS[InvestigationDepth.QUICK]
        standard = DEPTH_LIMITS[InvestigationDepth.STANDARD]
        deep = DEPTH_LIMITS[InvestigationDepth.DEEP]

        assert quick.max_searches < standard.max_searches < deep.max_searches
        assert quick.max_seconds < standard.max_seconds < deep.max_seconds

    def test_quick_permits_no_ai_or_expansion(self) -> None:
        """Which is what makes it quick, rather than the same run hurried."""
        quick = DEPTH_LIMITS[InvestigationDepth.QUICK]

        assert quick.max_ai_tokens == 0
        assert quick.max_expansions == 0

    def test_a_cost_ceiling_layers_onto_a_depth(self) -> None:
        limits = limits_for(InvestigationDepth.STANDARD, max_cost=2.0)

        assert limits.max_cost == 2.0
        assert limits.max_searches == DEPTH_LIMITS[InvestigationDepth.STANDARD].max_searches

    def test_a_depth_without_a_cost_ceiling_keeps_its_defaults(self) -> None:
        assert limits_for(InvestigationDepth.QUICK).max_cost is None

    def test_describe_covers_every_ceiling(self) -> None:
        lines = describe(InvestigationDepth.DEEP)

        assert len(lines) == 7
        assert any("max depth" in line for line in lines)


class TestPrices:
    def test_unconfigured_prices_cost_nothing(self) -> None:
        """Inventing a plausible rate produces a made-up bill that reads real."""
        assert Prices().cost_of(Resource.SEARCH, 100) == 0.0

    def test_unpriced_resources_cost_nothing(self) -> None:
        assert Prices(per_search=1.0).cost_of(Resource.EXPANSIONS, 10) == 0.0

    def test_configured_prices_are_reported_as_such(self) -> None:
        assert Prices(per_search=0.01).are_configured is True
        assert Prices().are_configured is False


#: NaN compares false with everything, so a ceiling of NaN is never reached.
NOT_AMOUNTS = [float("nan"), float("inf"), float("-inf"), -1.0]


@pytest.mark.parametrize("bad", NOT_AMOUNTS)
class TestOnlyRealAmountsAreAccepted:
    @pytest.mark.parametrize("field", ["max_cost", "max_seconds", "max_ai_tokens"])
    def test_a_limit(self, bad: float, field: str) -> None:
        with pytest.raises(ValueError, match=field):
            BudgetLimits(**{field: bad})

    def test_a_limit_from_a_profile(self, bad: float) -> None:
        with pytest.raises(ValueError, match="max_cost"):
            limits_for(InvestigationDepth.STANDARD, max_cost=bad)

    def test_a_price(self, bad: float) -> None:
        with pytest.raises(ValueError, match="per_search"):
            Prices(per_search=bad)

    @pytest.mark.parametrize("limits", [BudgetLimits(max_cost=1.0), BudgetLimits.unlimited()])
    def test_an_estimate_is_refused(self, bad: float, limits: BudgetLimits) -> None:
        engine = BudgetEngine(limits)

        decision = engine.spend_on(Resource.SEARCH, estimated_cost=bad)

        assert decision.outcome is BudgetOutcome.COST_EXCEEDED
        assert "not an amount" in decision.reason
        assert engine.spend.cost == 0
        assert engine.spend.refusals == 1

    def test_units_are_refused(self, bad: float) -> None:
        engine = BudgetEngine(BudgetLimits(max_ai_tokens=10))

        assert not engine.can_afford(Resource.AI_TOKENS, bad)

    def test_a_reported_cost_cannot_poison_the_total(self, bad: float) -> None:
        engine = BudgetEngine(BudgetLimits(max_cost=1.0))
        engine.record(Resource.SEARCH, cost=0.9)

        with pytest.raises(ValueError, match="cost"):
            engine.record(Resource.SEARCH, cost=bad)
        with pytest.raises(ValueError, match="units"):
            engine.record(Resource.SEARCH, bad)

        assert engine.spend.cost == 0.9
        assert not engine.can_afford(Resource.SEARCH, estimated_cost=0.2)
