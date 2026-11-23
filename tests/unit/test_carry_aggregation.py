"""Aggregation of raw funding and prices to window-days with explicit coverage and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from src.carry.aggregation import CoverageRule, aggregate_market
from src.carry.errors import CoverageRuleError, SeriesFormatError, WindowLeakError
from src.carry.series import (
    FeeSchedule,
    FundingSettlements,
    Market,
    MarketSpec,
    PriceObservations,
    SpreadProvenance,
    SpreadSeries,
)
from src.carry.window import DataWindow, ExclusionWindow, WindowRole

SIX_HOURS = pd.Timedelta(hours=6)
WINDOW = DataWindow(
    first_stamp=pd.Timestamp("2026-01-01 01:00", tz="UTC"),
    last_stamp=pd.Timestamp("2026-02-01 00:00", tz="UTC"),
    role=WindowRole.DEVELOPMENT,
    exclusions=(),
)


def _spec():
    return MarketSpec(
        key="A",
        fees=FeeSchedule(effective_days=pd.DatetimeIndex(["2026-01-01"]), taker_rates=np.array([5e-4])),
        spread=SpreadSeries(
            days=pd.DatetimeIndex(["2026-01-01"]), half_spreads=np.array([1e-4]), provenance=SpreadProvenance.RECORDED
        ),
        first_day=pd.Timestamp("2026-01-01"),
        end_day=pd.Timestamp("2026-01-31"),
    )


def _market(f_stamps, f_rates, f_hours, p_stamps, p_prices):
    return Market(
        spec=_spec(),
        funding=FundingSettlements(stamps=f_stamps, rates=np.asarray(f_rates), covered_hours=np.asarray(f_hours)),
        prices=PriceObservations(stamps=p_stamps, prices=np.asarray(p_prices)),
    )


def _hourly(start, periods):
    return pd.date_range(start, periods=periods, freq="h", tz="UTC")


def _simple_market(n_hours=96, seed=3):
    rng = np.random.default_rng(seed)
    stamps = _hourly("2026-01-02 01:00", n_hours)
    return _market(
        stamps,
        rng.normal(1e-5, 2e-5, n_hours),
        np.ones(n_hours),
        stamps,
        100 * np.exp(rng.normal(0, 0.01, n_hours).cumsum()),
    )


def _aggregate(market):
    return aggregate_market(WINDOW, market, coverage=CoverageRule(min_covered_hours=20.0), price_staleness=SIX_HOURS)


def _leaky_daily_mean(market):
    """Test-local control: ``floor(s) - 1 day`` assigns day D data to row D-1."""
    days = market.funding.stamps.floor("D") - pd.Timedelta(days=1)
    return pd.Series(market.funding.rates, index=days.tz_localize(None)).groupby(level=0).mean()


class TestCoverage:
    def test_twenty_hourly_rows_meet_coverage(self):
        stamps = _hourly("2026-01-02 01:00", 20)  # day 2026-01-02, hours 01..20
        market = _market(stamps, np.full(20, 1e-5), np.ones(20), stamps, np.full(20, 100.0))
        daily = _aggregate(market)
        assert daily.funding[0] == pytest.approx(24e-5, abs=1e-15)

    def test_nineteen_rows_are_nan_not_zero(self):
        stamps = _hourly("2026-01-02 01:00", 19)
        market = _market(stamps, np.full(19, 1e-5), np.ones(19), stamps, np.full(19, 100.0))
        assert np.isnan(_aggregate(market).funding[0])

    def test_eight_hour_venue_scales_by_covered_hours(self):
        stamps = pd.DatetimeIndex(["2026-01-02 08:00", "2026-01-02 16:00", "2026-01-03 00:00"], tz="UTC")
        market = _market(stamps, np.full(3, 1e-4), np.full(3, 8.0), stamps, np.full(3, 100.0))
        rule = CoverageRule(min_covered_hours=24.0)
        daily = aggregate_market(WINDOW, market, coverage=rule, price_staleness=SIX_HOURS)
        assert daily.funding[0] == pytest.approx(3e-4, abs=1e-15)
        two = _market(stamps[:2], np.full(2, 1e-4), np.full(2, 8.0), stamps[:2], np.full(2, 100.0))
        assert np.isnan(aggregate_market(WINDOW, two, coverage=rule, price_staleness=SIX_HOURS).funding[0])

    def test_midnight_settlement_belongs_to_previous_day(self):
        stamps = pd.DatetimeIndex(["2026-01-03 00:00"], tz="UTC")
        market = _market(stamps, [1e-4], [24.0], stamps, [100.0])
        daily = aggregate_market(
            WINDOW, market, coverage=CoverageRule(min_covered_hours=24.0), price_staleness=SIX_HOURS
        )
        assert daily.days[0] == pd.Timestamp("2026-01-02")
        assert daily.funding[0] == pytest.approx(1e-4, abs=1e-15)

    def test_missing_parameters_raise_type_error(self):
        market = _simple_market()
        with pytest.raises(TypeError):
            aggregate_market(WINDOW, market, price_staleness=SIX_HOURS)
        with pytest.raises(TypeError):
            aggregate_market(WINDOW, market, coverage=CoverageRule(min_covered_hours=20.0))

    @pytest.mark.parametrize("hours", [0.0, -1.0, 24.5, float("nan")])
    def test_bad_coverage_raises(self, hours):
        with pytest.raises(CoverageRuleError):
            CoverageRule(min_covered_hours=hours)

    def test_non_positive_staleness_raises(self):
        with pytest.raises(SeriesFormatError):
            aggregate_market(
                WINDOW, _simple_market(), coverage=CoverageRule(min_covered_hours=20.0), price_staleness=pd.Timedelta(0)
            )


class TestClose:
    @pytest.mark.parametrize("step_hours", [1, 2])
    def test_staleness_reproduces_the_seed_candle_open_rule(self, step_hours):
        # Candles stamped by close time. Seed rule: candle OPEN in [D 18:00, D 23:00].
        closes = pd.date_range("2026-01-02 00:00", "2026-01-03 00:00", freq=f"{step_hours}h", tz="UTC")[1:]
        prices = np.arange(1, len(closes) + 1, dtype=float)
        market = _market(closes, np.full(len(closes), 1e-5), np.full(len(closes), float(step_hours)), closes, prices)
        daily = _aggregate(market)
        opens = closes - pd.Timedelta(hours=step_hours)
        in_rule = (opens.hour >= 18) & (opens.hour <= 23)
        assert daily.close[0] == prices[in_rule][-1] == prices[-1]

    def test_stale_only_observation_gives_nan_close(self):
        stamps = pd.DatetimeIndex(["2026-01-02 12:00", "2026-01-03 06:00"], tz="UTC")
        market = _market(stamps, np.full(2, 1e-5), np.full(2, 1.0), stamps, [100.0, 101.0])
        daily = _aggregate(market)
        assert np.isnan(daily.close[0])  # 12:00 is 12h before the day end

    def test_each_market_keeps_its_own_days(self):
        daily = _aggregate(_simple_market(n_hours=96))
        assert daily.days[0] == pd.Timestamp("2026-01-02")
        assert daily.days.is_monotonic_increasing and daily.days.is_unique


class TestAdmission:
    def test_stamp_after_window_raises(self):
        stamps = pd.DatetimeIndex(["2026-02-01 00:00:01"], tz="UTC")
        market = _market(stamps, [1e-5], [1.0], stamps, [100.0])
        with pytest.raises(WindowLeakError):
            _aggregate(market)

    def test_excluded_rows_must_be_dropped_by_the_caller(self):
        excluded = DataWindow(
            first_stamp=WINDOW.first_stamp,
            last_stamp=WINDOW.last_stamp,
            role=WindowRole.DEVELOPMENT,
            exclusions=(ExclusionWindow("A", pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-03")),),
        )
        with pytest.raises(WindowLeakError):
            aggregate_market(
                excluded, _simple_market(), coverage=CoverageRule(min_covered_hours=20.0), price_staleness=SIX_HOURS
            )


class TestTruncation:
    CUT = pd.Timestamp("2026-01-04 00:00", tz="UTC")  # D 00:00, so D = 2026-01-04 and rows <= 2026-01-03 are final

    def _cut(self, market):
        f, p = market.funding, market.prices
        fk, pk = f.stamps <= self.CUT, p.stamps <= self.CUT
        return _market(f.stamps[fk], f.rates[fk], f.covered_hours[fk], p.stamps[pk], p.prices[pk])

    def test_rows_before_the_cut_day_are_unchanged(self):
        full = _simple_market(n_hours=120)
        full_daily, cut_daily = _aggregate(full), _aggregate(self._cut(full))
        n = len(cut_daily.days[cut_daily.days <= pd.Timestamp("2026-01-03")])
        assert n == 2
        np.testing.assert_array_equal(full_daily.funding[:n], cut_daily.funding[:n])
        np.testing.assert_array_equal(full_daily.close[:n], cut_daily.close[:n])

    def test_leaky_control_mapping_is_caught(self):
        full = _simple_market(n_hours=120)
        cut = self._cut(full)

        a, b = _leaky_daily_mean(full), _leaky_daily_mean(cut)
        assert not np.array_equal(a.loc[:"2026-01-03"].to_numpy(), b.loc[:"2026-01-03"].to_numpy())
