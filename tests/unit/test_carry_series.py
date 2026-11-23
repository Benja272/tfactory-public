"""Typed carry series: funding, prices, fee schedule, spread provenance, markets."""

import numpy as np
import pandas as pd
import pytest

from src.carry.errors import FeeScheduleError, MissingSpreadError, SeriesFormatError
from src.carry.series import (
    DailyMarket,
    FeeSchedule,
    FundingSettlements,
    Market,
    MarketSpec,
    PriceObservations,
    SpreadProvenance,
    SpreadSeries,
    as_of_positions,
)
from src.carry.window import DataWindow, WindowRole

DAYS = pd.date_range("2026-01-01", periods=30, freq="D")
STAMPS = pd.date_range("2026-01-01 01:00", periods=5, freq="h", tz="UTC")
WINDOW = DataWindow(
    first_stamp=pd.Timestamp("2025-12-31 01:00", tz="UTC"),
    last_stamp=pd.Timestamp("2026-02-10 00:00", tz="UTC"),
    role=WindowRole.DEVELOPMENT,
    exclusions=(),
)


def _spread(provenance=SpreadProvenance.RECORDED):
    return SpreadSeries(
        days=pd.DatetimeIndex(["2026-01-01", "2026-01-11"]),
        half_spreads=np.array([1e-4, 3e-4]),
        provenance=provenance,
    )


def _fees():
    return FeeSchedule(
        effective_days=pd.DatetimeIndex(["2025-12-01", "2026-01-12"]), taker_rates=np.array([5e-4, 6e-4])
    )


def _spec(first="2026-01-01", end="2026-01-30", spread=None):
    return MarketSpec(
        key="A",
        fees=_fees(),
        spread=_spread() if spread is None else spread,
        first_day=pd.Timestamp(first),
        end_day=pd.Timestamp(end),
    )


class TestAsOf:
    def test_last_observation_at_or_before(self):
        index = pd.DatetimeIndex(["2026-01-05", "2026-01-10"])
        query = pd.DatetimeIndex(["2026-01-04", "2026-01-05", "2026-01-09", "2026-01-10", "2026-01-20"])
        np.testing.assert_array_equal(as_of_positions(index, query), [-1, 0, 0, 1, 1])


class TestFees:
    def test_step_function_on_effective_day(self):
        schedule = FeeSchedule(
            effective_days=pd.DatetimeIndex(["2026-01-01", "2026-01-12"]), taker_rates=np.array([5e-4, 6e-4])
        )
        rates = schedule.rate_on(pd.DatetimeIndex(["2026-01-11", "2026-01-12"]))
        np.testing.assert_array_equal(rates, [5e-4, 6e-4])

    def test_day_before_first_effective_day_is_nan(self):
        assert np.isnan(_fees().rate_on(pd.DatetimeIndex(["2025-11-30"]))[0])

    @pytest.mark.parametrize("rates", [np.array([-1e-4, 6e-4]), np.array([np.nan, 6e-4])])
    def test_bad_rates_raise(self, rates):
        with pytest.raises(FeeScheduleError):
            FeeSchedule(effective_days=pd.DatetimeIndex(["2026-01-01", "2026-01-12"]), taker_rates=rates)

    def test_empty_or_unsorted_schedule_raises(self):
        with pytest.raises(FeeScheduleError):
            FeeSchedule(effective_days=pd.DatetimeIndex([]), taker_rates=np.array([]))
        with pytest.raises(SeriesFormatError):
            FeeSchedule(
                effective_days=pd.DatetimeIndex(["2026-01-12", "2026-01-01"]), taker_rates=np.array([1e-4, 2e-4])
            )


class TestSpread:
    def test_as_of_value_age_and_provenance(self):
        spread = _spread(SpreadProvenance.ESTIMATED)
        lookup = spread.as_of(pd.DatetimeIndex(["2025-12-31", "2026-01-05", "2026-01-11", "2026-01-20"]))
        assert np.isnan(lookup.half_spreads[0])
        np.testing.assert_array_equal(lookup.half_spreads[1:], [1e-4, 3e-4, 3e-4])
        np.testing.assert_array_equal(lookup.age_days[1:], [4, 0, 9])
        assert spread.provenance is SpreadProvenance.ESTIMATED

    def test_assumed_is_accepted_only_through_the_tag(self):
        assert _spread(SpreadProvenance.ASSUMED).provenance is SpreadProvenance.ASSUMED
        for untagged in ("ASSUMED", None, 0.0):
            with pytest.raises(SeriesFormatError):
                _spread(untagged)

    def test_negative_or_non_finite_half_spread_raises(self):
        for bad in (-1e-4, np.nan, np.inf):
            with pytest.raises(SeriesFormatError):
                SpreadSeries(
                    days=pd.DatetimeIndex(["2026-01-01"]),
                    half_spreads=np.array([bad]),
                    provenance=SpreadProvenance.ASSUMED,
                )

    def test_zero_half_spread_is_allowed_when_explicit(self):
        series = SpreadSeries(
            days=pd.DatetimeIndex(["2026-01-01"]), half_spreads=np.array([0.0]), provenance=SpreadProvenance.ASSUMED
        )
        assert series.half_spreads[0] == 0.0


class TestMarketSpec:
    @pytest.mark.parametrize("missing", [None, np.array([1e-4]), 1e-4])
    def test_market_without_spread_series_raises(self, missing):
        with pytest.raises(MissingSpreadError):
            MarketSpec(
                key="A",
                fees=_fees(),
                spread=missing,
                first_day=pd.Timestamp("2026-01-01"),
                end_day=pd.Timestamp("2026-01-30"),
            )

    def test_inverted_span_raises(self):
        with pytest.raises(SeriesFormatError):
            _spec(first="2026-01-30", end="2026-01-01")

    def test_ragged_spans_are_kept_per_market(self):
        early = _spec(first="2026-01-01", end="2026-01-20")
        late = _spec(first="2026-01-15", end="2026-01-30")
        assert early.first_day != late.first_day and early.end_day != late.end_day


class TestFundingAndPrices:
    def test_arrays_are_copied_and_read_only(self):
        rates = np.full(5, 1e-4)
        funding = FundingSettlements(stamps=STAMPS, rates=rates, covered_hours=np.ones(5))
        rates[0] = 9.0
        assert funding.rates[0] == 1e-4
        with pytest.raises(ValueError):
            funding.rates[0] = 1.0
        with pytest.raises(ValueError):
            funding.covered_hours[0] = 2.0

    @pytest.mark.parametrize("hours", [0.0, -1.0, 24.5, np.nan])
    def test_covered_hours_outside_domain_raise(self, hours):
        with pytest.raises(SeriesFormatError):
            FundingSettlements(stamps=STAMPS[:1], rates=np.array([1e-4]), covered_hours=np.array([hours]))

    def test_full_day_covered_hours_is_allowed(self):
        FundingSettlements(stamps=STAMPS[:1], rates=np.array([1e-4]), covered_hours=np.array([24.0]))

    def test_unsorted_or_duplicate_stamps_raise(self):
        for stamps in (STAMPS[::-1], STAMPS[[0, 0, 1, 2, 3]]):
            with pytest.raises(SeriesFormatError):
                FundingSettlements(stamps=stamps, rates=np.full(5, 1e-4), covered_hours=np.ones(5))

    def test_length_mismatch_raises(self):
        with pytest.raises(SeriesFormatError):
            FundingSettlements(stamps=STAMPS, rates=np.full(4, 1e-4), covered_hours=np.ones(5))

    def test_naive_stamps_raise(self):
        with pytest.raises(SeriesFormatError):
            PriceObservations(stamps=STAMPS.tz_localize(None), prices=np.full(5, 100.0))

    def test_non_positive_price_raises(self):
        with pytest.raises(SeriesFormatError):
            PriceObservations(stamps=STAMPS, prices=np.array([100.0, 0.0, 1.0, 1.0, 1.0]))

    def test_nan_price_raises(self):
        with pytest.raises(SeriesFormatError):
            PriceObservations(stamps=STAMPS, prices=np.array([100.0, np.nan, 1.0, 1.0, 1.0]))


class TestMarkets:
    def test_market_bundles_series_without_reindexing(self):
        funding = FundingSettlements(stamps=STAMPS, rates=np.full(5, 1e-4), covered_hours=np.ones(5))
        prices = PriceObservations(stamps=STAMPS[:2], prices=np.array([100.0, 101.0]))
        market = Market(spec=_spec(), funding=funding, prices=prices)
        assert len(market.funding.stamps) == 5 and len(market.prices.stamps) == 2

    def test_daily_market_keeps_its_own_days_and_is_read_only(self):
        funding = np.full(10, 1e-4)
        market = DailyMarket(spec=_spec(), window=WINDOW, days=DAYS[:10], funding=funding, close=np.full(10, 100.0))
        funding[0] = 9.0
        assert market.funding[0] == 1e-4
        with pytest.raises(ValueError):
            market.close[0] = 1.0

    def test_daily_market_misaligned_arrays_raise(self):
        with pytest.raises(SeriesFormatError):
            DailyMarket(spec=_spec(), window=WINDOW, days=DAYS[:10], funding=np.zeros(9), close=np.zeros(10))

    def test_daily_market_unsorted_days_raise(self):
        with pytest.raises(SeriesFormatError):
            DailyMarket(spec=_spec(), window=WINDOW, days=DAYS[:10][::-1], funding=np.zeros(10), close=np.zeros(10))
