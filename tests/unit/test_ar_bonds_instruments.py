"""2020-restructuring Bonares/Globales: series, twins and cash-flow schedules per 100 original face."""

import numpy as np
import pandas as pd
import pytest

from src.ar_bonds.errors import UnknownSeriesError
from src.ar_bonds.instruments import TWIN_PAIRS, SeriesCode, bond_series, series_of_ticker

ALL_CODES = list(SeriesCode)


def _flow(code: SeriesCode, day: str) -> tuple:
    sched = bond_series(code).schedule()
    k = sched.nominal_dates.get_loc(pd.Timestamp(day))
    return sched.coupons[k], sched.amortizations[k], sched.outstanding[k]


class TestSchedules:
    @pytest.mark.parametrize("code", ALL_CODES, ids=lambda c: c.value)
    def test_amortizations_sum_to_100_and_outstanding_runs_off(self, code):
        sched = bond_series(code).schedule()
        np.testing.assert_allclose(sched.amortizations.sum(), 100.0, atol=1e-9)
        np.testing.assert_allclose(sched.outstanding[0], 100.0, atol=0)
        np.testing.assert_allclose(sched.outstanding[-1], sched.amortizations[-1], atol=1e-9)
        np.testing.assert_allclose(sched.amounts, sched.coupons + sched.amortizations, atol=0)

    @pytest.mark.parametrize("code", ALL_CODES, ids=lambda c: c.value)
    def test_payment_dates_are_jan_and_jul_9_from_2021(self, code):
        dates = bond_series(code).schedule().nominal_dates
        assert dates[0] == pd.Timestamp("2021-01-09")
        assert set(dates.day) == {9} and set(dates.month) <= {1, 7}
        assert (np.diff(dates.month.to_numpy() + 12 * dates.year.to_numpy()) == 6).all()

    @pytest.mark.parametrize(
        "code,last",
        [
            (SeriesCode.S29, "2029-07-09"),
            (SeriesCode.S30, "2030-07-09"),
            (SeriesCode.S35, "2035-07-09"),
            (SeriesCode.S38, "2038-01-09"),
            (SeriesCode.S41, "2041-07-09"),
        ],
        ids=lambda x: str(x),
    )
    def test_maturity(self, code, last):
        assert bond_series(code).schedule().nominal_dates[-1] == pd.Timestamp(last)

    @pytest.mark.parametrize(
        "code,day,coupon,amort,outstanding",
        [
            (SeriesCode.S29, "2021-01-09", 0.5, 0.0, 100.0),
            (SeriesCode.S30, "2021-01-09", 0.0625, 0.0, 100.0),
            (SeriesCode.S30, "2022-01-09", 0.25, 0.0, 100.0),
            (SeriesCode.S30, "2024-07-09", 0.375, 4.0, 100.0),
            (SeriesCode.S30, "2025-01-09", 0.36, 8.0, 96.0),
            (SeriesCode.S35, "2022-01-09", 0.5625, 0.0, 100.0),
            (SeriesCode.S35, "2025-01-09", 2.0625, 0.0, 100.0),
            (SeriesCode.S38, "2024-01-09", 2.125, 0.0, 100.0),
            (SeriesCode.S41, "2023-01-09", 1.75, 0.0, 100.0),
            (SeriesCode.S29, "2025-07-09", 0.45, 10.0, 90.0),
        ],
        ids=lambda x: str(x),
    )
    def test_known_coupons_and_amortizations(self, code, day, coupon, amort, outstanding):
        c, a, o = _flow(code, day)
        np.testing.assert_allclose([c, a, o], [coupon, amort, outstanding], atol=1e-12)

    def test_coupon_rate_applies_to_periods_starting_on_or_after_the_step(self):
        series = bond_series(SeriesCode.S38)
        assert series.annual_rate_pct(pd.Timestamp("2021-07-08")) == 0.125
        assert series.annual_rate_pct(pd.Timestamp("2021-07-09")) == 2.0
        assert series.annual_rate_pct(pd.Timestamp("2030-01-09")) == 5.0


class TestTwins:
    def test_five_pairs_share_the_series(self):
        assert [(p.bonar, p.globl) for p in TWIN_PAIRS] == [
            ("AL29", "GD29"),
            ("AL30", "GD30"),
            ("AL35", "GD35"),
            ("AE38", "GD38"),
            ("AL41", "GD41"),
        ]
        for pair in TWIN_PAIRS:
            assert series_of_ticker(pair.bonar) is pair.series is series_of_ticker(pair.globl)

    @pytest.mark.parametrize("ticker", ["AL31", "GD46", "AE29", "XX30", "AL30D"])
    def test_unknown_ticker_raises(self, ticker):
        with pytest.raises(UnknownSeriesError):
            series_of_ticker(ticker)
