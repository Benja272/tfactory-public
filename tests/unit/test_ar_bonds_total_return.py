"""Total-return series crediting cash flows on ex-dates, and the twin-pair relative series."""

import numpy as np
import pandas as pd
import pytest

from src.ar_bonds.errors import HeldOutError, PriceSeriesError
from src.ar_bonds.instruments import TWIN_PAIRS, SeriesCode
from src.ar_bonds.prices import DirtyPriceSeries
from src.ar_bonds.settlement import FlowTable
from src.ar_bonds.total_return import build_pair, credited_flows, total_return

T = pd.Timestamp
END = T("2024-12-31")
DATES = pd.bdate_range("2024-01-01", periods=12)
PAIR_30 = TWIN_PAIRS[1]


def _prices(ticker, close, volume=None, dates=DATES, end=END) -> DirtyPriceSeries:
    vol = np.ones(len(dates)) if volume is None else np.asarray(volume, float)
    px = np.asarray(close, float)
    return DirtyPriceSeries(ticker, dates, px, px, px, px, vol, end)


def _flows(ex_days, amounts, series=SeriesCode.S30) -> FlowTable:
    ex = pd.DatetimeIndex(ex_days)
    return FlowTable(
        series=series,
        nominal_dates=ex + pd.Timedelta(days=3),
        payment_days=ex + pd.Timedelta(days=3),
        ex_dates=ex,
        amounts=np.asarray(amounts, float),
    )


class TestCreditedFlows:
    def test_each_ex_date_credited_once_on_first_series_day_on_or_after_it(self):
        dates = DATES.drop(DATES[4])  # ex-date DATES[4] is not a series day
        table = _flows([DATES[2], DATES[4], DATES[9]], [1.0, 2.0, 4.0])
        cf = credited_flows(dates, table)
        expected = np.zeros(len(dates))
        expected[[2, 4, 8]] = [1.0, 2.0, 4.0]
        np.testing.assert_allclose(cf, expected, atol=0)

    def test_ex_date_on_first_day_or_after_last_day_is_not_credited(self):
        table = _flows([DATES[0] - pd.Timedelta(days=3), DATES[0], DATES[-1] + pd.Timedelta(days=1)], [1.0, 2.0, 4.0])
        np.testing.assert_allclose(credited_flows(DATES, table), np.zeros(len(DATES)), atol=0)

    def test_unknown_ex_dates_are_not_credited(self):
        table = FlowTable(
            SeriesCode.S30,
            pd.DatetimeIndex(["2024-01-05", "2025-01-09"]),
            pd.DatetimeIndex(["2024-01-05", pd.NaT]),
            pd.DatetimeIndex(["2024-01-04", pd.NaT]),
            np.array([1.0, 3.0]),
        )
        cf = credited_flows(DATES, table)
        assert cf.sum() == 1.0 and cf[3] == 1.0


class TestTotalReturn:
    def setup_method(self):
        rng = np.random.default_rng(7)
        self.close = 60.0 + np.cumsum(rng.normal(0, 0.3, len(DATES)))
        self.close[5] -= 4.0  # dirty price drops by the flow on the ex-date
        self.table = _flows([DATES[5]], [4.0])

    def test_log_return_and_index(self):
        tr = total_return(_prices("AL30", self.close), DATES, self.table)
        p, cf = self.close, np.zeros(len(DATES))
        cf[5] = 4.0
        expected = np.log((p[1:] + cf[1:]) / p[:-1])
        assert np.isnan(tr.log_return[0])
        np.testing.assert_allclose(tr.log_return[1:], expected, atol=1e-12)
        idx = tr.index()
        no_flow = np.flatnonzero(cf == 0)[1:]
        np.testing.assert_allclose(idx[no_flow] / idx[no_flow - 1], p[no_flow] / p[no_flow - 1], atol=1e-12)
        np.testing.assert_allclose(idx[5] / idx[4], (p[5] + 4.0) / p[4], atol=1e-12)
        assert idx[0] == 1.0

    def test_subset_of_days(self):
        days = DATES[::2]
        tr = total_return(_prices("AL30", self.close), days, self.table)
        p = self.close[::2]
        np.testing.assert_allclose(tr.log_return[3], np.log((p[3] + 4.0) / p[2]), atol=1e-12)

    def test_day_without_price_raises(self):
        prices = _prices("AL30", self.close[:-1], dates=DATES[:-1])
        with pytest.raises(PriceSeriesError):
            total_return(prices, DATES, self.table)


class TestBuildPair:
    def test_pair_uses_days_both_legs_traded_and_shared_flows(self):
        al_close = np.linspace(60.0, 62.0, len(DATES))
        gd_close = np.linspace(65.0, 66.0, len(DATES))
        al = _prices("AL30", al_close, volume=[1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        gd = _prices("GD30", gd_close, volume=[1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1])
        pair = build_pair(PAIR_30, al, gd, _flows([DATES[6]], [2.0]))
        keep = np.array([0, 1, 3, 5, 6, 7, 8, 9, 10, 11])
        assert list(pair.dates) == list(DATES[keep])
        cf = np.zeros(len(keep))
        cf[4] = 2.0
        r_al = np.log((al_close[keep][1:] + cf[1:]) / al_close[keep][:-1])
        r_gd = np.log((gd_close[keep][1:] + cf[1:]) / gd_close[keep][:-1])
        np.testing.assert_allclose(pair.bonar.log_return[1:], r_al, atol=1e-12)
        np.testing.assert_allclose(pair.relative[1:], r_al - r_gd, atol=1e-12)
        assert np.isnan(pair.relative[0])

    def test_flow_table_of_another_series_raises(self):
        al = _prices("AL30", np.full(len(DATES), 60.0))
        gd = _prices("GD30", np.full(len(DATES), 65.0))
        with pytest.raises(ValueError, match="series"):
            build_pair(PAIR_30, al, gd, _flows([DATES[6]], [2.0], series=SeriesCode.S35))

    def test_legs_admitted_to_different_ends_raise(self):
        al = _prices("AL30", np.full(len(DATES), 60.0))
        gd = _prices("GD30", np.full(len(DATES), 65.0), end=T("2025-12-31"))
        with pytest.raises(HeldOutError):
            build_pair(PAIR_30, al, gd, _flows([DATES[6]], [2.0]))
