"""HAC inference: Newey-West SE, fixed-b critical value, weekly precision-weighted statistic."""

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from src.simulation import hac_inference
from src.simulation.hac_inference import (
    HACInputError,
    NeweyWestResult,
    UnsupportedAlphaError,
    WeeklyMeans,
    WeeklyStatistic,
    fixed_b_critical_value,
    newey_west_se,
    weekly_means,
    weekly_precision_weighted_t,
)

X = np.array([1.0, 3.0, -2.0, 4.0, 0.0, 2.0, -1.0, 5.0])
N_W = np.array([2, 4, 4, 4, 4, 4, 5, 5])
YBAR = np.array([-0.75, 1.75, -3.25, 2.75, -1.25, 0.75, -1.75, 3.05])


def _weeks(counts: np.ndarray, means: np.ndarray) -> WeeklyMeans:
    weeks = pd.period_range("2026-01-05", periods=len(means), freq="W-SUN")
    return WeeklyMeans(weeks=weeks, means=means, counts=counts)


class TestNeweyWest:
    def test_nw4_hand_fixture(self):
        result = newey_west_se(X, lags=4)
        assert isinstance(result, NeweyWestResult)
        assert result.mean == pytest.approx(1.5, abs=1e-12)
        assert result.standard_error == pytest.approx(math.sqrt(13 / 80), abs=1e-12)
        assert result.t_statistic == pytest.approx(math.sqrt(180 / 13), abs=1e-12)
        assert result.lags == 4
        assert result.n_obs == 8

    def test_lag_zero_is_plain_variance(self):
        assert newey_west_se(X, lags=0).standard_error == pytest.approx(math.sqrt(42 / 64), abs=1e-12)

    def test_lags_not_below_n_raise(self):
        with pytest.raises(HACInputError):
            newey_west_se(X, lags=8)

    def test_negative_lags_raise(self):
        with pytest.raises(HACInputError):
            newey_west_se(X, lags=-1)

    def test_constant_series_raises_without_clipping(self):
        with pytest.raises(HACInputError):
            newey_west_se(np.full(8, 2.0), lags=2)

    def test_non_finite_input_raises(self):
        with pytest.raises(HACInputError):
            newey_west_se(np.array([1.0, np.nan, 2.0, 3.0]), lags=1)


class TestFixedB:
    @pytest.mark.parametrize("n,published", [(25, 2.5662608), (27, 2.5207739), (44, 2.3020225)])
    def test_polynomial_values_and_published_table(self, n, published):
        b = 5 / n
        poly = 1.9600 + 2.9694 * b + 0.4160 * b**2 - 0.5324 * b**3
        value = fixed_b_critical_value(n, 5, 0.025)
        assert value == pytest.approx(poly, abs=1e-12)
        assert value == pytest.approx(published, abs=1e-7)
        assert value == pytest.approx(round(published, 3), abs=5e-4)

    def test_other_alpha_raises(self):
        with pytest.raises(UnsupportedAlphaError):
            fixed_b_critical_value(25, 5, 0.05)

    @pytest.mark.parametrize("n,bandwidth", [(25, 0), (25, 26), (25, -1)])
    def test_b_outside_unit_interval_raises(self, n, bandwidth):
        with pytest.raises(HACInputError):
            fixed_b_critical_value(n, bandwidth, 0.025)

    def test_b_equal_to_one_is_accepted(self):
        assert fixed_b_critical_value(25, 25, 0.025) == pytest.approx(1.9600 + 2.9694 + 0.4160 - 0.5324, abs=1e-12)


class TestWeekly:
    def test_hand_fixture(self):
        stat = weekly_precision_weighted_t(_weeks(N_W, YBAR), lags=4)
        assert isinstance(stat, WeeklyStatistic)
        assert stat.mean == pytest.approx(0.25, abs=1e-12)
        np.testing.assert_allclose(stat.z, [-0.5, 1.5, -3.5, 2.5, -1.5, 0.5, -2.5, 3.5], atol=1e-12)
        assert stat.t_statistic == pytest.approx(math.sqrt(5 / 13), abs=1e-12)

    def test_equal_weeks_give_plain_mean(self):
        stat = weekly_precision_weighted_t(_weeks(np.full(8, 5), YBAR), lags=4)
        assert stat.mean == pytest.approx(0.1625, abs=1e-12)
        assert stat.mean == pytest.approx(float(np.mean(YBAR)), abs=1e-12)

    def test_week_without_valid_day_is_dropped_not_zeroed(self):
        index = pd.date_range("2026-01-05", periods=21, freq="D")  # Mon of three W-SUN weeks
        values = np.arange(21, dtype=float)
        valid = np.ones(21, dtype=bool)
        valid[7:14] = False  # the whole second week is invalid
        valid[0] = False  # first week keeps six valid days
        weeks = weekly_means(values, index, valid)
        assert len(weeks.means) == 2
        np.testing.assert_array_equal(weeks.counts, [6, 7])
        assert weeks.means[0] == pytest.approx(np.mean(values[1:7]), abs=1e-12)
        assert weeks.means[1] == pytest.approx(np.mean(values[14:21]), abs=1e-12)

    def test_weekly_means_ignores_nan_on_invalid_days(self):
        index = pd.date_range("2026-01-05", periods=7, freq="D")
        values = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0])
        valid = np.array([True, True, False, True, True, True, True])
        weeks = weekly_means(values, index, valid)
        assert weeks.means[0] == pytest.approx(np.mean([1, 2, 4, 5, 6, 7]), abs=1e-12)

    def test_zero_count_week_rejected_by_statistic(self):
        counts = N_W.copy()
        counts[0] = 0
        with pytest.raises(HACInputError):
            weekly_precision_weighted_t(_weeks(counts, YBAR), lags=4)

    def test_misaligned_inputs_raise(self):
        with pytest.raises(HACInputError):
            weekly_means(np.zeros(3), pd.date_range("2026-01-05", periods=4), np.ones(4, dtype=bool))


class TestSurface:
    def test_no_public_p_value(self):
        public = [name for name in dir(hac_inference) if not name.startswith("_")]
        assert not [name for name in public if "p_value" in name.lower()]
        for cls in (NeweyWestResult, WeeklyStatistic):
            assert not [f.name for f in dataclasses.fields(cls) if "p_value" in f.name]

    def test_module_does_not_import_scipy(self):
        assert "scipy" not in open(hac_inference.__file__).read()
