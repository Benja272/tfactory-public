"""Optimizer selection honours the metric direction: MAX_DRAWDOWN picks the SMALLEST drawdown."""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.preprocessing import MetricType, create_ohlc_data

GRID = {"fast_window": [3, 5, 10], "slow_window": [20, 30, 50]}


@pytest.fixture(scope="module")
def ohlc():
    dates = pd.date_range("2022-01-01", periods=500, freq="D")
    rng = np.random.default_rng(7)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, len(dates))))
    frame = pd.DataFrame(
        {"Open": closes, "High": closes * 1.005, "Low": closes * 0.995, "Close": closes, "Volume": 1000}, index=dates
    )
    return create_ohlc_data(frame, "TEST", "1d", log_space=False)


def _optimize(ohlc, metric):
    optimizer = StrategyOptimizer(MovingAverageCrossStrategy, GRID, Backtester(), objective_metric=metric)
    return optimizer.optimize(ohlc, metrics_to_calculate=[metric], use_permutations=False)


class TestMetricDirectionSelection:
    def test_max_drawdown_selects_the_smallest_drawdown(self, ohlc):
        result = _optimize(ohlc, MetricType.MAX_DRAWDOWN)
        drawdowns = result.all_results[MetricType.MAX_DRAWDOWN.value]
        finite = drawdowns[np.isfinite(drawdowns)]
        assert finite.max() > finite.min(), "grid must contain a low and a high drawdown parameter set"
        assert result.best_metric_value == pytest.approx(finite.min())
        assert result.all_results[MetricType.MAX_DRAWDOWN.value].iloc[0] == pytest.approx(finite.min())

    def test_higher_is_better_metric_still_selects_the_largest(self, ohlc):
        result = _optimize(ohlc, MetricType.TOTAL_RETURN)
        values = result.all_results[MetricType.TOTAL_RETURN.value]
        assert result.best_metric_value == pytest.approx(values[np.isfinite(values)].max())

    @pytest.mark.parametrize("metric", list(MetricType))
    def test_worst_value_ranks_below_any_finite_value(self, metric):
        assert metric.improvement(1.0, metric.worst_value) > 0
        assert metric.improvement(metric.worst_value, 1.0) < 0

    def test_best_index_follows_direction(self):
        values = pd.Series([3.0, 1.0, 2.0], index=["a", "b", "c"])
        assert MetricType.MAX_DRAWDOWN.best_index(values) == "b"
        assert MetricType.TOTAL_RETURN.best_index(values) == "a"
