"""The regime performance summary displays log returns as simple percentages.

Performance series are log returns (library convention). ``log_return * 100`` is still a log
return; the display value is ``(exp(log_return) - 1) * 100``.
"""

import numpy as np
import pandas as pd

from src.visualization.charts.regime_charts import RegimeCharts

DATES = pd.bdate_range("2024-01-01", periods=6)
REGIMES = pd.Series(["bull", "bull", "bull", "bear", "bear", "bear"], index=DATES)
LOG_RETURNS = pd.Series([0.10, 0.20, 0.30, -0.05, -0.10, -0.15], index=DATES)


def _figure():
    return RegimeCharts.create_regime_performance_summary(REGIMES, LOG_RETURNS)


def _simple_pct(log_values) -> np.ndarray:
    return (np.exp(np.asarray(log_values, dtype=float)) - 1.0) * 100.0


def test_average_bar_shows_simple_percent_of_the_mean_log_return():
    bar = next(t for t in _figure().data if t.type == "bar")
    expected = {"bull": _simple_pct(0.20), "bear": _simple_pct(-0.10)}
    for regime, value in zip(bar.x, bar.y):
        np.testing.assert_allclose(value, expected[regime])


def test_distribution_boxes_show_simple_percent_per_period():
    boxes = {t.name: np.asarray(t.y, dtype=float) for t in _figure().data if t.type == "box"}
    np.testing.assert_allclose(np.sort(boxes["bull"]), _simple_pct([0.10, 0.20, 0.30]))
    np.testing.assert_allclose(np.sort(boxes["bear"]), _simple_pct([-0.15, -0.10, -0.05]))


def test_subtitle_overall_average_is_simple_percent():
    title = _figure().layout.title.text
    assert f"Overall Avg: {_simple_pct(0.05):.2f}%" in title
