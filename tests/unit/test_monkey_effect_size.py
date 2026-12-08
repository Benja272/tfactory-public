"""
Unit tests for the monkey-test effect size, power and recommendation.

`effect_size` is the strategy's distance from the random-strategy null in null
standard deviations: (original_performance - mean(random)) / std(random), with
np.std (ddof=0), the same convention as `random_distribution.std`.
`statistical_power` comes from that effect size at the test's alpha. A
degenerate null (std < 1e-12) is not validatable: effect size and power are
NaN and the recommendation is NOT_VALIDATABLE.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.core.result_types.tester_results import RandomDistributionStats
from src.core.tester import _monkey_effect_size, monkey_test
from src.preprocessing import MetricType


def _prices(n_bars: int = 200) -> pd.DataFrame:
    close = 100.0 * np.exp(np.cumsum(np.random.default_rng(5).normal(0.0, 0.01, n_bars)))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.002, "Low": close * 0.998, "Close": close, "Volume": 1e6},
        index=pd.bdate_range("2024-01-01", periods=n_bars),
    )


def _strong_performance(data: pd.DataFrame) -> float:
    return 10.0


def _null_performance(data: pd.DataFrame) -> float:
    return 0.0


class TestMonkeyEffectSize:
    def test_effect_size_is_distance_from_null_in_null_standard_deviations(self):
        # mean 3, np.std (ddof=0) sqrt(2): (6 - 3) / sqrt(2)
        assert _monkey_effect_size(6.0, np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == pytest.approx(3.0 / np.sqrt(2.0))

    def test_effect_size_is_nan_for_a_degenerate_null(self):
        assert np.isnan(_monkey_effect_size(1.0, np.full(30, 0.1)))

    def test_monkey_test_effect_size_matches_random_distribution(self):
        result = monkey_test(
            _null_performance, _prices(), n_random_strategies=60, metric=MetricType.TOTAL_RETURN, random_state=3
        )
        expected = (0.0 - result.random_distribution.mean) / result.random_distribution.std

        assert np.isfinite(result.effect_size)
        assert result.effect_size == pytest.approx(expected, rel=1e-12)
        assert np.isfinite(result.statistical_power)

    def test_strong_strategy_passes(self):
        result = monkey_test(
            _strong_performance, _prices(), n_random_strategies=100, metric=MetricType.TOTAL_RETURN, random_state=7
        )

        assert result.percentile_rank == 100.0
        assert result.effect_size > 3.0
        assert result.statistical_power >= 0.8
        assert result.recommendation == "PASS"

    def test_null_strategy_fails(self):
        null_draws = np.random.default_rng(11).normal(size=200)
        with patch("src.core.tester._generate_random_performances", return_value=null_draws):
            result = monkey_test(
                _null_performance, _prices(), n_random_strategies=200, metric=MetricType.TOTAL_RETURN, random_state=11
            )

        assert 30.0 < result.percentile_rank < 70.0
        assert abs(result.effect_size) < 0.2
        assert result.statistical_power < 0.8
        assert result.recommendation == "FAIL"

    def test_degenerate_null_is_not_validatable(self):
        # 0.25 is exact in binary, so mean == p5 == p95 and RandomDistributionStats accepts the null.
        with patch("src.core.tester._generate_random_performances", return_value=np.full(50, 0.25)):
            with pytest.warns(UserWarning, match="Degenerate monkey-test null"):
                result = monkey_test(
                    _strong_performance,
                    _prices(),
                    n_random_strategies=50,
                    metric=MetricType.TOTAL_RETURN,
                    random_state=1,
                )

        assert np.isnan(result.effect_size)
        assert np.isnan(result.statistical_power)
        assert result.recommendation == "NOT_VALIDATABLE"


@pytest.mark.parametrize("constant", [0.1, 0.3])
def test_float_rounded_constant_null_is_not_validatable(constant):
    # np.mean of 50 copies rounds outside [p5, p95]: 0.1 -> 0.09999999999999998 (below p5),
    # 0.3 -> 0.30000000000000004 (above p95). It must still reach the degenerate-null guard.
    with patch("src.core.tester._generate_random_performances", return_value=np.full(50, constant)):
        with pytest.warns(UserWarning, match="Degenerate monkey-test null"):
            result = monkey_test(
                _strong_performance, _prices(), n_random_strategies=50, metric=MetricType.TOTAL_RETURN, random_state=1
            )

    assert result.recommendation == "NOT_VALIDATABLE"
    assert np.isnan(result.effect_size)


def _skewed_null() -> np.ndarray:
    # 49 zeros and one large value: mean 2.0 lies above p95 (0.0), a valid distribution.
    return np.append(np.zeros(49), 100.0)


def test_random_distribution_stats_accepts_mean_above_p95():
    sample = _skewed_null()
    stats = RandomDistributionStats(
        mean=float(np.mean(sample)),
        std=float(np.std(sample)),
        min=float(np.min(sample)),
        max=float(np.max(sample)),
        p5=float(np.percentile(sample, 5)),
        p95=float(np.percentile(sample, 95)),
        skewness=0.0,
        kurtosis=0.0,
    )

    assert stats.mean > stats.p95


def test_monkey_test_accepts_a_skewed_null():
    with patch("src.core.tester._generate_random_performances", return_value=_skewed_null()):
        result = monkey_test(
            _null_performance, _prices(), n_random_strategies=50, metric=MetricType.TOTAL_RETURN, random_state=1
        )

    assert result.random_distribution.mean > result.random_distribution.p95
    assert np.isfinite(result.effect_size)


@pytest.mark.parametrize(
    "overrides",
    [{"p5": 0.95, "p95": 0.9}, {"mean": 1.5}, {"mean": -0.5}, {"p95": 1.2}, {"std": -0.1}],
)
def test_random_distribution_stats_rejects_impossible_values(overrides):
    fields = {"mean": 0.5, "std": 0.1, "min": 0.0, "max": 1.0, "p5": 0.1, "p95": 0.9, "skewness": 0.0, "kurtosis": 0.0}
    fields.update(overrides)

    with pytest.raises(ValueError):
        RandomDistributionStats(**fields)
