"""
Unit tests for the monkey-test bootstrap CI of the strategy's percentile rank.

`EnhancedMonkeyAnalysis.bootstrap_ci_percentile` is a percentile bootstrap
confidence interval for `percentile_rank` (the strategy's rank among the
random strategies): the random-strategy performances are resampled with
replacement and the rank of `original_performance` is recomputed per resample.
It is None only when it cannot be computed: bootstrap disabled
(`n_bootstrap == 0`) or fewer random strategies than the bootstrap engine's
minimum sample (20).
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.core.tester import SimulationConfig, _bootstrap_percentile_ci, monkey_test
from src.preprocessing import MetricType


def _seeded_ohlcv(seed: int, n_bars: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n_bars)))
    index = pd.date_range("2020-01-01", periods=n_bars, freq="D")
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1000.0},
        index=index,
    )


def _total_log_return(df: pd.DataFrame) -> float:
    return float(np.log(df["Close"].iloc[-1] / df["Close"].iloc[0]))


def _run_seeded_monkey_test() -> tuple:
    config = SimulationConfig(advanced_sampling=True, sampling_method="uniform", n_bootstrap=200, random_state=42)
    result = monkey_test(
        _total_log_return,
        _seeded_ohlcv(42),
        n_random_strategies=80,
        metric=MetricType.ROMAD,
        random_state=42,
        config=config,
    )
    return result.percentile_rank, result.enhanced_analysis.bootstrap_ci_percentile


def _ci_width(ci: tuple) -> float:
    return ci[1] - ci[0]


class TestMonkeyBootstrapPercentileCI:
    def test_ci_is_computed_and_brackets_the_percentile_rank(self):
        rank, ci = _run_seeded_monkey_test()

        assert 0.0 < rank < 100.0, "fixture must place the strategy strictly inside the random distribution"
        assert ci is not None
        lower, upper = ci
        assert np.isfinite(lower) and np.isfinite(upper)
        assert 0.0 <= lower <= rank <= upper <= 100.0
        assert lower < upper

    def test_ci_is_deterministic_for_a_fixed_seed(self):
        _, first = _run_seeded_monkey_test()
        _, second = _run_seeded_monkey_test()

        assert first is not None
        assert first == second

    def test_ci_narrows_with_more_random_strategies(self):
        config = SimulationConfig(n_bootstrap=1000)
        population = np.random.default_rng(7).normal(size=2000)

        small = _bootstrap_percentile_ci(0.0, population[:50], config, random_state=7)
        large = _bootstrap_percentile_ci(0.0, population, config, random_state=7)

        assert small is not None and large is not None
        assert _ci_width(large) < _ci_width(small) / 3
        assert large[0] <= stats.percentileofscore(population, 0.0) <= large[1]

    def test_confidence_level_comes_from_config(self):
        population = np.random.default_rng(3).normal(size=200)

        narrow = _bootstrap_percentile_ci(0.0, population, SimulationConfig(confidence_level=0.80), random_state=3)
        wide = _bootstrap_percentile_ci(0.0, population, SimulationConfig(confidence_level=0.99), random_state=3)

        assert narrow is not None and wide is not None
        assert _ci_width(narrow) < _ci_width(wide)

    def test_ci_is_none_with_fewer_random_strategies_than_bootstrap_minimum(self):
        population = np.random.default_rng(5).normal(size=19)

        assert _bootstrap_percentile_ci(0.0, population, SimulationConfig(), random_state=5) is None

    def test_ci_is_none_when_bootstrap_disabled(self):
        population = np.random.default_rng(5).normal(size=200)

        assert _bootstrap_percentile_ci(0.0, population, SimulationConfig(n_bootstrap=0), random_state=5) is None
