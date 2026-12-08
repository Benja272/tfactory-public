"""TesterCore.run_bar_permutation_test honors the same overrides as the walk-forward permutation.

Layer 2 used to read only ``permutation_metric`` from its overrides and silently fall back to the
config for ``n_permutations``, ``alpha`` and ``preserve_trend``, while Layer 4 honored them. The
same ``run_comprehensive_validation(n_permutations=..., alpha=...)`` call therefore ran the two
permutation layers under different settings.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.core.tester import TesterCore, WalkForwardConfig
from src.preprocessing import OHLCData

CONFIG_PERMUTATIONS = 40
CONFIG_ALPHA = 0.05


def _random_walk(n: int = 600, seed: int = 11) -> OHLCData:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
    data = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.004,
            "Low": close * 0.996,
            "Close": close,
            "Volume": [1_000_000] * n,
        },
        index=pd.bdate_range("2022-01-03", periods=n),
    )
    return OHLCData(data, symbol="RW", timeframe="1d", is_log_space=False)


@pytest.fixture
def tester() -> TesterCore:
    optimizer = StrategyOptimizer(
        strategy_class=MovingAverageCrossStrategy,
        param_grid={"fast_window": [5], "slow_window": [10]},
        backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
    )
    config = WalkForwardConfig(
        n_permutations=CONFIG_PERMUTATIONS,
        alpha=CONFIG_ALPHA,
        insample_ratio=0.5,
        enable_persistent_cache=False,
    )
    return TesterCore(optimizer=optimizer, data=_random_walk(), config=config, random_state=3)


class TestBarPermutationOverrides:
    def test_config_values_apply_without_overrides(self, tester):
        result = tester.run_bar_permutation_test(in_sample_performance=0.5)
        assert result.n_permutations_attempted == CONFIG_PERMUTATIONS
        assert result.alpha == CONFIG_ALPHA

    def test_n_permutations_and_alpha_overrides_are_honored(self, tester):
        result = tester.run_bar_permutation_test(in_sample_performance=0.5, n_permutations=12, alpha=0.5)
        assert result.n_permutations_attempted == 12
        assert result.alpha == 0.5
        assert result.is_significant == (result.p_value < 0.5)

    def test_preserve_trend_override_is_honored(self, tester):
        result = tester.run_bar_permutation_test(in_sample_performance=0.5, n_permutations=8, preserve_trend=True)
        assert "trend_preserving" in result.method
