"""SE2 non-regression guard (design §1 lock 3).

Scoping decision (tasks.md 2.27): a full 5-LAYER orchestrator run does not
exist until Slice 3 (panel dispatch is `LayerExecutionContext.universe`,
threaded by `orchestrator.py` -- out of this slice's ownership manifest).
Scoped instead to the two layers Slice 2 actually touches: the matrix
backtest engine (`Backtester.run_backtest`) and the vectorized optimizer
(`StrategyOptimizer.optimize`). Both are compared FIELD-BY-FIELD against
values captured from this build. `_matrix_backtest_core` and the existing
`StrategyOptimizer` vectorized batch loop are UNTOUCHED by this slice --
only new, additive methods/functions (`run_portfolio_backtest`,
`compute_portfolio_min_trades`, `PanelObjective`, `PortfolioReturnSeriesProducer`)
were added alongside them -- so these captured values are valid as the
pre-change baseline too.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation.base.config_classes import WalkForwardLayerConfig, WFPermutationLayerConfig
from src.core.validation.orchestrator import ValidationOrchestrator
from src.core.validation.results.wf_permutation_results import PooledVerdict
from src.preprocessing import MetricType, create_ohlc_data


def _build_fixed_seed_asset(n_bars: int = 250, seed: int = 42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="D")
    returns = rng.normal(0.0003, 0.012, n_bars)
    closes = 100.0 * np.cumprod(1 + returns)
    opens = closes * np.exp(rng.normal(0, 0.001, n_bars))
    highs = np.maximum(opens, closes) * np.exp(rng.exponential(0.002, n_bars))
    lows = np.minimum(opens, closes) * np.exp(-rng.exponential(0.002, n_bars))
    df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes}, index=dates)
    return create_ohlc_data(df, "REGRESSION_ASSET", "1d", log_space=False)


class TestSingleAssetBacktestRegression:
    def test_run_backtest_field_by_field(self):
        asset = _build_fixed_seed_asset()
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 20})
        positions = strategy.resolve_positions(asset, allow_long=True, allow_short=False)
        log_returns = asset.compute_log_returns()

        backtester = Backtester(slippage=0.001, commission=0.001, commission_type="percentage")
        [result] = backtester.run_backtest(
            positions.to_frame(name="REGRESSION_ASSET"),
            log_returns,
            signals_are_events=False,
            allow_long=True,
            allow_short=False,
        )

        assert result.total_return == pytest.approx(-0.19182299471517128, abs=1e-10)
        assert result.total_commission_costs == pytest.approx(0.028, abs=1e-10)
        assert result.total_slippage_costs == pytest.approx(0.014, abs=1e-10)


class TestSingleAssetOptimizationRegression:
    def test_optimize_field_by_field(self):
        asset = _build_fixed_seed_asset()
        backtester = Backtester(slippage=0.001, commission=0.001, commission_type="percentage")
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid={"fast_window": [5, 10], "slow_window": [20, 30]},
            backtester=backtester,
            objective_metric=MetricType.SHARPE_RATIO,
        )
        result = optimizer.optimize(asset, metrics_to_calculate=[MetricType.SHARPE_RATIO])

        assert result.optimization_success is True
        assert result.n_evaluations == 4
        assert result.best_params == {"fast_window": 10, "slow_window": 20}
        assert result.best_metric_value == pytest.approx(-0.8499438361538431, abs=1e-9)


class TestSingleAssetWalkForwardLayersRegression:
    """PVP6 (portfolio-optimization-layers task D.33): the single-asset Layers
    1, 3, 4 and 5 through the orchestrator are byte-identical to the build
    BEFORE panel per-window re-optimization (captured on commit cc9d923).
    Slice D rewrote the panel branches of `walk_forward_layer.py`,
    `wf_permutation_layer.py` and `position_sizing_layer.py`; these values pin
    that none of it leaked into the single-asset bodies."""

    # Pinned by value (tests/fixtures/single_asset_pooled_oos.npy), not by a hash of the float
    # bytes: a 1-ulp libm difference across CPUs changes the hash without changing behaviour.
    POOLED_OOS_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "single_asset_pooled_oos.npy"
    POOLED_OOS_ATOL = 1e-12
    WINDOW_PARAMS = [(10, 20), (10, 30), (10, 30), (10, 30), (10, 30)]
    WINDOW_UNSIZED = [-0.24658280739397315, -2.615966519973004, 1.9505840377396324, -np.inf, -np.inf]

    def test_layers_3_to_5_field_by_field(self):
        asset = _build_fixed_seed_asset(n_bars=1500, seed=42)
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid={"fast_window": [5, 10], "slow_window": [20, 30]},
            backtester=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
            objective_metric=MetricType.SHARPE_RATIO,
        )
        orchestrator = ValidationOrchestrator(
            data=asset,
            strategy_class=MovingAverageCrossStrategy,
            optimizer=optimizer,
            enable_persistent_cache=False,
            random_state=42,
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.6)
        orchestrator.run_layer(1)
        layer_3 = orchestrator.run_layer(
            3,
            config=WalkForwardLayerConfig(
                train_size=150, step_size=80, min_oos_size=60, warmup_bars=50, n_bootstrap=200, bootstrap_seed=7
            ),
        )
        layer_4 = orchestrator.run_layer(4, config=WFPermutationLayerConfig(n_permutations=49))
        layer_5 = orchestrator.run_layer(5)

        pooled = np.ascontiguousarray(layer_3.oos_bar_returns_pooled)
        assert pooled.shape == (400,)
        np.testing.assert_allclose(pooled, np.load(self.POOLED_OOS_FIXTURE), rtol=0, atol=self.POOLED_OOS_ATOL)

        verdict = layer_4.pooled_analysis.verdict
        assert verdict.verdict is PooledVerdict.FAIL
        assert verdict.observed_statistic == pytest.approx(-0.010661367754736029, abs=1e-12)
        assert verdict.p_value == 0.36
        assert verdict.n_windows_pooled == 5
        assert verdict.n_valid_replicates == 49

        params = [(r["best_params"]["fast_window"], r["best_params"]["slow_window"]) for r in layer_5.oos_results]
        assert params == self.WINDOW_PARAMS
        np.testing.assert_allclose(
            [r["unsized_performance"] for r in layer_5.oos_results], self.WINDOW_UNSIZED, rtol=0, atol=1e-12
        )
        assert layer_5.final_optimal_f == 1.0
