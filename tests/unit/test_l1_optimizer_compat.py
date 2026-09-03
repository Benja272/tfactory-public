"""Unit tests for Layer 1 (in-sample optimization) — the DG17 twin (9.11).

`optimization_layer.py` used to call
`context.optimizer.optimize(insample_data, min_trades_for_metric=adaptive_min_trades)`
unconditionally. `StrategyOptimizer.optimize()` accepts that kwarg;
`HybridBayesianOptimizer`-shaped optimizers (`optimize(self, data)`, no extra
kwargs) do not, so Layer 1 crashed outright on any non-grid optimizer — the
identical defect P9 fixed in Layer 2 via `_resolve_optimizer_kwargs`, now
promoted to `src.core.validation.base.optimizer_compat` and shared by both
layers.
"""

from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from src.core.optimization import BaseOptimizer
from src.core.result_types.optimization_results import OptimizationResult
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import OptimizationLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.preprocessing import MetricType, OHLCData


class _DummyStrategy(Strategy):
    """Only its class object is needed to satisfy `BaseOptimizer.__init__`'s
    `issubclass` check — never instantiated by the fake optimizer below."""

    def _validate_parameters(self) -> None:
        return None

    def generate_signals(self, data):
        raise NotImplementedError


def _make_prices(n: int = 300, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    prices = 100 + np.cumsum(np.random.normal(0, 0.5, n))
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.random.randint(1000, 10000, n),
        },
        index=dates,
    )


def _opt_result(best_metric_value: float, n_trades: int = 40) -> OptimizationResult:
    return OptimizationResult(
        best_params={"fast": 10},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=True,
        n_evaluations=10,
        objective_metric="sharpe_ratio",
        all_results=pd.DataFrame({"sharpe_ratio": [best_metric_value], "n_trades": [n_trades]}),
    )


class _BayesianStyleFakeOptimizer(BaseOptimizer):
    """Mimics `HybridBayesianOptimizer`'s call shape: `optimize(self, data)`
    only — no `min_trades_for_metric`, no `**kwargs`."""

    def __init__(self, strategy_class, backtester, bo_iterations: int = 50, random_state: int = 0):
        super().__init__(strategy_class, backtester, MetricType.SHARPE_RATIO, random_state)
        self.bo_iterations = bo_iterations
        self.calls: List[Any] = []

    def get_id(self) -> str:
        return "fake_bayesian_v1"

    def optimize(self, data) -> OptimizationResult:
        self.calls.append(data)
        return _opt_result(best_metric_value=1.1)


def _make_context(insample_ohlc: OHLCData, full_ohlc: OHLCData) -> LayerExecutionContext:
    return LayerExecutionContext(
        data=full_ohlc,
        strategy_class=_DummyStrategy,
        optimizer=None,
        memory_cache={},
        random_state=42,
        data_boundaries={"insample_start": 0, "insample_end": len(insample_ohlc.data), "oos_start": 0, "oos_end": 0},
        enable_phase_reports=False,
        output_dir=None,
    )


class TestLayer1SurvivesANonGridOptimizer:
    def test_bayesian_style_optimizer_does_not_crash_layer_1(self):
        """Before the fix, calling `optimize(insample_data,
        min_trades_for_metric=...)` unconditionally raised a `TypeError`
        inside a Bayesian-shaped optimizer's `optimize(self, data)`."""
        df = _make_prices(300)
        full_ohlc = OHLCData(df, symbol="TEST", timeframe="1d", is_log_space=False)
        insample_ohlc = full_ohlc.slice_by_index(0, 300)
        context = _make_context(insample_ohlc, full_ohlc)

        fake_optimizer = _BayesianStyleFakeOptimizer(strategy_class=_DummyStrategy, backtester=None)
        context.optimizer = fake_optimizer

        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)
        layer = OptimizationLayer()

        result = layer._execute_layer(context, config=config)

        assert len(fake_optimizer.calls) == 1
        assert result.optimization_success is True
        assert result.best_performance == pytest.approx(1.1)

    def test_grid_search_optimizer_still_receives_min_trades_for_metric(self):
        """Regression: the fix must not stop passing `min_trades_for_metric`
        to optimizers that DO accept it."""
        df = _make_prices(300)
        full_ohlc = OHLCData(df, symbol="TEST", timeframe="1d", is_log_space=False)
        insample_ohlc = full_ohlc.slice_by_index(0, 300)
        context = _make_context(insample_ohlc, full_ohlc)

        received_kwargs = {}

        class _GridStyleFakeOptimizer(BaseOptimizer):
            def get_id(self) -> str:
                return "fake_grid_v1"

            def optimize(self, data, min_trades_for_metric: int = 0) -> OptimizationResult:
                received_kwargs["min_trades_for_metric"] = min_trades_for_metric
                return _opt_result(best_metric_value=1.2)

        context.optimizer = _GridStyleFakeOptimizer(_DummyStrategy, None, MetricType.SHARPE_RATIO, 42)

        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)
        layer = OptimizationLayer()
        result = layer._execute_layer(context, config=config)

        assert "min_trades_for_metric" in received_kwargs
        assert result.optimization_success is True

    def test_bayesian_style_optimizer_reports_the_filter_as_not_applied(self):
        """9.11: Layer 1 must stay honest about the adaptive min-trades
        filter — when the kwarg was withheld, the result must not present
        the filter as having run."""
        df = _make_prices(300)
        full_ohlc = OHLCData(df, symbol="TEST", timeframe="1d", is_log_space=False)
        insample_ohlc = full_ohlc.slice_by_index(0, 300)
        context = _make_context(insample_ohlc, full_ohlc)
        context.optimizer = _BayesianStyleFakeOptimizer(strategy_class=_DummyStrategy, backtester=None)

        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)
        layer = OptimizationLayer()
        result = layer._execute_layer(context, config=config)

        assert result.min_trades_filter_applied is False

    def test_grid_search_optimizer_reports_the_filter_as_applied(self):
        """Regression: the honesty flag must still read True for the
        production grid-search path."""
        df = _make_prices(300)
        full_ohlc = OHLCData(df, symbol="TEST", timeframe="1d", is_log_space=False)
        insample_ohlc = full_ohlc.slice_by_index(0, 300)
        context = _make_context(insample_ohlc, full_ohlc)

        class _GridStyleFakeOptimizer(BaseOptimizer):
            def get_id(self) -> str:
                return "fake_grid_v1"

            def optimize(self, data, min_trades_for_metric: int = 0) -> OptimizationResult:
                return _opt_result(best_metric_value=1.2)

        context.optimizer = _GridStyleFakeOptimizer(_DummyStrategy, None, MetricType.SHARPE_RATIO, 42)

        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)
        layer = OptimizationLayer()
        result = layer._execute_layer(context, config=config)

        assert result.min_trades_filter_applied is True
