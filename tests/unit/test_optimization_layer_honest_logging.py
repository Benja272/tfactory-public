"""
Unit tests for Layer 1 honest logging of non-finite best performance.

Bug: when every parameter set is filtered by the min-trades gate,
best_metric_value is -inf, but the layer logged it via
`validation_logger.log_result(f"Best {metric}", -inf, True)` --
hardcoded passed=True -- producing "Best sharpe_ratio: -inf (PASSED)".
The non-finite case must log honestly and must never claim PASSED.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.core.result_types.optimization_results import OptimizationResult
from src.core.validation.base.config_classes import OptimizationLayerConfig
from src.core.validation.layers.optimization_layer import OptimizationLayer
from src.preprocessing import MetricType


def _make_context():
    ctx = MagicMock()
    ctx.strategy_class.__name__ = "TestStrategy"
    ctx.enable_phase_reports = False
    ctx.output_dir = None
    ctx.universe = None  # panel dispatch lock (design §1): single-asset path

    insample_data = MagicMock()
    insample_data.data = pd.DataFrame(
        {"Close": np.arange(100.0)}, index=pd.date_range("2020-01-01", periods=100, freq="D")
    )
    ctx.get_insample_data.return_value = insample_data
    ctx.data.data = pd.DataFrame(
        {"Close": np.arange(1000.0)}, index=pd.date_range("2020-01-01", periods=1000, freq="D")
    )

    return ctx


def _make_optimization_result(best_metric_value: float, n_filtered_by_min_trades: int = 0):
    return OptimizationResult(
        best_params={"fast_window": 10, "slow_window": 30},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=True,
        n_evaluations=12,
        objective_metric="sharpe_ratio",
        n_filtered_by_min_trades=n_filtered_by_min_trades,
        error=None,
    )


class TestOptimizationLayerHonestLogging:
    def test_finite_best_performance_logs_passed(self):
        ctx = _make_context()
        ctx.optimizer.optimize.return_value = _make_optimization_result(1.25)
        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)

        layer = OptimizationLayer()
        with patch("src.core.validation.layers.optimization_layer.validation_logger") as mock_logger:
            result = layer._execute_layer(ctx, config=config)

        assert result.best_performance == 1.25
        calls = [c for c in mock_logger.log_result.call_args_list if c.args[0] == "Best sharpe_ratio"]
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args[1] == 1.25
        # Third positional arg (or `passed` kwarg) must be True; must not be flagged as a warning.
        passed = args[2] if len(args) > 2 else kwargs.get("passed")
        assert passed is True
        assert kwargs.get("warning", False) is False

    def test_non_finite_best_performance_logs_honestly_not_passed(self):
        ctx = _make_context()
        ctx.optimizer.optimize.return_value = _make_optimization_result(-np.inf, n_filtered_by_min_trades=12)
        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)

        layer = OptimizationLayer()
        with patch("src.core.validation.layers.optimization_layer.validation_logger") as mock_logger:
            result = layer._execute_layer(ctx, config=config)

        assert result.best_performance == -np.inf
        calls = [c for c in mock_logger.log_result.call_args_list if c.args[0] == "Best sharpe_ratio"]
        assert len(calls) == 1
        args, kwargs = calls[0]

        # Must never claim PASSED for a non-finite (not measurable) result.
        passed = args[2] if len(args) > 2 else kwargs.get("passed")
        assert passed is not True

        # Must be flagged as a warning (not a real pass/fail).
        assert kwargs.get("warning", False) is True

        # Message must be an honest, human-readable explanation, not the raw -inf float.
        logged_value = args[1]
        assert isinstance(logged_value, str)
        assert "not measurable" in logged_value.lower()

    def test_non_finite_performance_with_all_filtered_blames_min_trades_gate(self):
        """When every param set really was filtered by the min-trades gate
        (n_filtered_by_min_trades == n_combinations), the message may claim that
        as the root cause."""
        ctx = _make_context()
        ctx.optimizer.optimize.return_value = _make_optimization_result(-np.inf, n_filtered_by_min_trades=12)
        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)

        layer = OptimizationLayer()
        with patch("src.core.validation.layers.optimization_layer.validation_logger") as mock_logger:
            layer._execute_layer(ctx, config=config)

        calls = [c for c in mock_logger.log_result.call_args_list if c.args[0] == "Best sharpe_ratio"]
        logged_value = calls[0].args[1]
        assert "below min-trades threshold" in logged_value.lower()

    def test_non_finite_performance_without_full_filtering_uses_generic_message(self):
        """When best_metric_value is non-finite for some OTHER reason (not every
        param set was filtered by the min-trades gate), the message must not
        hardcode a root cause it did not verify."""
        ctx = _make_context()
        ctx.optimizer.optimize.return_value = _make_optimization_result(-np.inf, n_filtered_by_min_trades=3)
        config = OptimizationLayerConfig(metric=MetricType.SHARPE_RATIO)

        layer = OptimizationLayer()
        with patch("src.core.validation.layers.optimization_layer.validation_logger") as mock_logger:
            layer._execute_layer(ctx, config=config)

        calls = [c for c in mock_logger.log_result.call_args_list if c.args[0] == "Best sharpe_ratio"]
        logged_value = calls[0].args[1]
        assert "below min-trades threshold" not in logged_value.lower()
        assert "not measurable" in logged_value.lower()
        assert "non-finite" in logged_value.lower()
