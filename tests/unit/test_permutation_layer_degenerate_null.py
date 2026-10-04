"""
Unit tests for Layer 2 (permutation test) degenerate-null handling.

Bug: a null distribution built from iterations that are fully filtered by the
min-trades gate (all appended as 0.0) or that otherwise collapses to zero
variance produces a p-value that looks statistically real
(p = (n_better + 1) / (n + 1)) even though it carries no information. A
positive finite observed statistic against an all-zero null yields p ~ 1/(n+1)
-> "significant" -> a false PASS. This must instead surface as
recommendation="NOT_VALIDATABLE" with is_significant=False, and p_value must
not be presented as a real probability (NaN).
"""

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.core.result_types.optimization_results import OptimizationResult
from src.core.result_types.tester_results import PermutationResults
from src.core.validation.base.config_classes import PermutationLayerConfig
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.preprocessing import MetricType, OHLCData

# ---------------------------------------------------------------------------
# Helpers / fixtures (self-contained, mirrors test_permutation_layer_threshold_fields.py)
# ---------------------------------------------------------------------------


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


def _make_ohlc(df: pd.DataFrame, symbol: str = "TEST") -> OHLCData:
    return OHLCData(df, symbol=symbol, timeframe="1d", is_log_space=False)


def _make_opt_result(
    best_metric_value: float,
    n_filtered_by_min_trades: int,
    n_evaluations: int = 10,
    optimization_success: bool = True,
) -> OptimizationResult:
    return OptimizationResult(
        best_params={},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=optimization_success,
        n_evaluations=n_evaluations,
        objective_metric="sharpe_ratio",
        n_filtered_by_min_trades=n_filtered_by_min_trades,
    )


def _make_context(insample_df: pd.DataFrame, best_n_trades: int = 40, best_performance: float = 1.2):
    """Minimal mocked LayerExecutionContext for PermutationLayer._execute_layer."""
    ctx = MagicMock()
    ctx.universe = None  # single-asset path: a bare MagicMock attribute is truthy
    insample_ohlc = _make_ohlc(insample_df)
    ctx.get_insample_data.return_value = insample_ohlc
    ctx.data = insample_ohlc
    ctx.random_state = 42
    ctx.enable_phase_reports = False
    ctx.output_dir = None

    layer1_result = MagicMock()
    layer1_result.best_performance = best_performance
    layer1_result.best_n_trades = best_n_trades
    memory_cache = {"layer_1_optimization": layer1_result}
    ctx.get_memory_cache.return_value = memory_cache

    return ctx, insample_ohlc


def _run_layer(ctx, config: PermutationLayerConfig, opt_results) -> PermutationResults:
    ctx.optimizer.optimize_multiple.return_value = opt_results
    layer = PermutationLayer()
    with patch("src.core.validation.layers.permutation_layer.MonteCarloEngine") as mock_engine_cls:
        mock_engine_cls.return_value.generate_permutation_batch.return_value = [
            object() for _ in range(config.n_permutations)
        ]
        return layer._execute_layer(ctx, config=config)


# ---------------------------------------------------------------------------
# Reviewer scenario: all-zero null, large n_permutations -> would have been a
# false PASS under the old code (p ~ 1/(n+1) ~ 0.001).
# ---------------------------------------------------------------------------


class TestAllZeroNullIsNotValidatable:
    def test_fully_filtered_null_with_positive_observed_statistic_is_not_validatable(self):
        n_permutations = 999  # old code: p_value = 1/1000 = 0.001 -> "significant" -> false PASS
        df = _make_prices(300)
        ctx, _ = _make_context(df, best_performance=1.2)
        config = PermutationLayerConfig(n_permutations=n_permutations, metric=MetricType.SHARPE_RATIO)

        # Every permutation iteration is fully filtered by the min-trades gate:
        # optimization_success=True but best_metric_value=-inf (degenerate, not a real result).
        opt_results = [
            _make_opt_result(best_metric_value=-np.inf, n_filtered_by_min_trades=10) for _ in range(n_permutations)
        ]

        with pytest.warns(UserWarning, match="[Dd]egenerate"):
            result = _run_layer(ctx, config, opt_results)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.is_significant is False
        assert math.isnan(result.p_value)
        # Counters must remain untouched by the degenerate-null guard.
        assert result.iterations_fully_filtered == n_permutations


# ---------------------------------------------------------------------------
# Boundary behavior on invalid_fraction relative to MAX_INVALID_PERMUTATION_FRACTION
# ---------------------------------------------------------------------------


class TestInvalidFractionBoundary:
    def test_exactly_half_invalid_with_nonzero_variance_is_not_degenerate(self):
        """failed_fraction == 0.5 (not strictly greater) must NOT trigger NOT_VALIDATABLE
        on its own, as long as the surviving null has real variance."""
        df = _make_prices(300)
        ctx, _ = _make_context(df, best_performance=1.2)
        config = PermutationLayerConfig(n_permutations=10, metric=MetricType.SHARPE_RATIO)

        failed = [_make_opt_result(best_metric_value=-np.inf, n_filtered_by_min_trades=5) for _ in range(5)]
        succeeded = [
            _make_opt_result(best_metric_value=v, n_filtered_by_min_trades=0) for v in [0.1, 0.2, 0.3, 0.4, 0.5]
        ]
        opt_results = failed + succeeded

        result = _run_layer(ctx, config, opt_results)

        assert result.recommendation in {"PASS", "FAIL"}
        assert result.recommendation != "NOT_VALIDATABLE"
        assert not math.isnan(result.p_value)

    def test_just_above_half_invalid_is_degenerate(self):
        """failed_fraction > 0.5 (6/10) must force NOT_VALIDATABLE even though the
        surviving null still has real variance."""
        df = _make_prices(300)
        ctx, _ = _make_context(df, best_performance=1.2)
        config = PermutationLayerConfig(n_permutations=10, metric=MetricType.SHARPE_RATIO)

        failed = [_make_opt_result(best_metric_value=-np.inf, n_filtered_by_min_trades=5) for _ in range(6)]
        succeeded = [_make_opt_result(best_metric_value=v, n_filtered_by_min_trades=0) for v in [0.1, 0.2, 0.3, 0.4]]
        opt_results = failed + succeeded

        with pytest.warns(UserWarning, match="[Dd]egenerate"):
            result = _run_layer(ctx, config, opt_results)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.is_significant is False
        assert math.isnan(result.p_value)


# ---------------------------------------------------------------------------
# Zero-variance null that is NOT all failures (mixed path: no min-trades
# failures at all, but every successful iteration happens to land on the same
# metric value) must still be treated as degenerate.
# ---------------------------------------------------------------------------


class TestZeroVarianceNullWithoutFailures:
    def test_uniform_nonzero_null_with_no_failures_is_not_validatable(self):
        df = _make_prices(300)
        ctx, _ = _make_context(df, best_performance=1.2)
        config = PermutationLayerConfig(n_permutations=8, metric=MetricType.SHARPE_RATIO)

        # No failures (fraction = 0), but every iteration lands on the identical
        # nonzero value -> permuted_std == 0.
        opt_results = [_make_opt_result(best_metric_value=0.3, n_filtered_by_min_trades=0) for _ in range(8)]

        with pytest.warns(UserWarning, match="[Dd]egenerate"):
            result = _run_layer(ctx, config, opt_results)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.is_significant is False
        assert math.isnan(result.p_value)
        # Effect size must not be a garbage ratio computed from a ~zero std —
        # it is not computable when the null is degenerate.
        assert math.isnan(result.effect_size)

    def test_near_zero_std_below_tolerance_is_treated_as_degenerate(self):
        """Exact float equality (permuted_std == 0) misses near-zero variance
        caused by floating-point noise (e.g. 1e-15) — must use a tolerance."""
        df = _make_prices(300)
        ctx, _ = _make_context(df, best_performance=1.2)
        config = PermutationLayerConfig(n_permutations=8, metric=MetricType.SHARPE_RATIO)

        # Values differ only by floating-point noise far below 1e-12 -> std ~1e-16.
        base = 0.3
        opt_results = [
            _make_opt_result(best_metric_value=base + (i * 1e-16), n_filtered_by_min_trades=0) for i in range(8)
        ]

        with pytest.warns(UserWarning, match="[Dd]egenerate"):
            result = _run_layer(ctx, config, opt_results)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.is_significant is False
        assert math.isnan(result.p_value)
        assert math.isnan(result.effect_size)


# ---------------------------------------------------------------------------
# Healthy null regression: finite, varied null -> PASS/FAIL behavior unchanged.
# ---------------------------------------------------------------------------


class TestHealthyNullRegression:
    def test_healthy_varied_null_still_produces_pass_or_fail(self):
        df = _make_prices(300)
        ctx, _ = _make_context(df, best_performance=1.2)
        config = PermutationLayerConfig(n_permutations=20, metric=MetricType.SHARPE_RATIO)

        # Varied, finite null well below the observed statistic -> real signal, no failures.
        rng = np.random.default_rng(7)
        opt_results = [
            _make_opt_result(best_metric_value=float(v), n_filtered_by_min_trades=0)
            for v in rng.normal(loc=0.2, scale=0.15, size=20)
        ]

        result = _run_layer(ctx, config, opt_results)

        assert result.recommendation in {"PASS", "FAIL"}
        assert result.recommendation != "NOT_VALIDATABLE"
        assert not math.isnan(result.p_value)
        assert result.is_significant == (result.recommendation == "PASS")
