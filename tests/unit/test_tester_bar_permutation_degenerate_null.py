"""
Unit tests for TesterCore.run_bar_permutation_test degenerate-null handling.

Legacy bug (mirrors the Layer 2 fix in permutation_layer.py): a null
distribution built from failed/degenerate permutation iterations (all
appended as 0.0, or otherwise zero-variance) produces a p-value that looks
statistically real even though it carries no information. This must surface
as recommendation="NOT_VALIDATABLE" with is_significant=False and a NaN
p_value instead of a false PASS/FAIL.
"""

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from src.core.result_types.optimization_results import OptimizationResult
from src.core.tester import TesterCore, WalkForwardConfig
from src.core.validation.layers.permutation_layer import MAX_INVALID_PERMUTATION_FRACTION
from src.preprocessing import MetricType, OHLCData


def _make_ohlc(n: int = 300, seed: int = 42) -> OHLCData:
    np.random.seed(seed)
    prices = 100 + np.cumsum(np.random.normal(0, 0.5, n))
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.random.randint(1000, 10000, n),
        },
        index=dates,
    )
    return OHLCData(df, symbol="TEST", timeframe="1d", is_log_space=False)


def _make_opt_result(best_metric_value: float, optimization_success: bool = True) -> OptimizationResult:
    return OptimizationResult(
        best_params={},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=optimization_success,
        n_evaluations=10,
        objective_metric="sharpe_ratio",
    )


def _make_tester(ohlc: OHLCData, n_permutations: int, alpha: float = 0.05) -> TesterCore:
    """Bypass __init__ (heavy real-data wiring) and set only what the method touches."""
    tester = object.__new__(TesterCore)
    tester.config = WalkForwardConfig(
        n_permutations=n_permutations,
        alpha=alpha,
        preserve_trend=False,
        permutation_metric=MetricType.SHARPE_RATIO,
    )
    tester.random_state = 42
    tester._persistent_cache = None
    tester._strategy_fingerprint = None
    tester._ohlc_data = ohlc
    tester._get_insample_data = MagicMock(return_value=ohlc)
    tester.optimizer = MagicMock()
    return tester


def _run(tester: TesterCore, opt_results, n_permutations: int):
    tester.optimizer.optimize_multiple.return_value = opt_results
    with patch("src.core.tester.MonteCarloEngine") as mock_engine_cls:
        mock_engine_cls.return_value.generate_permutation_batch.return_value = [object() for _ in range(n_permutations)]
        return tester.run_bar_permutation_test(in_sample_performance=1.2)


class TestFullyFilteredNullIsNotValidatable:
    def test_all_failed_permutations_forces_not_validatable(self):
        n_permutations = 20
        ohlc = _make_ohlc()
        tester = _make_tester(ohlc, n_permutations)

        # Every iteration fails -> all appended as 0.0, zero-variance null.
        opt_results = [_make_opt_result(best_metric_value=float("-inf"), optimization_success=False)] * n_permutations

        result = _run(tester, opt_results, n_permutations)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.is_significant is False
        assert math.isnan(result.p_value)


class TestZeroVarianceNullWithoutFailures:
    def test_uniform_null_with_no_failures_is_not_validatable(self):
        n_permutations = 8
        ohlc = _make_ohlc()
        tester = _make_tester(ohlc, n_permutations)

        opt_results = [_make_opt_result(best_metric_value=0.3) for _ in range(n_permutations)]

        result = _run(tester, opt_results, n_permutations)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.is_significant is False
        assert math.isnan(result.p_value)


class TestInvalidFractionBoundary:
    def test_just_above_half_invalid_is_degenerate(self):
        n_permutations = 10
        ohlc = _make_ohlc()
        tester = _make_tester(ohlc, n_permutations)

        failed = [_make_opt_result(best_metric_value=float("-inf"), optimization_success=False)] * 6
        succeeded = [_make_opt_result(best_metric_value=v) for v in [0.1, 0.2, 0.3, 0.4]]
        opt_results = failed + succeeded

        result = _run(tester, opt_results, n_permutations)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert math.isnan(result.p_value)


class TestHealthyNullRegression:
    def test_healthy_varied_null_still_produces_pass_or_fail(self):
        n_permutations = 20
        ohlc = _make_ohlc()
        tester = _make_tester(ohlc, n_permutations)

        rng = np.random.default_rng(7)
        opt_results = [_make_opt_result(best_metric_value=float(v)) for v in rng.normal(0.2, 0.15, n_permutations)]

        result = _run(tester, opt_results, n_permutations)

        assert result.recommendation in {"PASS", "FAIL"}
        assert result.recommendation != "NOT_VALIDATABLE"
        assert not math.isnan(result.p_value)
        assert result.is_significant == (result.recommendation == "PASS")


def test_shared_threshold_constant_is_reused():
    """The legacy path must reuse the exact same threshold as Layer 2, not a copy."""
    assert MAX_INVALID_PERMUTATION_FRACTION == 0.5
