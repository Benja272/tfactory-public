"""
Unit tests for PermutationResults threshold/metric plumbing (Layer 2).

Covers:
- New PermutationResults fields (observed_metric_name, min_trades_threshold,
  n_filtered_param_sets, iterations_fully_filtered, recommendation) default
  correctly and are populated by PermutationLayer._execute_layer.
- Effect-size / statistical-power analysis becomes not-computable (None
  fields) when the observed test statistic (or effect size) is non-finite.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.core.optimization import compute_adaptive_min_trades
from src.core.result_types.optimization_results import OptimizationResult
from src.core.result_types.tester_results import EffectSizeAnalysis, PermutationResults, StatisticalPowerAnalysis
from src.core.validation.base.config_classes import PermutationLayerConfig
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.preprocessing import MetricType, OHLCData

# ---------------------------------------------------------------------------
# Helpers / fixtures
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
    best_metric_value: float, n_filtered_by_min_trades: int, n_evaluations: int = 10
) -> OptimizationResult:
    return OptimizationResult(
        best_params={},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=True,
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


# ---------------------------------------------------------------------------
# T1: PermutationResults new fields
# ---------------------------------------------------------------------------


class TestPermutationResultsNewFields:
    def test_new_fields_default_to_none_or_zero(self):
        result = PermutationResults(
            test_statistic=1.0,
            p_value=0.03,
            confidence_interval=(0.0, 1.0),
            effect_size=0.5,
            is_significant=True,
            n_samples=100,
            method="in_sample_overfitting_test_full_shuffle",
        )
        assert result.observed_metric_name is None
        assert result.min_trades_threshold is None
        assert result.n_filtered_param_sets == 0
        assert result.iterations_fully_filtered == 0
        assert result.recommendation is None

    def test_new_fields_can_be_set_explicitly(self):
        result = PermutationResults(
            test_statistic=1.0,
            p_value=0.03,
            confidence_interval=(0.0, 1.0),
            effect_size=0.5,
            is_significant=True,
            n_samples=100,
            method="in_sample_overfitting_test_full_shuffle",
            observed_metric_name="sharpe_ratio",
            min_trades_threshold=25,
            n_filtered_param_sets=12,
            iterations_fully_filtered=2,
            recommendation="PASS",
        )
        assert result.observed_metric_name == "sharpe_ratio"
        assert result.min_trades_threshold == 25
        assert result.n_filtered_param_sets == 12
        assert result.iterations_fully_filtered == 2
        assert result.recommendation == "PASS"


# ---------------------------------------------------------------------------
# T2: PermutationLayer populates the new fields
# ---------------------------------------------------------------------------


class TestPermutationLayerThresholdPlumbing:
    def test_layer_populates_threshold_and_metric_fields(self):
        df = _make_prices(300)
        ctx, insample_ohlc = _make_context(df)

        config = PermutationLayerConfig(n_permutations=5, metric=MetricType.SHARPE_RATIO)

        # Varied (non-degenerate) metric values across iterations -- a constant value
        # would make permuted_std == 0 and trigger the degenerate-null guard, which is
        # not what this test is exercising.
        opt_results = [
            _make_opt_result(best_metric_value=v, n_filtered_by_min_trades=3) for v in [0.3, 0.35, 0.4, 0.45, 0.5]
        ]
        ctx.optimizer.optimize_multiple.return_value = opt_results

        layer = PermutationLayer()
        with patch("src.core.validation.layers.permutation_layer.MonteCarloEngine") as mock_engine_cls:
            mock_engine_cls.return_value.generate_permutation_batch.return_value = [object() for _ in range(5)]
            result = layer._execute_layer(ctx, config=config)

        expected_threshold = max(compute_adaptive_min_trades(insample_ohlc), 40 // 2)

        assert isinstance(result, PermutationResults)
        assert result.observed_metric_name == "sharpe_ratio"
        assert result.min_trades_threshold == expected_threshold
        assert result.n_filtered_param_sets == 3 * 5
        assert result.iterations_fully_filtered == 0
        assert result.recommendation == ("PASS" if result.is_significant else "FAIL")

    def test_iterations_fully_filtered_counts_neg_inf_results(self):
        df = _make_prices(300)
        ctx, _ = _make_context(df)
        config = PermutationLayerConfig(n_permutations=3, metric=MetricType.SHARPE_RATIO)

        opt_results = [_make_opt_result(best_metric_value=-np.inf, n_filtered_by_min_trades=10) for _ in range(3)]
        ctx.optimizer.optimize_multiple.return_value = opt_results

        layer = PermutationLayer()
        with patch("src.core.validation.layers.permutation_layer.MonteCarloEngine") as mock_engine_cls:
            mock_engine_cls.return_value.generate_permutation_batch.return_value = [object() for _ in range(3)]
            with pytest.warns(UserWarning, match="[Dd]egenerate"):
                result = layer._execute_layer(ctx, config=config)

        # All 3 iterations fully filtered -> degenerate null (permuted_std == 0 AND
        # invalid_fraction == 1.0 > MAX_INVALID_PERMUTATION_FRACTION). This is not a
        # real statistical FAIL -- it must be flagged NOT_VALIDATABLE, never PASS.
        assert result.iterations_fully_filtered == 3
        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.is_significant is False
        assert np.isnan(result.p_value)


# ---------------------------------------------------------------------------
# T3: Non-finite guard on effect-size / power analysis
# ---------------------------------------------------------------------------


class TestNonFiniteEffectSizeGuard:
    def test_effect_size_analysis_not_computable_when_test_statistic_is_neg_inf(self):
        result = PermutationResults(
            test_statistic=-np.inf,
            p_value=1.0,
            confidence_interval=(0.0, 0.0),
            effect_size=-np.inf,
            is_significant=False,
            n_samples=100,
            method="in_sample_overfitting_test_full_shuffle",
        )

        analysis = result.get_effect_size_analysis()
        assert isinstance(analysis, EffectSizeAnalysis)
        assert analysis.cohens_d is None
        assert analysis.effect_size_magnitude == "NOT_COMPUTABLE"
        assert analysis.practical_significance is None
        assert analysis.effect_size_ci_lower is None
        assert analysis.effect_size_ci_upper is None

    def test_power_analysis_not_computable_when_test_statistic_is_neg_inf(self):
        result = PermutationResults(
            test_statistic=-np.inf,
            p_value=1.0,
            confidence_interval=(0.0, 0.0),
            effect_size=-np.inf,
            is_significant=False,
            n_samples=100,
            method="in_sample_overfitting_test_full_shuffle",
        )

        power = result.get_statistical_power_analysis()
        assert isinstance(power, StatisticalPowerAnalysis)
        assert power.estimated_power is None
        assert power.power_assessment == "NOT_COMPUTABLE"
        assert power.n_for_power_80 is None
        assert power.n_for_power_90 is None
        assert power.n_for_power_95 is None

    def test_effect_size_analysis_not_computable_when_only_effect_size_is_neg_inf(self):
        """Asymmetric case: test_statistic finite, effect_size non-finite -> still NOT_COMPUTABLE."""
        result = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=-np.inf,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
        )

        analysis = result.get_effect_size_analysis()
        assert analysis.cohens_d is None
        assert analysis.effect_size_magnitude == "NOT_COMPUTABLE"

        power = result.get_statistical_power_analysis()
        assert power.estimated_power is None
        assert power.power_assessment == "NOT_COMPUTABLE"

    def test_effect_size_analysis_not_computable_when_only_test_statistic_is_neg_inf(self):
        """Asymmetric case (vice versa): effect_size finite, test_statistic non-finite -> still NOT_COMPUTABLE."""
        result = PermutationResults(
            test_statistic=-np.inf,
            p_value=1.0,
            confidence_interval=(0.0, 0.0),
            effect_size=0.72,
            is_significant=False,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
        )

        analysis = result.get_effect_size_analysis()
        assert analysis.cohens_d is None
        assert analysis.effect_size_magnitude == "NOT_COMPUTABLE"

        power = result.get_statistical_power_analysis()
        assert power.estimated_power is None
        assert power.power_assessment == "NOT_COMPUTABLE"

    def test_effect_size_analysis_still_computes_for_finite_values(self):
        """Regression: normal finite inputs must keep producing real numbers."""
        result = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.72,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
        )

        analysis = result.get_effect_size_analysis()
        assert analysis.cohens_d == 0.72
        assert analysis.effect_size_magnitude == "MEDIUM"
        assert analysis.practical_significance == 1

        power = result.get_statistical_power_analysis()
        assert power.estimated_power is not None
        assert 0.0 <= power.estimated_power <= 0.99
        assert power.power_assessment in {"ADEQUATE", "MODERATE", "LOW"}


# ---------------------------------------------------------------------------
# T4: p_value == alpha boundary must be a strict FAIL (is_significant = p < alpha)
# ---------------------------------------------------------------------------


class TestPValueAlphaBoundaryIsStrict:
    def test_p_value_exactly_equal_to_alpha_recommends_fail(self):
        """p_value = (n_better + 1) / (n + 1). With 19 permutations all strictly
        below the in-sample baseline, n_better=0 -> p_value = 1/20 = 0.05, exactly
        equal to the default alpha=0.05. is_significant must be False (p < alpha,
        strict) so recommendation must be FAIL, never PASS on a tie."""
        df = _make_prices(300)
        ctx, _ = _make_context(df, best_performance=1.0)
        config = PermutationLayerConfig(n_permutations=19, metric=MetricType.SHARPE_RATIO, alpha=0.05)

        # Varied (non-degenerate) values, all strictly below the 1.0 baseline so
        # n_better stays 0 -- a constant value would make permuted_std == 0 and
        # trigger the (unrelated) degenerate-null guard instead of exercising the
        # alpha boundary this test targets.
        opt_results = [
            _make_opt_result(best_metric_value=0.5 + 0.01 * i, n_filtered_by_min_trades=0) for i in range(19)
        ]
        ctx.optimizer.optimize_multiple.return_value = opt_results

        layer = PermutationLayer()
        with patch("src.core.validation.layers.permutation_layer.MonteCarloEngine") as mock_engine_cls:
            mock_engine_cls.return_value.generate_permutation_batch.return_value = [object() for _ in range(19)]
            result = layer._execute_layer(ctx, config=config)

        assert result.p_value == pytest.approx(0.05)
        assert result.is_significant is False
        assert result.recommendation == "FAIL"
