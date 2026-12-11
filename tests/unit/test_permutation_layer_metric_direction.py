"""Layer 2 effect size and Masters decomposition honour the metric direction."""

import numpy as np
import pandas as pd
import pytest

from src.core.validation.base.config_classes import PermutationLayerConfig
from src.core.validation.layers.permutation_layer import (
    PermutationLayer,
    _compute_m5_decomposition,
    _PermutedOptimizationOutcome,
)
from src.preprocessing import MetricType, create_ohlc_data


def _outcome(values: np.ndarray) -> _PermutedOptimizationOutcome:
    return _PermutedOptimizationOutcome(
        metric_values=values,
        replicate_signals=[],
        failed_permutations=0,
        n_results=len(values),
        invalid_fraction=0.0,
        min_trades_filter_applied=False,
        n_filtered_param_sets=0,
        iterations_fully_filtered=0,
    )


def _assess(metric: MetricType, observed: float, values: np.ndarray):
    return PermutationLayer._assess_permutation_null(PermutationLayerConfig(metric=metric), observed, _outcome(values))


class TestEffectSizeOrientation:
    def test_higher_is_better_effect_size_is_unchanged(self):
        values = np.random.default_rng(11).normal(0.5, 0.3, 50)
        assessment = _assess(MetricType.SHARPE_RATIO, 1.2, values)
        # Golden values recorded from the pre-change implementation.
        assert assessment.effect_size == 2.888028060619541
        assert assessment.p_value == 0.0196078431372549

    def test_lower_drawdown_than_the_null_is_a_positive_effect(self):
        values = np.random.default_rng(3).normal(0.30, 0.05, 50)
        better = _assess(MetricType.MAX_DRAWDOWN, 0.10, values)
        worse = _assess(MetricType.MAX_DRAWDOWN, 0.50, values)
        assert better.effect_size > 0.0
        assert worse.effect_size < 0.0
        assert better.p_value < worse.p_value
        assert better.effect_size == pytest.approx((np.nanmean(values) - 0.10) / np.nanstd(values))


class TestDecompositionForLowerIsBetter:
    @staticmethod
    def _inputs():
        rng = np.random.default_rng(11)
        rng.normal(0.5, 0.3, 50)  # keep the stream aligned with the golden capture
        idx = pd.date_range("2022-01-01", periods=60, freq="D")
        closes = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 60)))
        frame = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1}, index=idx)
        ohlc = create_ohlc_data(frame, "T", "1d", log_space=False)
        original = pd.Series(rng.choice([-1, 0, 1], 60), index=idx)
        replicates = [pd.Series(rng.choice([-1, 0, 1], 60), index=idx) for _ in range(5)]
        return ohlc, original, replicates, rng.normal(0.1, 0.05, 5)

    def test_higher_is_better_decomposition_is_unchanged(self):
        ohlc, original, replicates, values = self._inputs()
        result = _compute_m5_decomposition(
            ohlc, PermutationLayerConfig(metric=MetricType.TOTAL_RETURN), 0.3, original, values, replicates, False
        )
        # Golden values recorded from the pre-change implementation.
        assert result.trend == -0.014391016856493513
        assert result.training_bias == 0.09288921559861134
        assert result.skill == 0.22150180125788216

    def test_lower_is_better_decomposition_is_not_computed(self):
        ohlc, original, replicates, values = self._inputs()
        result = _compute_m5_decomposition(
            ohlc, PermutationLayerConfig(metric=MetricType.MAX_DRAWDOWN), 0.3, original, values, replicates, False
        )
        assert np.isnan(result.trend) and np.isnan(result.training_bias) and np.isnan(result.skill)
        assert result.definition.startswith("Not computed")
        assert "lower-is-better" in result.definition
