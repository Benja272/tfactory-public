"""
Unit tests for BlockBootstrapAggregator — strict TDD, RED first.

Design requirements (P0_FOUNDATION):
  - BlockBootstrapAggregator.aggregate(series, ...) returns a typed BlockBootstrapAggregateResult,
    NOT a dict.
  - aggregate_statistic == np.sum(series) (additive log-return invariant).
  - method='auto' delegates to AutocorrelationDetector.recommend_method; for an AR(1)
    series it must resolve to a block-aware method ('block' or 'stationary').
  - method='stationary' uses Politis-Romano avg_block_length = max(3, 0.1*n).
  - n < 20 raises ValueError (guard from BootstrapEngine, not silently degraded).
  - Same random_state => identical confidence_interval (determinism).
"""

import dataclasses

import numpy as np
import pytest

from src.simulation.block_bootstrap_aggregator import BlockBootstrapAggregateResult, BlockBootstrapAggregator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ar1_series(n: int = 100, rho: float = 0.85, seed: int = 42) -> np.ndarray:
    """AR(1) process with strong positive autocorrelation."""
    rng = np.random.default_rng(seed)
    data = np.zeros(n)
    data[0] = rng.standard_normal()
    for i in range(1, n):
        data[i] = rho * data[i - 1] + rng.standard_normal() * 0.3
    return data


def _positive_series(n: int = 60, seed: int = 7) -> np.ndarray:
    """Mildly positive IID series (like small consistent log-return per bar)."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.001, scale=0.01, size=n)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBlockBootstrapAggregateResult:
    """Test the dataclass itself (structural)."""

    def test_is_dataclass(self):
        result = BlockBootstrapAggregateResult(
            aggregate_statistic=0.1,
            confidence_interval=(-0.05, 0.25),
            method_used="block",
            autocorrelation=0.4,
            n_observations=50,
        )
        assert dataclasses.is_dataclass(result)

    def test_default_confidence_level(self):
        result = BlockBootstrapAggregateResult(
            aggregate_statistic=0.0,
            confidence_interval=(0.0, 0.0),
            method_used="simple",
            autocorrelation=0.0,
            n_observations=30,
        )
        assert result.confidence_level == 0.95


class TestAggregatorReturnsTypedResult:
    """test_aggregator_returns_typed_result_not_dict"""

    def test_returns_dataclass_not_dict(self):
        series = _positive_series()
        agg = BlockBootstrapAggregator(n_resamples=200, random_state=0)
        result = agg.aggregate(series)

        assert isinstance(result, BlockBootstrapAggregateResult), (
            f"Expected BlockBootstrapAggregateResult, got {type(result)}"
        )
        assert not isinstance(result, dict)

    def test_all_required_fields_populated(self):
        series = _positive_series()
        agg = BlockBootstrapAggregator(n_resamples=200, random_state=0)
        result = agg.aggregate(series)

        assert isinstance(result.aggregate_statistic, float)
        lower, upper = result.confidence_interval
        assert lower <= upper, "CI lower must be <= upper"
        assert isinstance(result.method_used, str) and len(result.method_used) > 0
        assert isinstance(result.autocorrelation, float)
        assert isinstance(result.n_observations, int) and result.n_observations == len(series)


class TestAggregateStatisticIsSum:
    """test_aggregate_statistic_is_sum_of_log_returns"""

    def test_statistic_equals_np_sum(self):
        series = _positive_series(n=50)
        agg = BlockBootstrapAggregator(n_resamples=200, random_state=1)
        result = agg.aggregate(series)

        expected = float(np.sum(series))
        assert abs(result.aggregate_statistic - expected) < 1e-10, (
            f"aggregate_statistic {result.aggregate_statistic} != np.sum {expected}"
        )

    def test_ci_brackets_statistic_for_strongly_positive_series(self):
        # A series with strong positive sum should have a CI that does not exclude
        # a neighbourhood of the true sum. We merely assert lower < statistic.
        series = _positive_series(n=60)
        agg = BlockBootstrapAggregator(n_resamples=500, random_state=2)
        result = agg.aggregate(series)

        assert result.confidence_interval[0] < result.aggregate_statistic, (
            "CI lower should be below observed sum for a strongly positive series"
        )


class TestAutoMethodSelectsBlockForAutocorrelated:
    """test_method_auto_selects_block_for_autocorrelated_series"""

    def test_auto_resolves_to_block_variant(self):
        series = _ar1_series(n=100, rho=0.85)
        agg = BlockBootstrapAggregator(n_resamples=200, random_state=3, method="auto")
        result = agg.aggregate(series)

        block_methods = {"block", "stationary", "garch_bootstrap"}
        assert result.method_used in block_methods, (
            f"Expected a block-aware method for autocorrelated series, got '{result.method_used}'"
        )


class TestExplicitStationaryMethod:
    """test_explicit_stationary_method_uses_politis_romano_block_length"""

    def test_stationary_runs_on_sufficient_data(self):
        series = _positive_series(n=40)
        agg = BlockBootstrapAggregator(n_resamples=200, random_state=4, method="stationary")
        result = agg.aggregate(series)

        assert result.method_used == "stationary"
        lower, upper = result.confidence_interval
        assert np.isfinite(lower) and np.isfinite(upper), "CI bounds must be finite"

    def test_avg_block_length_formula(self):
        """Block length = max(3, 0.1*n) — exercised implicitly by stationary method running."""
        for n in [20, 50, 100]:
            series = np.random.default_rng(n).normal(0, 0.01, n)
            agg = BlockBootstrapAggregator(n_resamples=100, random_state=5, method="stationary")
            result = agg.aggregate(series)
            # No ValueError means the formula produced a valid block length
            assert result.method_used == "stationary"


class TestRaisesbelowMinSample:
    """test_raises_below_min_sample"""

    def test_series_of_19_raises_value_error(self):
        tiny = np.random.default_rng(0).normal(0, 1, 19)
        agg = BlockBootstrapAggregator(n_resamples=100, random_state=0)

        with pytest.raises(ValueError):
            agg.aggregate(tiny)

    def test_series_of_1_raises_value_error(self):
        agg = BlockBootstrapAggregator(n_resamples=100, random_state=0)
        with pytest.raises(ValueError):
            agg.aggregate(np.array([0.01]))


class TestReproducibilityWithRandomState:
    """test_reproducible_with_random_state"""

    def test_same_random_state_same_ci(self):
        series = _ar1_series(n=60)
        agg1 = BlockBootstrapAggregator(n_resamples=300, random_state=99, method="block")
        agg2 = BlockBootstrapAggregator(n_resamples=300, random_state=99, method="block")

        r1 = agg1.aggregate(series)
        r2 = agg2.aggregate(series)

        assert r1.confidence_interval == r2.confidence_interval, "Same random_state must produce identical CI"

    def test_same_random_state_same_statistic(self):
        series = _positive_series(n=50)
        agg1 = BlockBootstrapAggregator(n_resamples=300, random_state=42, method="stationary")
        agg2 = BlockBootstrapAggregator(n_resamples=300, random_state=42, method="stationary")

        r1 = agg1.aggregate(series)
        r2 = agg2.aggregate(series)

        assert r1.confidence_interval[0] == pytest.approx(r2.confidence_interval[0])
        assert r1.confidence_interval[1] == pytest.approx(r2.confidence_interval[1])
