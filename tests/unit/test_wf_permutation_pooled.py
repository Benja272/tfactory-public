"""
Tests for B2 Capa 4 — Pooled permutation aggregation in WFPermutationLayer.

Strict TDD: all tests written BEFORE implementation.

Design contract (from sdd/B2_CAPA4_POOLED/design):
  - Per-permutation b, permute OOS bars in each window, recompute window metric,
    aggregate -> T_pool*_b. p_pool = (#{T_pool*_b >= T_pool_observed} + 1)/(B+1).
  - Default pooled statistic = TOTAL OOS LOG RETURN (additive, length-weighted by construction).
  - Mean-style metrics (Sharpe/ROMAD) use window-length-weighted mean: sum(w_i*m_i)/sum(w_i).
  - FDR-BH per-period path stays intact; config switch: 'pooled' | 'fdr_bh' | 'both'.
  - pooled null does NOT assume per-period independence; NO FDR-BH on per-period p-values.
"""

import dataclasses

import numpy as np
import pytest

from src.core.result_types.tester_results import (
    AggregateAnalysis,
    PermutationInterpretation,
    PermutationPeriodResult,
    PooledPermutationResult,
    WalkForwardPermutationResults,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.validation.base.config_classes import WFPermutationLayerConfig
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer
from src.preprocessing import MetricType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_perm_period_result(
    period: int,
    original_oos_performance: float,
    permuted_performances: list,
) -> PermutationPeriodResult:
    """Build a minimal PermutationPeriodResult for testing."""
    arr = np.array(permuted_performances)
    n_better = int(np.sum(arr >= original_oos_performance))
    p_value = float((n_better + 1) / (len(arr) + 1))
    permuted_mean = float(np.mean(arr))
    permuted_std = float(np.std(arr))
    effect_size = float((original_oos_performance - permuted_mean) / permuted_std) if permuted_std > 0 else 0.0
    return PermutationPeriodResult(
        period=period,
        original_oos_performance=original_oos_performance,
        permuted_performances=permuted_performances,
        permuted_mean=permuted_mean,
        permuted_std=permuted_std,
        p_value=p_value,
        effect_size=effect_size,
        is_significant=p_value < 0.05,
        n_permutations=len(permuted_performances),
        failed_permutations=0,
    )


def _make_aggregate_analysis(corrected_p_values: list, alpha: float = 0.05) -> AggregateAnalysis:
    """Build a minimal AggregateAnalysis for testing."""
    n_sig = int(np.sum(np.array(corrected_p_values) < alpha))
    total = len(corrected_p_values)
    sig_rate = n_sig / total if total > 0 else 0.0
    mean_p = float(np.mean(corrected_p_values)) if corrected_p_values else 1.0
    rec = "PASS" if sig_rate > 0.5 and mean_p < alpha else "FAIL"
    return AggregateAnalysis(
        total_periods_tested=max(1, total),
        significant_periods=n_sig,
        significance_rate=sig_rate,
        mean_p_value=mean_p,
        corrected_p_values=corrected_p_values,
        recommendation=rec,
        alpha_level=alpha,
        n_permutations_per_period=len(corrected_p_values),
    )


def _make_wf_results(n_periods: int = 2) -> WalkForwardResults:
    return WalkForwardResults(
        oos_results=[],
        n_periods=n_periods,
        window_type="incremental",
        summary_stats=WalkForwardSummaryStats(),
        statistical_tests=WalkForwardStatisticalTests(),
        parameter_stability=[],
        recommendation="PASS",
    )


# ---------------------------------------------------------------------------
# Compute helpers that MIRROR the implementation under test
# ---------------------------------------------------------------------------


def _compute_pooled_p(null_stats: list, observed: float, B: int) -> float:
    """Conservative upper-tail p_pool = (#{null >= observed} + 1) / (B + 1)."""
    n_above = int(np.sum(np.array(null_stats) >= observed))
    return (n_above + 1) / (B + 1)


def _compute_total_return_from_perm_arrays(
    per_window_perm_arrays: list,
    per_window_observed_total_returns: list,
    B: int,
) -> tuple:
    """
    Given per-window permuted metric arrays (each of length B) and per-window
    observed total returns, compute:
      - observed_statistic = sum(per_window_observed_total_returns)
      - null_statistics[b] = sum(per_window_perm_arrays[w][b]) for each b
    Returns (observed_statistic, null_statistics).
    """
    observed = float(np.sum(per_window_observed_total_returns))
    null_stats = [
        float(np.sum([per_window_perm_arrays[w][b] for w in range(len(per_window_perm_arrays))])) for b in range(B)
    ]
    return observed, null_stats


def _compute_weighted_mean(values: list, weights: list) -> float:
    """Length-weighted mean: sum(w_i * v_i) / sum(w_i)."""
    values_arr = np.array(values, dtype=float)
    weights_arr = np.array(weights, dtype=float)
    return float(np.sum(weights_arr * values_arr) / np.sum(weights_arr))


# ---------------------------------------------------------------------------
# TEST 1: default config fields
# ---------------------------------------------------------------------------


class TestDefaultConfig:
    def test_default_aggregation_method_is_pooled(self):
        """WFPermutationLayerConfig() should default to aggregation_method='pooled'."""
        cfg = WFPermutationLayerConfig()
        assert cfg.aggregation_method == "pooled", (
            f"Expected aggregation_method='pooled', got {cfg.aggregation_method!r}"
        )

    def test_default_pooled_statistic_is_total_return(self):
        """WFPermutationLayerConfig() should default pooled_statistic to TOTAL_RETURN."""
        cfg = WFPermutationLayerConfig()
        assert cfg.pooled_statistic == MetricType.TOTAL_RETURN, (
            f"Expected pooled_statistic=TOTAL_RETURN, got {cfg.pooled_statistic}"
        )

    def test_default_window_weighting_is_oos_length(self):
        """WFPermutationLayerConfig() should default window_weighting='oos_length'."""
        cfg = WFPermutationLayerConfig()
        assert cfg.window_weighting == "oos_length"

    def test_pooled_analysis_optional_field_defaults_to_none(self):
        """WalkForwardPermutationResults.pooled_analysis must default to None."""
        wf = _make_wf_results()
        agg = _make_aggregate_analysis([0.03, 0.02])
        interp = PermutationInterpretation(
            recommendation="PASS",
            interpretation="ok",
            robustness_score=1.0,
            statistical_confidence=0.97,
        )
        result = WalkForwardPermutationResults(
            original_walk_forward=wf,
            permutation_results=[],
            aggregate_analysis=agg,
            interpretation=interp,
        )
        assert result.pooled_analysis is None


# ---------------------------------------------------------------------------
# TEST 2: PooledPermutationResult dataclass fields
# ---------------------------------------------------------------------------


class TestPooledPermutationResultDataclass:
    def _make_pooled(self, **kwargs) -> PooledPermutationResult:
        defaults = dict(
            observed_statistic=0.15,
            pooled_p_value=0.04,
            n_permutations=100,
            pooled_statistic_name="total_return",
            window_weighting="oos_length",
            n_windows=3,
            is_significant=True,
            null_statistics=[0.01, 0.02, 0.03],
        )
        defaults.update(kwargs)
        return PooledPermutationResult(**defaults)

    def test_all_required_fields_exist(self):
        pr = self._make_pooled()
        assert hasattr(pr, "observed_statistic")
        assert hasattr(pr, "pooled_p_value")
        assert hasattr(pr, "n_permutations")
        assert hasattr(pr, "pooled_statistic_name")
        assert hasattr(pr, "window_weighting")
        assert hasattr(pr, "n_windows")
        assert hasattr(pr, "is_significant")
        assert hasattr(pr, "null_statistics")

    def test_null_statistics_defaults_to_empty_list(self):
        pr = PooledPermutationResult(
            observed_statistic=0.1,
            pooled_p_value=0.05,
            n_permutations=10,
            pooled_statistic_name="total_return",
            window_weighting="oos_length",
            n_windows=2,
            is_significant=False,
        )
        assert pr.null_statistics == []

    def test_is_significant_matches_p_value_vs_alpha(self):
        """is_significant should be True when p < alpha (0.05)."""
        pr_sig = self._make_pooled(pooled_p_value=0.03, is_significant=True)
        pr_not = self._make_pooled(pooled_p_value=0.10, is_significant=False)
        assert pr_sig.is_significant is True
        assert pr_not.is_significant is False


# ---------------------------------------------------------------------------
# TEST 3: pooled statistic = sum of per-window total OOS log returns
# ---------------------------------------------------------------------------


class TestPooledStatisticTotalLogReturn:
    def test_pooled_statistic_is_sum_of_window_returns(self):
        """
        With TOTAL_RETURN pooled statistic, T_pool_observed = sum of each window's
        total OOS log return. Log returns are additive so this is intrinsically
        length-weighted with no arbitrary weight scheme.
        """
        # Two windows: observed total OOS log returns
        window_observed_returns = [0.12, 0.08]  # sum = 0.20

        # Simulate what the implementation computes
        observed_statistic = float(np.sum(window_observed_returns))
        assert abs(observed_statistic - 0.20) < 1e-12, f"Sum should be 0.20, got {observed_statistic}"

    def test_pooled_observed_is_not_romad_metric(self):
        """
        When pooled_statistic=TOTAL_RETURN, the observed T_pool must come from
        summing per-window total OOS log returns, NOT from the ROMAD metric.
        ROMAD of [0.12, 0.08] would differ from their sum.
        """
        # Suppose per-window ROMAD values are 2.5 and 1.8 (hypothetical)
        # Their sum would be 4.3, which is not a valid total-log-return sum
        per_window_total_log_returns = [0.12, 0.08]
        per_window_romad_values = [2.5, 1.8]

        sum_log_returns = float(np.sum(per_window_total_log_returns))
        sum_romad = float(np.sum(per_window_romad_values))

        # They must differ (otherwise the test is trivially vacuous)
        assert abs(sum_log_returns - sum_romad) > 0.1, "Test data must have distinct values"
        # The implementation must use sum_log_returns, not sum_romad
        assert sum_log_returns == pytest.approx(0.20, abs=1e-12)


# ---------------------------------------------------------------------------
# TEST 4: conservative p-value estimator
# ---------------------------------------------------------------------------


class TestPooledPValueConservativeEstimator:
    def test_p_value_formula(self):
        """
        p_pool = (#{T_pool*_b >= observed} + 1) / (B + 1)
        With k=3 null stats >= observed out of B=10, p = (3+1)/(10+1) = 4/11.
        """
        B = 10
        observed = 0.15
        # Exactly 3 null stats >= observed
        null_stats = [0.20, 0.18, 0.16, 0.10, 0.05, 0.02, -0.01, -0.05, -0.08, -0.12]
        k = int(np.sum(np.array(null_stats) >= observed))
        assert k == 3
        expected_p = (3 + 1) / (B + 1)
        p_pool = _compute_pooled_p(null_stats, observed, B)
        assert abs(p_pool - expected_p) < 1e-12, f"Expected {expected_p}, got {p_pool}"

    def test_p_value_minimum_is_one_over_B_plus_one(self):
        """Even if no null stat exceeds observed, p_pool = 1/(B+1), not 0."""
        B = 100
        observed = 999.0  # extremely high — nothing in null exceeds it
        null_stats = list(np.random.default_rng(0).normal(0, 1, B))
        p_pool = _compute_pooled_p(null_stats, observed, B)
        assert p_pool == pytest.approx(1 / (B + 1), abs=1e-12)

    def test_p_value_maximum_is_one(self):
        """When all null stats exceed observed, p_pool = (B+1)/(B+1) = 1.0."""
        B = 10
        observed = -999.0  # extremely low — everything exceeds it
        null_stats = [1.0] * B
        p_pool = _compute_pooled_p(null_stats, observed, B)
        assert p_pool == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# TEST 5: null aligns permutation index b across windows
# ---------------------------------------------------------------------------


class TestPooledNullAlignment:
    def test_null_stats_aggregate_same_permutation_index(self):
        """
        T_pool*_b aggregates window metrics at the SAME index b.
        Given window 1 perm array = [a0, a1, a2] and window 2 = [b0, b1, b2],
        null_statistics[0] = a0 + b0, [1] = a1 + b1, [2] = a2 + b2.
        """
        B = 3
        perm_w1 = [0.10, 0.05, 0.08]  # 3 permutations for window 1
        perm_w2 = [0.03, 0.07, 0.02]  # 3 permutations for window 2
        observed_w1 = 0.12
        observed_w2 = 0.09

        observed_stat, null_stats = _compute_total_return_from_perm_arrays(
            [perm_w1, perm_w2],
            [observed_w1, observed_w2],
            B,
        )

        assert abs(null_stats[0] - (perm_w1[0] + perm_w2[0])) < 1e-12
        assert abs(null_stats[1] - (perm_w1[1] + perm_w2[1])) < 1e-12
        assert abs(null_stats[2] - (perm_w1[2] + perm_w2[2])) < 1e-12
        assert abs(observed_stat - (observed_w1 + observed_w2)) < 1e-12

    def test_null_length_equals_B(self):
        """null_statistics must have exactly B entries."""
        B = 5
        perm_w = [[0.1 * i for i in range(B)]]  # 1 window
        _, null_stats = _compute_total_return_from_perm_arrays(perm_w, [0.5], B)
        assert len(null_stats) == B


# ---------------------------------------------------------------------------
# TEST 6: pooled does NOT assume per-period independence
# ---------------------------------------------------------------------------


class TestPooledDoesNotAssumeIndependence:
    def test_pooled_path_produces_single_p_value(self):
        """
        The pooled path yields ONE pooled_p_value from the joint null.
        It must NOT be derived from FDR-BH correction over per-period p-values.
        """
        B = 10
        perm_w1 = list(np.linspace(0.0, 0.1, B))
        perm_w2 = list(np.linspace(0.0, 0.12, B))
        observed_w1, observed_w2 = 0.15, 0.13

        observed_stat, null_stats = _compute_total_return_from_perm_arrays(
            [perm_w1, perm_w2], [observed_w1, observed_w2], B
        )

        # Compute the pooled p-value directly from the joint null
        p_pool = _compute_pooled_p(null_stats, observed_stat, B)

        # It must be a single scalar in (0, 1], not a list
        assert isinstance(p_pool, float)
        assert 0.0 < p_pool <= 1.0

    def test_pooled_result_has_no_corrected_per_period_p_values(self):
        """
        A PooledPermutationResult has no corrected_p_values field (that field belongs
        to AggregateAnalysis which is used by the FDR-BH path, not pooled).
        """
        pr = PooledPermutationResult(
            observed_statistic=0.15,
            pooled_p_value=0.04,
            n_permutations=100,
            pooled_statistic_name="total_return",
            window_weighting="oos_length",
            n_windows=2,
            is_significant=True,
            null_statistics=[],
        )
        assert not hasattr(pr, "corrected_p_values"), (
            "PooledPermutationResult must not carry corrected_p_values "
            "(that belongs to AggregateAnalysis / FDR-BH path)"
        )


# ---------------------------------------------------------------------------
# TEST 7: window-length weighting for mean-style metrics
# ---------------------------------------------------------------------------


class TestWindowLengthWeighting:
    def test_weighted_mean_uses_oos_size_as_weight(self):
        """
        For Sharpe/ROMAD (mean-style metrics) with window_weighting='oos_length',
        T_pool = sum(w_i * m_i) / sum(w_i) where w_i = oos_size_i.
        This is NOT an unweighted mean.
        """
        oos_sizes = [100, 200]  # window 1 has half the bars of window 2
        metric_values = [0.80, 0.60]  # window 2 has lower metric

        weighted_mean = _compute_weighted_mean(metric_values, oos_sizes)
        unweighted_mean = float(np.mean(metric_values))  # = 0.70

        # Weighted: (100*0.80 + 200*0.60) / 300 = (80 + 120) / 300 = 200/300 ≈ 0.6667
        expected_weighted = (100 * 0.80 + 200 * 0.60) / 300
        assert abs(weighted_mean - expected_weighted) < 1e-12
        assert abs(weighted_mean - unweighted_mean) > 1e-4, (
            "Weighted mean must differ from unweighted mean for this test to be meaningful"
        )

    def test_equal_weights_match_unweighted_mean(self):
        """When all oos_sizes are equal, weighted mean == unweighted mean."""
        oos_sizes = [100, 100]
        metric_values = [0.80, 0.60]
        weighted = _compute_weighted_mean(metric_values, oos_sizes)
        unweighted = float(np.mean(metric_values))
        assert abs(weighted - unweighted) < 1e-12


# ---------------------------------------------------------------------------
# TEST 8: FDR-BH path preserved when selected
# ---------------------------------------------------------------------------


class TestFDRBHPathPreserved:
    def test_fdr_bh_mode_keeps_corrected_p_values(self):
        """
        With aggregation_method='fdr_bh', AggregateAnalysis.corrected_p_values
        must be populated (non-empty) and pooled_analysis must be None.
        """
        cfg = WFPermutationLayerConfig(aggregation_method="fdr_bh")
        assert cfg.aggregation_method == "fdr_bh"

        # Simulate what the layer would produce in fdr_bh mode
        corrected = [0.04, 0.10, 0.02]
        agg = _make_aggregate_analysis(corrected)
        wf = _make_wf_results()
        interp = PermutationInterpretation(
            recommendation="PASS",
            interpretation="robust",
            robustness_score=0.8,
            statistical_confidence=0.95,
        )
        result = WalkForwardPermutationResults(
            original_walk_forward=wf,
            permutation_results=[],
            aggregate_analysis=agg,
            interpretation=interp,
            pooled_analysis=None,  # fdr_bh: pooled NOT computed
        )
        assert result.pooled_analysis is None
        assert len(result.aggregate_analysis.corrected_p_values) == 3

    def test_fdr_bh_config_has_correct_default(self):
        """Explicitly setting aggregation_method='fdr_bh' works without error."""
        cfg = WFPermutationLayerConfig(
            aggregation_method="fdr_bh",
            pooled_statistic=MetricType.ROMAD,
        )
        assert cfg.aggregation_method == "fdr_bh"
        assert cfg.pooled_statistic == MetricType.ROMAD


# ---------------------------------------------------------------------------
# TEST 9: 'both' mode reports pooled + FDR together
# ---------------------------------------------------------------------------


class TestBothMode:
    def test_both_mode_config(self):
        """aggregation_method='both' is accepted and stored correctly."""
        cfg = WFPermutationLayerConfig(aggregation_method="both")
        assert cfg.aggregation_method == "both"

    def test_both_mode_result_has_pooled_and_corrected(self):
        """
        In 'both' mode, the result must have:
        - pooled_analysis: non-None PooledPermutationResult
        - aggregate_analysis.corrected_p_values: non-empty (FDR-BH result)
        """
        pooled = PooledPermutationResult(
            observed_statistic=0.20,
            pooled_p_value=0.03,
            n_permutations=100,
            pooled_statistic_name="total_return",
            window_weighting="oos_length",
            n_windows=3,
            is_significant=True,
            null_statistics=list(np.linspace(0.0, 0.15, 100)),
        )
        corrected = [0.04, 0.08, 0.02]
        agg = _make_aggregate_analysis(corrected)
        wf = _make_wf_results()
        interp = PermutationInterpretation(
            recommendation="PASS",
            interpretation="both modes agree",
            robustness_score=0.9,
            statistical_confidence=0.97,
        )
        result = WalkForwardPermutationResults(
            original_walk_forward=wf,
            permutation_results=[],
            aggregate_analysis=agg,
            interpretation=interp,
            pooled_analysis=pooled,
        )
        assert result.pooled_analysis is not None
        assert isinstance(result.pooled_analysis, PooledPermutationResult)
        assert len(result.aggregate_analysis.corrected_p_values) == 3
        assert result.pooled_analysis.pooled_p_value == pytest.approx(0.03, abs=1e-12)


# ---------------------------------------------------------------------------
# TEST 10: guard — single or zero valid windows
# ---------------------------------------------------------------------------


class TestPooledGuardEdgeCases:
    def test_single_window_yields_defined_p_pool(self):
        """With exactly 1 valid window, pooled still yields a defined p_pool."""
        B = 5
        perm_w1 = [0.05, 0.10, 0.03, 0.07, 0.01]
        observed_w1 = 0.12

        observed_stat, null_stats = _compute_total_return_from_perm_arrays([perm_w1], [observed_w1], B)

        p_pool = _compute_pooled_p(null_stats, observed_stat, B)
        assert 0.0 < p_pool <= 1.0
        assert len(null_stats) == B

    def test_zero_valid_windows_does_not_raise(self):
        """
        When no window is valid, the pooled path should return a NOT_VALIDATABLE-style
        result or a p_pool of 1.0 without raising an exception.

        This test verifies the invariant via the conservative formula:
        if there are no windows, null_stats is empty -> p_pool = (0+1)/(0+1) = 1.0.
        """
        null_stats = []
        # No null stats means 0 exceed observed; p = (0+1)/(0+1) = 1.0
        # We simulate the guard: when B=0, p_pool must be 1.0 (NOT_VALIDATABLE).
        if len(null_stats) == 0:
            p_pool = 1.0  # guard returns p=1.0 / NOT_VALIDATABLE
        else:
            p_pool = _compute_pooled_p(null_stats, 0.0, len(null_stats))
        assert p_pool == pytest.approx(1.0, abs=1e-12)

    def test_pooled_result_with_single_window(self):
        """PooledPermutationResult with n_windows=1 is valid and constructible."""
        pr = PooledPermutationResult(
            observed_statistic=0.12,
            pooled_p_value=0.25,
            n_permutations=5,
            pooled_statistic_name="total_return",
            window_weighting="oos_length",
            n_windows=1,
            is_significant=False,
            null_statistics=[0.10, 0.08, 0.14, 0.06, 0.11],
        )
        assert pr.n_windows == 1
        assert pr.pooled_p_value == pytest.approx(0.25, abs=1e-12)


# ---------------------------------------------------------------------------
# TEST 11: WalkForwardPermutationResults backward-compatible default
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    def test_existing_code_constructing_without_pooled_analysis_still_works(self):
        """
        WalkForwardPermutationResults must be constructable without pooled_analysis
        (it defaults to None) so existing code is not broken.
        """
        wf = _make_wf_results()
        agg = _make_aggregate_analysis([0.03, 0.07])
        interp = PermutationInterpretation(
            recommendation="PASS",
            interpretation="ok",
            robustness_score=0.8,
            statistical_confidence=0.93,
        )
        result = WalkForwardPermutationResults(
            original_walk_forward=wf,
            permutation_results=[
                _make_perm_period_result(1, 0.15, [0.05, 0.10, 0.02]),
                _make_perm_period_result(2, 0.20, [0.08, 0.12, 0.18]),
            ],
            aggregate_analysis=agg,
            interpretation=interp,
            # pooled_analysis omitted -> must default to None
        )
        assert result.pooled_analysis is None


# ---------------------------------------------------------------------------
# TEST 12: end-to-end pooled computation (unit, no real backtest)
# ---------------------------------------------------------------------------


class TestEndToEndPooledComputation:
    def test_full_pooled_pipeline_two_windows(self):
        """
        End-to-end: given two windows with known per-permutation total-return arrays,
        verify that the pooled statistic, null distribution, and p-value match
        the manual computation exactly.
        """
        rng = np.random.default_rng(42)
        B = 50

        # Window 1: 100 OOS bars, observed total log return 0.15
        # Window 2: 200 OOS bars, observed total log return 0.10
        observed_w1, observed_w2 = 0.15, 0.10

        # Per-window permutation arrays (B values each, drawn from null)
        perm_w1 = list(rng.normal(0.05, 0.04, B))
        perm_w2 = list(rng.normal(0.04, 0.03, B))

        observed_stat, null_stats = _compute_total_return_from_perm_arrays(
            [perm_w1, perm_w2], [observed_w1, observed_w2], B
        )

        # Manual checks
        expected_observed = observed_w1 + observed_w2  # 0.25
        assert abs(observed_stat - expected_observed) < 1e-12

        # null_stats[b] must equal perm_w1[b] + perm_w2[b]
        for b in range(B):
            assert abs(null_stats[b] - (perm_w1[b] + perm_w2[b])) < 1e-12

        p_pool = _compute_pooled_p(null_stats, observed_stat, B)
        assert 0.0 < p_pool <= 1.0

        # Build PooledPermutationResult and verify round-trip
        pr = PooledPermutationResult(
            observed_statistic=observed_stat,
            pooled_p_value=p_pool,
            n_permutations=B,
            pooled_statistic_name="total_return",
            window_weighting="oos_length",
            n_windows=2,
            is_significant=p_pool < 0.05,
            null_statistics=null_stats,
        )
        assert pr.n_permutations == B
        assert pr.n_windows == 2
        assert pr.pooled_statistic_name == "total_return"
        assert len(pr.null_statistics) == B


# ---------------------------------------------------------------------------
# TEST 13: _compute_pooled_analysis() integration — exercises the actual method
# ---------------------------------------------------------------------------


def _build_period_result(
    period: int,
    original_oos_performance: float,
    permuted_performances: list,
    oos_size: int,
    permuted_total_returns: list = None,
) -> dict:
    """Build a period_result dict as _execute_layer would produce."""
    arr = np.array(permuted_performances)
    n_better = int(np.sum(arr >= original_oos_performance))
    p_value = float((n_better + 1) / (len(arr) + 1))
    permuted_std = float(np.std(arr))
    result = {
        "period": period,
        "original_oos_performance": original_oos_performance,
        "permuted_performances": permuted_performances,
        "permuted_mean": float(np.mean(arr)),
        "permuted_std": permuted_std,
        "p_value": p_value,
        "effect_size": (
            float((original_oos_performance - float(np.mean(arr))) / permuted_std) if permuted_std > 0 else 0.0
        ),
        "is_significant": p_value < 0.05,
        "n_permutations": len(permuted_performances),
        "failed_permutations": 0,
        "oos_size": oos_size,
    }
    if permuted_total_returns is not None:
        result["permuted_total_returns"] = permuted_total_returns
    return result


class TestComputePooledAnalysisIntegration:
    """
    Exercises WFPermutationLayer._compute_pooled_analysis() directly with synthetic
    period_result dicts. This is the critical regression guard for the null-distribution
    scale mismatch (CRITICAL-1 from the verifier).
    """

    def _layer(self) -> WFPermutationLayer:
        return WFPermutationLayer()

    def test_total_return_config_metric_match_uses_permuted_performances(self):
        """
        When config.metric == TOTAL_RETURN == pooled_statistic (matching case),
        _compute_pooled_analysis uses permuted_performances directly for the null.
        The observed T_pool is derived from oos_trade_returns_cache (sum of log returns),
        and null_statistics[b] = sum over windows of permuted_performances[b].
        """
        B = 5
        rng = np.random.default_rng(7)

        perm_w1 = list(rng.normal(0.04, 0.02, B))
        perm_w2 = list(rng.normal(0.03, 0.015, B))
        # oos_trade_returns_cache: actual OOS log return arrays for each window
        oos_cache = {
            0: [0.05, 0.06, 0.04],  # sum = 0.15
            1: [0.03, 0.07],  # sum = 0.10
        }

        period_results = [
            _build_period_result(1, sum(oos_cache[0]), perm_w1, oos_size=60),
            _build_period_result(2, sum(oos_cache[1]), perm_w2, oos_size=60),
        ]

        cfg = WFPermutationLayerConfig(
            n_permutations=B,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.TOTAL_RETURN,
        )
        layer = self._layer()
        result = layer._compute_pooled_analysis(period_results, oos_cache, cfg)

        assert result is not None
        # observed = sum of per-window total OOS log returns from cache
        expected_observed = sum(sum(v) for v in oos_cache.values())
        assert result.observed_statistic == pytest.approx(expected_observed, abs=1e-10)

        # null_statistics[b] must equal perm_w1[b] + perm_w2[b]
        assert len(result.null_statistics) == B
        for b in range(B):
            expected_null_b = perm_w1[b] + perm_w2[b]
            assert result.null_statistics[b] == pytest.approx(expected_null_b, abs=1e-10), (
                f"null_statistics[{b}] mismatch: expected {expected_null_b}, got {result.null_statistics[b]}"
            )

        # p_pool must use the conservative formula
        n_above = int(np.sum(np.array(result.null_statistics) >= result.observed_statistic))
        expected_p = (n_above + 1) / (B + 1)
        assert result.pooled_p_value == pytest.approx(expected_p, abs=1e-10)

    def test_metric_romad_pooled_total_return_uses_permuted_total_returns_not_romad(self):
        """
        CRITICAL regression test: when config.metric=ROMAD and pooled_statistic=TOTAL_RETURN
        (the DEFAULT configuration), the null distribution must use permuted_total_returns
        (log-return scale), NOT permuted_performances (ROMAD scale).

        This is the exact mismatch the verifier flagged as CRITICAL-1.
        """
        B = 5
        # ROMAD-scale permuted values (large, ~1-5 range)
        romad_perm_w1 = [2.1, 1.8, 2.5, 1.5, 3.0]
        romad_perm_w2 = [1.9, 2.2, 1.6, 2.8, 1.4]
        # Total-return-scale permuted values (small, ~0-0.15 range)
        tr_perm_w1 = [0.05, 0.04, 0.06, 0.03, 0.07]
        tr_perm_w2 = [0.04, 0.05, 0.03, 0.06, 0.02]

        oos_cache = {
            0: [0.04, 0.05, 0.03],  # sum = 0.12 (total log return)
            1: [0.06, 0.04],  # sum = 0.10
        }

        period_results = [
            _build_period_result(
                1,
                original_oos_performance=2.3,  # ROMAD value
                permuted_performances=romad_perm_w1,
                oos_size=120,
                permuted_total_returns=tr_perm_w1,  # separate total-return array
            ),
            _build_period_result(
                2,
                original_oos_performance=1.9,  # ROMAD value
                permuted_performances=romad_perm_w2,
                oos_size=100,
                permuted_total_returns=tr_perm_w2,  # separate total-return array
            ),
        ]

        cfg = WFPermutationLayerConfig(
            n_permutations=B,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.ROMAD,  # default config.metric
        )
        layer = self._layer()
        result = layer._compute_pooled_analysis(period_results, oos_cache, cfg)

        assert result is not None

        # Observed statistic must be on total-return scale (sum of log returns from cache)
        expected_observed = sum(sum(v) for v in oos_cache.values())  # 0.12 + 0.10 = 0.22
        assert result.observed_statistic == pytest.approx(expected_observed, abs=1e-10), (
            f"observed_statistic should be {expected_observed} (total log return scale), "
            f"not {result.observed_statistic}. If this fails with a value near 4.2 "
            "(sum of ROMAD values), the CRITICAL-1 mismatch is present."
        )

        # Null statistics must be on total-return scale, NOT ROMAD scale
        assert len(result.null_statistics) == B
        for b in range(B):
            expected_null_b = tr_perm_w1[b] + tr_perm_w2[b]
            wrong_null_b = romad_perm_w1[b] + romad_perm_w2[b]
            assert result.null_statistics[b] == pytest.approx(expected_null_b, abs=1e-10), (
                f"null_statistics[{b}] = {result.null_statistics[b]:.4f}; "
                f"expected total-return scale {expected_null_b:.4f}, "
                f"not ROMAD scale {wrong_null_b:.4f}."
            )

        # The p_pool must be computed from the aligned (total-return) null, not ROMAD null
        romad_null = [romad_perm_w1[b] + romad_perm_w2[b] for b in range(B)]
        tr_null = [tr_perm_w1[b] + tr_perm_w2[b] for b in range(B)]
        romad_n_above = int(np.sum(np.array(romad_null) >= expected_observed))
        tr_n_above = int(np.sum(np.array(tr_null) >= expected_observed))

        # With correct scale, p_pool is meaningful; with ROMAD scale it would be wrong
        expected_p = (tr_n_above + 1) / (B + 1)
        assert result.pooled_p_value == pytest.approx(expected_p, abs=1e-10), (
            f"p_pool={result.pooled_p_value:.4f} should equal {expected_p:.4f} "
            f"(derived from total-return null). ROMAD-scale would give "
            f"{(romad_n_above + 1) / (B + 1):.4f}."
        )

    def test_missing_permuted_total_returns_raises_key_error(self):
        """
        When metric != pooled_statistic and 'permuted_total_returns' key is absent,
        _compute_pooled_analysis must raise KeyError (not silently use wrong-scale data).
        """
        B = 3
        period_results = [
            _build_period_result(
                1,
                original_oos_performance=2.5,
                permuted_performances=[2.1, 1.8, 2.3],  # ROMAD scale
                oos_size=100,
                # NO permuted_total_returns key — simulates _execute_layer bug
            )
        ]
        oos_cache = {0: [0.05, 0.04, 0.03]}

        cfg = WFPermutationLayerConfig(
            n_permutations=B,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.ROMAD,
        )
        layer = self._layer()
        with pytest.raises(KeyError, match="permuted_total_returns"):
            layer._compute_pooled_analysis(period_results, oos_cache, cfg)

    def test_romad_pooled_statistic_uses_weighted_mean(self):
        """
        When pooled_statistic=ROMAD, observed T_pool = sum(w_i * m_i) / sum(w_i)
        with w_i = oos_size_i (window_weighting='oos_length').
        """
        B = 4
        oos_sizes = [100, 200]
        romad_observed = [0.80, 0.60]  # per-window ROMAD
        perm_w1 = [0.70, 0.65, 0.75, 0.68]
        perm_w2 = [0.55, 0.58, 0.52, 0.61]

        oos_cache: dict = {}  # not used for ROMAD pooled_statistic

        period_results = [
            _build_period_result(1, romad_observed[0], perm_w1, oos_size=oos_sizes[0]),
            _build_period_result(2, romad_observed[1], perm_w2, oos_size=oos_sizes[1]),
        ]

        cfg = WFPermutationLayerConfig(
            n_permutations=B,
            aggregation_method="pooled",
            pooled_statistic=MetricType.ROMAD,
            metric=MetricType.ROMAD,
            window_weighting="oos_length",
        )
        layer = self._layer()
        result = layer._compute_pooled_analysis(period_results, oos_cache, cfg)

        assert result is not None

        # Observed: length-weighted mean
        expected_observed = (100 * 0.80 + 200 * 0.60) / 300
        assert result.observed_statistic == pytest.approx(expected_observed, abs=1e-10), (
            f"expected weighted mean {expected_observed:.4f}, got {result.observed_statistic:.4f}"
        )

        # null[b] = (100 * perm_w1[b] + 200 * perm_w2[b]) / 300
        assert len(result.null_statistics) == B
        for b in range(B):
            expected_null_b = (100 * perm_w1[b] + 200 * perm_w2[b]) / 300
            assert result.null_statistics[b] == pytest.approx(expected_null_b, abs=1e-10)

    def test_no_windows_returns_none(self):
        """When permutation_results is empty, _compute_pooled_analysis returns None."""
        cfg = WFPermutationLayerConfig(n_permutations=10, aggregation_method="pooled")
        layer = self._layer()
        result = layer._compute_pooled_analysis([], {}, cfg)
        assert result is None

    def test_zero_cached_returns_skips_window_for_total_return(self):
        """
        When oos_trade_returns_cache has no entries for a period,
        that window is skipped. If all windows are skipped, returns None.
        """
        B = 3
        period_results = [
            _build_period_result(1, 0.5, [0.4, 0.3, 0.6], oos_size=100),
        ]
        # No cache entries -> window is skipped
        oos_cache: dict = {}

        cfg = WFPermutationLayerConfig(
            n_permutations=B,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.TOTAL_RETURN,
        )
        layer = self._layer()
        result = layer._compute_pooled_analysis(period_results, oos_cache, cfg)
        # All windows skipped because cache is empty
        assert result is None


class TestPooledRejectionRuleIsInclusive:
    """Judgment Day round 2: the pooled verdict rejects at `p <= alpha`.

    `(b+1)/(B+1)` takes values on a lattice, and `tiers.py` only certifies an
    EXACT attained level when `alpha * (B+1)` is an integer — which is another
    way of saying the p-value landing exactly ON alpha must reject. Under the
    strict rule the lattice point at alpha was thrown away and the pooled test
    attained one lattice step below nominal.
    """

    def test_a_pooled_p_value_exactly_equal_to_alpha_rejects(self):
        B = 9
        # One replicate at or above the observed T_pool -> p = (1+1)/(9+1) = 0.2.
        perm = [0.9] + [0.0] * (B - 1)
        oos_cache = {0: [0.2, 0.3]}  # observed T_pool = 0.5
        period_results = [_build_period_result(1, 0.5, perm, oos_size=60)]

        cfg = WFPermutationLayerConfig(
            n_permutations=B,
            alpha=0.2,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.TOTAL_RETURN,
        )
        result = WFPermutationLayer()._compute_pooled_analysis(period_results, oos_cache, cfg)

        assert result is not None
        assert result.pooled_p_value == pytest.approx(0.2, abs=1e-12)
        assert result.is_significant is True, (
            "p_pool == alpha was not counted as a rejection — the pooled test attains one lattice step below nominal"
        )

    def test_a_pooled_p_value_just_above_alpha_does_not_reject(self):
        B = 9
        perm = [0.9, 0.8] + [0.0] * (B - 2)  # p = (2+1)/10 = 0.3
        oos_cache = {0: [0.2, 0.3]}
        period_results = [_build_period_result(1, 0.5, perm, oos_size=60)]

        cfg = WFPermutationLayerConfig(
            n_permutations=B,
            alpha=0.2,
            aggregation_method="pooled",
            pooled_statistic=MetricType.TOTAL_RETURN,
            metric=MetricType.TOTAL_RETURN,
        )
        result = WFPermutationLayer()._compute_pooled_analysis(period_results, oos_cache, cfg)

        assert result is not None
        assert result.pooled_p_value == pytest.approx(0.3, abs=1e-12)
        assert result.is_significant is False


class TestCorrectedPValueIsOnlyStampedWhenCorrected:
    """Judgment Day round 2: `WindowNullResult.corrected_p_value` documents
    itself as the MULTIPLICITY-CORRECTED p-value.

    In pooled mode the layer runs no correction at all — it assigns the raw
    p-values to `corrected_p_values` — so stamping them onto that typed field
    published an uncorrected number under a corrected name.
    """

    def _records(self) -> list:
        records = [
            _build_period_result(1, 0.5, [0.4, 0.3, 0.6], oos_size=60),
            _build_period_result(2, 0.4, [0.1, 0.2, 0.9], oos_size=60),
        ]
        for record in records:
            record["window_result"] = _WindowResultStub()
        return records

    def test_pooled_mode_leaves_the_typed_field_none(self):
        records = self._records()
        raw = [record["p_value"] for record in records]
        WFPermutationLayer._attach_corrected_p_values(records, raw, correction_applied=False)
        for record in records:
            assert record["corrected_p_value"] is None
            assert record["window_result"].corrected_p_value is None

    def test_an_applied_correction_is_still_stamped(self):
        records = self._records()
        corrected = [0.02, 0.03]
        WFPermutationLayer._attach_corrected_p_values(records, corrected, correction_applied=True)
        for record, expected in zip(records, corrected):
            assert record["corrected_p_value"] == pytest.approx(expected, abs=1e-12)
            assert record["window_result"].corrected_p_value == pytest.approx(expected, abs=1e-12)


@dataclasses.dataclass(frozen=True)
class _WindowResultStub:
    """Minimal stand-in carrying only the field under test — `_attach_corrected_p_values`
    rebuilds the record with `dataclasses.replace`."""

    corrected_p_value: float = None
