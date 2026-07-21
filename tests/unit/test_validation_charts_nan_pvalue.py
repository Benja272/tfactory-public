"""
Tests for ValidationCharts NaN p_value guards (NOT_VALIDATABLE permutation results).

Covers:
- create_statistical_significance_suite: a NaN p_value must never fabricate a
  confidence-interval row via max(0, nan - 0.01) (nan > 0 is False in Python,
  so max() silently returns 0) — the P-value CI row is skipped, not faked.
- _add_performance_metrics_bars / _add_statistical_significance_scatter: a NaN
  p_value on a ValidationLayerDetail must not crash the chart build.

Strict TDD: written before the chart fix (validation_charts.py ~758-760, ~186, ~283-285).
"""

import numpy as np

from src.core.result_types.tester_results import PermutationResults, ValidationLayerDetail
from src.visualization.charts.validation_charts import ValidationCharts


def _make_permutation_results(*, p_value: float, test_statistic: float = 1.2, effect_size: float = 0.0):
    return PermutationResults(
        test_statistic=test_statistic,
        p_value=p_value,
        confidence_interval=(float("nan"), float("nan")),
        effect_size=effect_size,
        is_significant=False,
        n_samples=500,
        method="in_sample_overfitting_test_full_shuffle",
        recommendation="NOT_VALIDATABLE",
    )


class TestConfidenceIntervalNanPValueGuard:
    def test_nan_p_value_does_not_fabricate_zero_ci_row(self):
        results = _make_permutation_results(p_value=float("nan"))
        fig = ValidationCharts.create_statistical_significance_suite(results)

        scatter_traces = [t for t in fig.data if t.type == "scatter" and t.name == "Point Estimates"]
        assert len(scatter_traces) == 1
        metrics_plotted = list(scatter_traces[0].y)
        # The P-value row must be omitted entirely, not plotted with a fabricated
        # CI_Lower=0 (from max(0, nan - 0.01) silently returning 0).
        assert "P-value" not in metrics_plotted

    def test_nan_p_value_chart_does_not_raise(self):
        results = _make_permutation_results(p_value=float("nan"))
        fig = ValidationCharts.create_statistical_significance_suite(results)
        html = fig.to_html(include_plotlyjs=False, full_html=False)
        assert len(html) > 0

    def test_finite_p_value_still_includes_ci_row(self):
        results = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.72,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
        )
        fig = ValidationCharts.create_statistical_significance_suite(results)
        scatter_traces = [t for t in fig.data if t.type == "scatter" and t.name == "Point Estimates"]
        metrics_plotted = list(scatter_traces[0].y)
        assert "P-value" in metrics_plotted


class TestFabricatedPanelsGatedOnNanPValue:
    """A NaN p_value with a FINITE test_statistic and effect_size (the real
    NOT_VALIDATABLE shape — degenerate null, not a -inf baseline) must not
    fabricate the P-value Distribution histogram, Effect Size gauge, or
    Statistical Power bar. Only the bottom-right CI panel used to gate on
    NaN p_value; the other three panels gated solely on stat_finite/
    effect_computable, which are both True here, so they rendered fake data
    (np.random.beta synthetic histogram, a real-looking Cohen's d gauge, and
    a fake 99% power bar) built from a p_value that carries no information.
    """

    def _make_finite_stat_nan_pvalue_results(self):
        return PermutationResults(
            test_statistic=1.2,
            p_value=float("nan"),
            confidence_interval=(0.1, 0.9),
            effect_size=2.3,
            is_significant=False,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
            recommendation="NOT_VALIDATABLE",
        )

    def test_no_pvalue_histogram_fabricated(self):
        results = self._make_finite_stat_nan_pvalue_results()
        fig = ValidationCharts.create_statistical_significance_suite(results)
        histogram_traces = [t for t in fig.data if t.type == "histogram"]
        assert histogram_traces == []

    def test_no_effect_size_gauge_fabricated(self):
        results = self._make_finite_stat_nan_pvalue_results()
        fig = ValidationCharts.create_statistical_significance_suite(results)
        indicator_traces = [t for t in fig.data if t.type == "indicator"]
        assert indicator_traces == []

    def test_no_statistical_power_bar_fabricated(self):
        results = self._make_finite_stat_nan_pvalue_results()
        fig = ValidationCharts.create_statistical_significance_suite(results)
        bar_traces = [t for t in fig.data if t.type == "bar"]
        assert bar_traces == []

    def test_chart_still_renders_without_raising(self):
        results = self._make_finite_stat_nan_pvalue_results()
        fig = ValidationCharts.create_statistical_significance_suite(results)
        html = fig.to_html(include_plotlyjs=False, full_html=False)
        assert len(html) > 0

    def test_finite_p_value_still_renders_real_panels(self):
        """Regression: a real, finite p_value must still produce the histogram,
        gauge, and bar panels."""
        results = PermutationResults(
            test_statistic=1.45,
            p_value=0.02,
            confidence_interval=(-0.5, 1.2),
            effect_size=0.72,
            is_significant=True,
            n_samples=500,
            method="in_sample_overfitting_test_full_shuffle",
        )
        fig = ValidationCharts.create_statistical_significance_suite(results)
        assert any(t.type == "histogram" for t in fig.data)
        assert any(t.type == "indicator" for t in fig.data)
        assert any(t.type == "bar" for t in fig.data)


class TestFailureAnalysisDashboardNanPValue:
    def test_nan_p_value_layer_detail_does_not_crash_performance_bars(self):
        layer_details = {
            "layer_2_permutation": ValidationLayerDetail(
                status="NOT_VALIDATABLE",
                description="Statistical significance of strategy performance",
                passed=False,
                p_value=float("nan"),
                is_significant=False,
            ),
        }
        config = ValidationCharts.DEFAULT_CONFIG
        from plotly.subplots import make_subplots

        fig = make_subplots(rows=1, cols=1)
        # Must not raise when building the horizontal bar chart from a NaN p_value.
        ValidationCharts._add_performance_metrics_bars(fig, layer_details, config, row=1, col=1)
        assert len(fig.data) == 1

    def test_nan_p_value_falls_through_to_default_bar_score(self):
        """A NaN p_value must not produce a NaN bar height — it should fall
        through to the final else branch (0.5 passed / 0.1 failed)."""
        layer_details = {
            "layer_2_permutation": ValidationLayerDetail(
                status="NOT_VALIDATABLE",
                description="Statistical significance of strategy performance",
                passed=False,
                p_value=float("nan"),
                is_significant=False,
            ),
        }
        config = ValidationCharts.DEFAULT_CONFIG
        from plotly.subplots import make_subplots

        fig = make_subplots(rows=1, cols=1)
        ValidationCharts._add_performance_metrics_bars(fig, layer_details, config, row=1, col=1)
        bar_values = list(fig.data[0].x)
        assert len(bar_values) == 1
        assert np.isfinite(bar_values[0])
        assert bar_values[0] == 0.1  # not-passed default score

    def test_nan_p_value_layer_detail_does_not_crash_scatter(self):
        layer_details = {
            "layer_2_permutation": ValidationLayerDetail(
                status="NOT_VALIDATABLE",
                description="Statistical significance of strategy performance",
                passed=False,
                p_value=float("nan"),
                is_significant=False,
            ),
        }
        config = ValidationCharts.DEFAULT_CONFIG
        from plotly.subplots import make_subplots

        fig = make_subplots(rows=1, cols=1)
        # Must not raise; a NaN p_value should simply be excluded from the scatter.
        ValidationCharts._add_statistical_significance_scatter(fig, layer_details, config, row=1, col=1)

    def test_nan_p_value_excluded_from_scatter_traces(self):
        layer_details = {
            "layer_2_permutation": ValidationLayerDetail(
                status="NOT_VALIDATABLE",
                description="Statistical significance of strategy performance",
                passed=False,
                p_value=float("nan"),
                is_significant=False,
            ),
        }
        config = ValidationCharts.DEFAULT_CONFIG
        from plotly.subplots import make_subplots

        fig = make_subplots(rows=1, cols=1)
        ValidationCharts._add_statistical_significance_scatter(fig, layer_details, config, row=1, col=1)
        # No scatter trace should be added since the only layer's p_value is NaN.
        assert len(fig.data) == 0
