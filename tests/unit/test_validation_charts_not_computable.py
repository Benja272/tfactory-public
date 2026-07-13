"""
Tests for ValidationCharts.create_statistical_significance_suite NOT_COMPUTABLE guard.

Covers:
- test_statistic == -inf (and therefore effect_size analysis / power analysis both
  NOT_COMPUTABLE) must never raise TypeError from abs(None) / None * 100.
- The affected subplots (Effect Size gauge, Statistical Power bars) render a clear
  "not computable" annotation instead of a faked/capped number.
- The Confidence Intervals subplot must not crash when cohens_d / effect_size_ci_lower
  / effect_size_ci_upper are None.
- The finite (normal) case is unaffected — still renders the real gauge/bars.

Strict TDD: written before the chart fix (validation_charts.py:642/669/697-705).
"""

import numpy as np

from src.core.result_types.tester_results import PermutationResults
from src.visualization.charts.validation_charts import ValidationCharts


def _make_permutation_results(
    *,
    test_statistic: float = 1.45,
    effect_size: float = 0.72,
    p_value: float = 0.02,
    ci_lower: float = -0.5,
    ci_upper: float = 1.2,
    is_significant: bool = True,
) -> PermutationResults:
    return PermutationResults(
        test_statistic=test_statistic,
        p_value=p_value,
        confidence_interval=(ci_lower, ci_upper),
        effect_size=effect_size,
        is_significant=is_significant,
        n_samples=500,
        method="in_sample_overfitting_test_full_shuffle",
    )


class TestStatisticalSignificanceSuiteNotComputable:
    def test_non_finite_statistic_does_not_raise(self):
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        # Sanity check the precondition: both analyses really are NOT_COMPUTABLE.
        assert results.get_effect_size_analysis().cohens_d is None
        assert results.get_statistical_power_analysis().estimated_power is None

        fig = ValidationCharts.create_statistical_significance_suite(results)
        assert fig is not None

    def test_non_finite_statistic_renders_not_computable_annotation(self):
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        fig = ValidationCharts.create_statistical_significance_suite(results)

        annotation_texts = [a.text for a in fig.layout.annotations if a.text]
        assert any("not computable" in text.lower() for text in annotation_texts)

    def test_non_finite_statistic_chart_serializes_to_html_without_raising(self):
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        fig = ValidationCharts.create_statistical_significance_suite(results)
        html = fig.to_html(include_plotlyjs=False, full_html=False)
        assert len(html) > 0

    def test_finite_case_still_renders_gauge_and_bars(self):
        results = _make_permutation_results()
        fig = ValidationCharts.create_statistical_significance_suite(results)

        trace_types = {trace.type for trace in fig.data}
        assert "indicator" in trace_types
        assert "bar" in trace_types

        annotation_texts = [a.text for a in fig.layout.annotations if a.text]
        assert not any("not computable" in text.lower() for text in annotation_texts)

    def test_non_finite_case_omits_gauge_and_bar_traces(self):
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        fig = ValidationCharts.create_statistical_significance_suite(results)

        trace_types = {trace.type for trace in fig.data}
        assert "indicator" not in trace_types
        assert "bar" not in trace_types


class TestConfidenceIntervalGuard:
    def test_non_finite_effect_size_excluded_from_ci_scatter(self):
        results = _make_permutation_results(test_statistic=float("-inf"), effect_size=float("-inf"))
        fig = ValidationCharts.create_statistical_significance_suite(results)

        scatter_traces = [trace for trace in fig.data if trace.type == "scatter" and trace.name == "Point Estimates"]
        assert len(scatter_traces) == 1
        metrics_plotted = list(scatter_traces[0].y)
        assert "Effect Size" not in metrics_plotted
        assert "Test Statistic" not in metrics_plotted
        assert "P-value" in metrics_plotted
        assert all(np.isfinite(v) for v in scatter_traces[0].x)

    def test_finite_case_includes_all_three_metrics_in_ci_scatter(self):
        results = _make_permutation_results()
        fig = ValidationCharts.create_statistical_significance_suite(results)

        scatter_traces = [trace for trace in fig.data if trace.type == "scatter" and trace.name == "Point Estimates"]
        assert len(scatter_traces) == 1
        metrics_plotted = list(scatter_traces[0].y)
        assert set(metrics_plotted) == {"Effect Size", "Test Statistic", "P-value"}
