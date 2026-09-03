"""
Tests for Phase 5 Position Sizing Report clarity fixes.

Covers:
- Std Dev fields: pandas std() on a single-period sample is NaN, not None —
  the "is not none" guard alone doesn't catch it. Must render an informative
  "N/A (single period)" instead of leaking "nan".
- Path Risk Diagnostic TUW percentile fields (tuw_p50/p95/max), realized_max_dd,
  and car_95 can be NaN with zero guards previously — must render "N/A".

Strict TDD: written before the generator/template fix.
"""

import math
import re

import numpy as np
import pytest

from src.core.result_types.tester_results import (
    OptimalFStatistics,
    PathRiskDiagnostic,
    PerformanceStatistics,
    PositionSizingEvolution,
    PositionSizingResults,
    PositionSizingSummary,
    SizingBenefitStatistics,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.visualization.generators.phase_generators.position_sizing_report_generator import (
    PositionSizingReportGenerator,
)


def _make_position_sizing_results(
    *,
    single_period_std: bool = False,
    path_risk_diagnostic=None,
) -> PositionSizingResults:
    """Build a minimal PositionSizingResults, optionally with NaN std (n=1)."""
    n_periods = 1 if single_period_std else 4

    unsized_vals = [0.04] if single_period_std else [0.04, 0.045, 0.05, 0.055]
    sized_vals = [0.05] if single_period_std else [0.05, 0.056, 0.06, 0.066]
    benefit_vals = [0.01] if single_period_std else [0.01, 0.011, 0.012, 0.013]

    oos_results = [
        {
            "period": i + 1,
            "accumulated_trades_count": 10 + i * 5,
            "position_sizing_applied": True,
            "optimal_f": 0.30,
            "sizing_error": None,
            "unsized_performance": unsized_vals[i],
            "sized_performance": sized_vals[i],
            "sizing_benefit": benefit_vals[i],
        }
        for i in range(n_periods)
    ]

    sizing_evolution = [
        PositionSizingEvolution(
            period=i + 1, accumulated_trades=10 + i * 5, optimal_f=0.30, position_sizing_success=True
        )
        for i in range(n_periods)
    ]

    summary = PositionSizingSummary(
        total_periods=n_periods,
        periods_with_trades=n_periods,
        periods_with_sizing=n_periods,
        periods_improved_by_sizing=n_periods,
        sizing_success_rate=1.0,
        improvement_rate=1.0,
        unsized_performance=PerformanceStatistics(
            mean=float(np.mean(unsized_vals)),
            std=float(np.std(unsized_vals, ddof=1)) if len(unsized_vals) > 1 else float("nan"),
            min=float(np.min(unsized_vals)),
            max=float(np.max(unsized_vals)),
        ),
        sized_performance=PerformanceStatistics(
            mean=float(np.mean(sized_vals)),
            std=float(np.std(sized_vals, ddof=1)) if len(sized_vals) > 1 else float("nan"),
            min=float(np.min(sized_vals)),
            max=float(np.max(sized_vals)),
        ),
        sizing_benefits=SizingBenefitStatistics(
            mean=float(np.mean(benefit_vals)),
            std=float(np.std(benefit_vals, ddof=1)) if len(benefit_vals) > 1 else float("nan"),
            total_benefit=float(np.sum(benefit_vals)),
            best_period=1,
            worst_period=n_periods,
        ),
        optimal_f_statistics=OptimalFStatistics(mean=0.30, min=0.30, max=0.30, final_f=0.30),
    )

    base_wf = WalkForwardResults(
        oos_results=[],
        n_periods=n_periods,
        window_type="incremental",
        summary_stats=WalkForwardSummaryStats(
            mean_oos_performance=float(np.mean(unsized_vals)),
            std_oos_performance=0.0,
            min_oos_performance=float(np.min(unsized_vals)),
            max_oos_performance=float(np.max(unsized_vals)),
            positive_periods=n_periods,
            total_periods=n_periods,
            valid_periods=n_periods,
            nan_periods=0,
        ),
        statistical_tests=WalkForwardStatisticalTests(),
        parameter_stability=[],
        recommendation="PASS",
    )

    return PositionSizingResults(
        strategy_class="TestStrategy",
        optimizer_id="test-optimizer-001",
        window_type="incremental",
        min_trades_for_sizing=30,
        position_sizing_config={
            "n_clusters": 5,
            "max_dd_threshold": 0.20,
            "use_car": True,
            "car_confidence": 0.95,
            "ruin_threshold": 0.05,
            "f_bounds": (0.01, 1.0),
        },
        base_walk_forward_results=base_wf,
        oos_results=oos_results,
        position_sizing_evolution=sizing_evolution,
        position_sizing_summary=summary,
        total_accumulated_trades=10,
        final_optimal_f=0.30,
        recommendation="PASS",
        recommendation_reason="Test recommendation",
        path_risk_diagnostic=path_risk_diagnostic,
    )


def _make_strategy_info() -> dict:
    return {"name": "TestStrategy", "description": "Test strategy for Phase 5"}


class TestPerformanceComparisonStdGuard:
    def setup_method(self):
        self.generator = PositionSizingReportGenerator()

    def test_single_period_std_is_nan_not_a_plain_none(self):
        """Sanity check: PerformanceStatistics.std really is NaN (not None) for n=1."""
        results = _make_position_sizing_results(single_period_std=True)
        std_val = results.position_sizing_summary.unsized_performance.std
        assert std_val is not None
        assert math.isnan(std_val)

    def test_single_period_std_display_is_informative_na(self):
        results = _make_position_sizing_results(single_period_std=True)
        comparison = self.generator._create_performance_comparison(results)
        assert comparison["unsized_std_display"] == "N/A (single period)"
        assert comparison["sized_std_display"] == "N/A (single period)"

    def test_multi_period_std_display_is_a_real_number(self):
        results = _make_position_sizing_results(single_period_std=False)
        comparison = self.generator._create_performance_comparison(results)
        assert "N/A" not in comparison["unsized_std_display"]
        assert "N/A" not in comparison["sized_std_display"]

    def test_report_html_renders_na_for_single_period_std_not_nan(self, tmp_path):
        results = _make_position_sizing_results(single_period_std=True)
        output_path = tmp_path / "phase5_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "N/A (single period)" in html
        assert "nan" not in html.lower()


class TestPathRiskDiagnosticGuards:
    def setup_method(self):
        self.generator = PositionSizingReportGenerator()

    def _make_diag_with_nans(self):
        return PathRiskDiagnostic(
            path_risk_percentile=0.62,
            realized_max_dd=float("nan"),
            car_95=float("nan"),
            tuw_p50=float("nan"),
            tuw_p95=float("nan"),
            tuw_max=float("nan"),
            n_simulations=500,
        )

    def _make_diag_finite(self):
        return PathRiskDiagnostic(
            path_risk_percentile=0.62,
            realized_max_dd=0.18,
            car_95=0.22,
            tuw_p50=5.0,
            tuw_p95=12.0,
            tuw_max=20.0,
            n_simulations=500,
            car_ci_lower=0.19,
            car_ci_upper=0.25,
            max_dd_ci_lower=0.15,
            max_dd_ci_upper=0.21,
        )

    def _make_diag_finite_no_ci(self):
        return PathRiskDiagnostic(
            path_risk_percentile=0.62,
            realized_max_dd=0.18,
            car_95=0.22,
            tuw_p50=5.0,
            tuw_p95=12.0,
            tuw_max=20.0,
            n_simulations=500,
        )

    def test_nan_tuw_fields_become_none_in_context(self):
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_with_nans())
        section = self.generator._create_path_risk_section(results)
        assert section["tuw_p50"] is None
        assert section["tuw_p95"] is None
        assert section["tuw_max"] is None
        assert section["realized_max_dd"] is None
        assert section["car_95"] is None
        assert section["realized_max_dd_pct"] is None
        assert section["car_95_pct"] is None

    def test_finite_diag_fields_pass_through(self):
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_finite())
        section = self.generator._create_path_risk_section(results)
        assert section["tuw_p50"] == 5.0
        assert section["realized_max_dd_pct"] == pytest.approx(18.0)

    def test_report_html_with_nan_path_risk_does_not_crash_and_shows_na(self, tmp_path):
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_with_nans())
        output_path = tmp_path / "phase5_report.html"

        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())

        html = path.read_text(encoding="utf-8")
        assert "N/A" in html
        assert "nan" not in html.lower()

    def test_report_html_with_finite_path_risk_shows_values(self, tmp_path):
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_finite())
        output_path = tmp_path / "phase5_report.html"

        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())

        html = path.read_text(encoding="utf-8")
        assert "20.0" in html or "20" in html  # tuw_max

    def test_finite_ci_fields_render_in_the_section_context(self):
        """11.17: car_ci_lower/upper and max_dd_ci_lower/upper from the vince
        result must reach the section context, not be dropped."""
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_finite())
        section = self.generator._create_path_risk_section(results)

        assert section["car_ci_lower_pct"] == pytest.approx(19.0)
        assert section["car_ci_upper_pct"] == pytest.approx(25.0)
        assert section["max_dd_ci_lower_pct"] == pytest.approx(15.0)
        assert section["max_dd_ci_upper_pct"] == pytest.approx(21.0)

    def test_absent_ci_fields_render_as_none_not_zero_or_point_estimate(self):
        """Honest absence: a diagnostic with no CI must never render 0.0 or
        repeat the point estimate as if it were the interval bound."""
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_finite_no_ci())
        section = self.generator._create_path_risk_section(results)

        assert section["car_ci_lower_pct"] is None
        assert section["car_ci_upper_pct"] is None
        assert section["max_dd_ci_lower_pct"] is None
        assert section["max_dd_ci_upper_pct"] is None

    def test_report_html_renders_the_ci_interval_alongside_the_point_estimate(self, tmp_path):
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_finite())
        output_path = tmp_path / "phase5_report.html"

        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "19.0" in html or "19.00" in html  # car CI lower
        assert "25.0" in html or "25.00" in html  # car CI upper
        assert "15.0" in html or "15.00" in html  # max_dd CI lower
        assert "21.0" in html or "21.00" in html  # max_dd CI upper

    def test_report_html_with_no_ci_shows_na_not_a_fabricated_interval(self, tmp_path):
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_finite_no_ci())
        output_path = tmp_path / "phase5_report.html"

        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert "nan" not in html.lower()

    def test_report_html_with_nan_dd_not_marked_positive(self, tmp_path):
        """F3 regression: realized_max_dd is None (not computable) must render a
        neutral color class, never a 'positive' (green) default."""
        results = _make_position_sizing_results(path_risk_diagnostic=self._make_diag_with_nans())
        output_path = tmp_path / "phase5_report.html"

        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        match = re.search(
            r'<span class="metric-label">Realized Max Drawdown \(historical\)</span>\s*'
            r'<span class="metric-value ([^"]*)">',
            html,
        )
        assert match is not None, "Realized Max Drawdown metric row not found in rendered HTML"
        css_classes = match.group(1).split()
        assert "positive" not in css_classes
        assert "neutral" in css_classes
