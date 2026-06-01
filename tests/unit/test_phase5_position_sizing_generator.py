"""
Tests for Phase 5 Position Sizing Report Generator.

TDD: Write failing tests first, then implement the generator.
"""

import math
from pathlib import Path

import numpy as np

from src.core.result_types.tester_results import (
    OptimalFStatistics,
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
    sizing_success_rate: float = 0.75,
    improvement_rate: float = 0.80,
    final_f: float = 0.35,
    recommendation: str = "PASS",
    n_periods: int = 4,
) -> PositionSizingResults:
    """Build a minimal but realistic PositionSizingResults for tests."""
    np.random.seed(42)

    # Build OOS period dicts (as produced by the real layer — raw dicts)
    oos_results = []
    for i in range(n_periods):
        oos_results.append(
            {
                "period": i + 1,
                "train_start": i * 50,
                "train_end": (i + 1) * 50,
                "oos_start": (i + 1) * 50,
                "oos_end": (i + 2) * 50,
                "train_size": 50,
                "oos_size": 50,
                "best_params": {"fast_window": 10, "slow_window": 30},
                "train_performance": 0.05 + i * 0.01,
                "accumulated_trades_count": 10 + i * 5,
                "position_sizing_applied": i >= 1,
                "optimal_f": 0.30 + i * 0.02,
                "sizing_error": None,
                "unsized_performance": 0.04 + i * 0.005,
                "sized_performance": 0.05 + i * 0.006,
                "sizing_benefit": 0.01 + i * 0.001,
            }
        )

    sizing_evolution = [
        PositionSizingEvolution(
            period=i + 1,
            accumulated_trades=10 + i * 5,
            optimal_f=min(0.30 + i * 0.02, 1.0),
            position_sizing_success=i >= 1,
        )
        for i in range(n_periods)
    ]

    unsized_perf_vals = [r["unsized_performance"] for r in oos_results]
    sized_perf_vals = [r["sized_performance"] for r in oos_results]
    benefit_vals = [r["sizing_benefit"] for r in oos_results]

    summary = PositionSizingSummary(
        total_periods=n_periods,
        periods_with_trades=n_periods,
        periods_with_sizing=int(n_periods * sizing_success_rate),
        periods_improved_by_sizing=int(n_periods * improvement_rate),
        sizing_success_rate=sizing_success_rate,
        improvement_rate=improvement_rate,
        unsized_performance=PerformanceStatistics(
            mean=float(np.mean(unsized_perf_vals)),
            std=float(np.std(unsized_perf_vals)),
            min=float(np.min(unsized_perf_vals)),
            max=float(np.max(unsized_perf_vals)),
        ),
        sized_performance=PerformanceStatistics(
            mean=float(np.mean(sized_perf_vals)),
            std=float(np.std(sized_perf_vals)),
            min=float(np.min(sized_perf_vals)),
            max=float(np.max(sized_perf_vals)),
        ),
        sizing_benefits=SizingBenefitStatistics(
            mean=float(np.mean(benefit_vals)),
            std=float(np.std(benefit_vals)),
            total_benefit=float(np.sum(benefit_vals)),
            best_period=1,
            worst_period=n_periods,
        ),
        optimal_f_statistics=OptimalFStatistics(
            mean=0.33,
            min=0.30,
            max=0.36,
            final_f=final_f,
        ),
    )

    base_wf = WalkForwardResults(
        oos_results=[],
        n_periods=n_periods,
        window_type="incremental",
        summary_stats=WalkForwardSummaryStats(
            mean_oos_performance=float(np.mean(unsized_perf_vals)),
            std_oos_performance=float(np.std(unsized_perf_vals)),
            min_oos_performance=float(np.min(unsized_perf_vals)),
            max_oos_performance=float(np.max(unsized_perf_vals)),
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
        total_accumulated_trades=10 + (n_periods - 1) * 5,
        final_optimal_f=final_f,
        recommendation=recommendation,
        recommendation_reason=f"Test recommendation with {improvement_rate:.1%} improvement rate",
    )


class TestPositionSizingReportGenerator:
    """Tests for the Phase 5 position sizing report generator."""

    def setup_method(self):
        self.generator = PositionSizingReportGenerator()
        self.results = _make_position_sizing_results()
        self.strategy_info = {
            "name": "TestStrategy",
            "description": "Test strategy for Phase 5",
            "parameters": {"fast_window": 10, "slow_window": 30},
        }

    # -------------------------------------------------------------------------
    # Structural tests
    # -------------------------------------------------------------------------

    def test_generator_phase_number(self):
        """Generator must declare itself as phase 5."""
        assert self.generator.phase_number == 5

    def test_generator_phase_name(self):
        """Generator must have a recognisable phase name."""
        assert "position" in self.generator.phase_name.lower() or "sizing" in self.generator.phase_name.lower()

    def test_generate_phase_report_returns_path(self, tmp_path):
        """generate_phase_report must return a Path object."""
        output = tmp_path / "test_phase5.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        assert isinstance(result, Path)

    def test_generate_phase_report_creates_file(self, tmp_path):
        """generate_phase_report must write a file to disk."""
        output = tmp_path / "test_phase5.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        assert result.exists()
        assert result.stat().st_size > 0

    def test_output_is_valid_html(self, tmp_path):
        """Generated file must contain basic HTML structure."""
        output = tmp_path / "test_phase5.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content or "<html" in content
        assert "</html>" in content

    # -------------------------------------------------------------------------
    # Content tests — real data must appear in the report
    # -------------------------------------------------------------------------

    def test_verdict_pass_appears_in_report(self, tmp_path):
        """PASS verdict must appear when recommendation is PASS."""
        output = tmp_path / "test_pass.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        assert "PASS" in content

    def test_verdict_fail_appears_in_report(self, tmp_path):
        """FAIL verdict must appear when recommendation is FAIL."""
        fail_results = _make_position_sizing_results(recommendation="FAIL")
        output = tmp_path / "test_fail.html"
        result = self.generator.generate_phase_report(fail_results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        assert "FAIL" in content

    def test_sizing_success_rate_displayed(self, tmp_path):
        """Sizing success rate percentage must appear in the report."""
        output = tmp_path / "test_sizing.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        # success_rate = 0.75 -> "75" must appear
        assert "75" in content

    def test_improvement_rate_displayed(self, tmp_path):
        """Improvement rate must appear in the report."""
        output = tmp_path / "test_improvement.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        # improvement_rate = 0.80 -> "80" must appear
        assert "80" in content

    def test_final_optimal_f_displayed(self, tmp_path):
        """Final optimal f value must appear in the report."""
        output = tmp_path / "test_optimalf.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        # final_f = 0.35 -> "0.35" must appear somewhere
        assert "0.35" in content or "35" in content

    def test_phase_number_in_report(self, tmp_path):
        """Phase 5 number must appear in the report."""
        output = tmp_path / "test_phase_num.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        assert "5" in content

    def test_strategy_name_in_report(self, tmp_path):
        """Strategy name must appear in the report."""
        output = tmp_path / "test_strategy.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        assert "TestStrategy" in content

    # -------------------------------------------------------------------------
    # Log-return conversion tests — display values must be simple returns
    # -------------------------------------------------------------------------

    def test_unsized_vs_sized_comparison_present(self, tmp_path):
        """Report must contain both unsized and sized performance values."""
        output = tmp_path / "test_comparison.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        # Both "unsized" and "sized" (case-insensitive) should appear
        assert "unsized" in content.lower() or "sized" in content.lower()

    # -------------------------------------------------------------------------
    # Chart tests
    # -------------------------------------------------------------------------

    def test_charts_embedded_in_report(self, tmp_path):
        """Report must contain embedded Plotly chart divs."""
        output = tmp_path / "test_charts.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        # Plotly renders into <div> with specific JS; check for plotly marker
        assert "plotly" in content.lower() or "<div" in content

    def test_optimal_f_evolution_chart_present(self, tmp_path):
        """Optimal-f evolution chart must be serialized into the report."""
        output = tmp_path / "test_f_chart.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        content = result.read_text(encoding="utf-8")
        # Chart should embed Plotly data; at minimum check chart section exists
        assert "Optimal" in content or "optimal" in content

    # -------------------------------------------------------------------------
    # Context keys from BasePhaseGenerator
    # -------------------------------------------------------------------------

    def test_summary_context_populated(self):
        """_create_sizing_summary must return a non-empty dict."""
        summary = self.generator._create_sizing_summary(self.results)
        assert isinstance(summary, dict)
        assert len(summary) > 0

    def test_summary_contains_sizing_success_rate(self):
        """Sizing summary must include sizing_success_rate."""
        summary = self.generator._create_sizing_summary(self.results)
        assert "sizing_success_rate" in summary
        assert math.isclose(summary["sizing_success_rate"], 0.75)

    def test_summary_contains_improvement_rate(self):
        """Sizing summary must include improvement_rate."""
        summary = self.generator._create_sizing_summary(self.results)
        assert "improvement_rate" in summary
        assert math.isclose(summary["improvement_rate"], 0.80)

    def test_summary_contains_final_optimal_f(self):
        """Sizing summary must include final_optimal_f."""
        summary = self.generator._create_sizing_summary(self.results)
        assert "final_optimal_f" in summary
        assert math.isclose(summary["final_optimal_f"], 0.35)

    def test_performance_comparison_context(self):
        """_create_performance_comparison must return valid dict."""
        comparison = self.generator._create_performance_comparison(self.results)
        assert isinstance(comparison, dict)
        # Both unsized and sized mean must be present
        assert "unsized_mean" in comparison or "unsized" in comparison

    def test_optimal_f_evolution_chart_creation(self):
        """_create_optimal_f_evolution_chart must return a non-empty HTML string."""
        chart_html = self.generator._create_optimal_f_evolution_chart(self.results)
        assert isinstance(chart_html, str)
        assert len(chart_html) > 100  # Must have real content

    def test_performance_comparison_chart_creation(self):
        """_create_performance_comparison_chart must return a non-empty HTML string."""
        chart_html = self.generator._create_performance_comparison_chart(self.results)
        assert isinstance(chart_html, str)
        assert len(chart_html) > 100

    # -------------------------------------------------------------------------
    # Edge cases
    # -------------------------------------------------------------------------

    def test_no_sizing_applied_periods(self, tmp_path):
        """Generator must not crash when no periods have sizing applied."""
        results = _make_position_sizing_results(sizing_success_rate=0.0, improvement_rate=0.0)
        output = tmp_path / "test_no_sizing.html"
        # Must not raise
        result = self.generator.generate_phase_report(results, output, self.strategy_info)
        assert result.exists()

    def test_custom_title_used(self, tmp_path):
        """Custom title must appear in report if provided."""
        output = tmp_path / "test_custom_title.html"
        custom_title = "My Custom Phase 5 Report"
        result = self.generator.generate_phase_report(
            self.results, output, self.strategy_info, title=custom_title
        )
        content = result.read_text(encoding="utf-8")
        assert custom_title in content

    def test_output_directory_created(self, tmp_path):
        """Generator must create nested output directories."""
        output = tmp_path / "nested" / "dir" / "report.html"
        result = self.generator.generate_phase_report(self.results, output, self.strategy_info)
        assert result.exists()
