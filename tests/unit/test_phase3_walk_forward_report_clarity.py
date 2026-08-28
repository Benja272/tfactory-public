"""
Tests for Phase 3 Walk-Forward Report clarity fixes.

Covers:
- The significance level (alpha) used by the statistical tests is surfaced
  in the template context (Phases 2/4 already show theirs).
- A caption clarifies that the PASS/FAIL verdict is driven by the
  Consistency Test only; Stability/Trend are informational.

Strict TDD: written before the generator/template fix.
"""

import numpy as np

from src.core.result_types.tester_results import (
    OOSPeriodResult,
    StatisticalTestResult,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS
from src.visualization.generators.phase_generators.walk_forward_report_generator import (
    WalkForwardReportGenerator,
)


def _make_oos_period(period: int, train_perf: float = 0.05, oos_perf: float = 0.03) -> OOSPeriodResult:
    train_size, oos_size = 100, 20
    train_start = (period - 1) * oos_size
    train_end = train_start + train_size
    oos_start = train_end
    oos_end = oos_start + oos_size
    return OOSPeriodResult(
        period=period,
        train_start=train_start,
        train_end=train_end,
        oos_start=oos_start,
        oos_end=oos_end,
        train_size=train_size,
        oos_size=oos_size,
        best_params={"fast_window": 10, "slow_window": 30},
        oos_performance=oos_perf,
        train_performance=train_perf,
    )


def _make_walk_forward_results(n_periods: int = 3) -> WalkForwardResults:
    oos_results = [_make_oos_period(i + 1) for i in range(n_periods)]
    oos_performances = [r.oos_performance for r in oos_results]

    summary_stats = WalkForwardSummaryStats(
        mean_oos_performance=float(np.mean(oos_performances)),
        std_oos_performance=float(np.std(oos_performances)),
        min_oos_performance=float(np.min(oos_performances)),
        max_oos_performance=float(np.max(oos_performances)),
        positive_periods=n_periods,
        total_periods=n_periods,
        valid_periods=n_periods,
        nan_periods=0,
    )

    consistency_test = StatisticalTestResult(
        statistic=2.1, p_value=0.03, is_significant=True, interpretation="Mean OOS performance significantly > 0"
    )
    stability_test = StatisticalTestResult(
        statistic=0.5, p_value=0.6, is_significant=False, interpretation="Variance stable across periods"
    )
    statistical_tests = WalkForwardStatisticalTests(consistency_test=consistency_test, stability_test=stability_test)

    return WalkForwardResults(
        oos_results=oos_results,
        n_periods=n_periods,
        window_type="fixed",
        summary_stats=summary_stats,
        statistical_tests=statistical_tests,
        parameter_stability=[{"fast_window": 10, "slow_window": 30}] * n_periods,
        recommendation=L3_PANEL_STATUS,
    )


def _make_strategy_info() -> dict:
    return {"name": "TestStrategy", "description": "Walk-forward test strategy"}


class TestWalkForwardAlphaSurfaced:
    def setup_method(self):
        self.generator = WalkForwardReportGenerator()

    def test_statistical_tests_context_includes_alpha(self):
        results = _make_walk_forward_results()
        tests_ctx = self.generator._build_statistical_tests(results)
        assert "alpha" in tests_ctx
        assert 0.0 < tests_ctx["alpha"] < 1.0

    def test_report_html_shows_alpha_value(self, tmp_path):
        results = _make_walk_forward_results()
        output_path = tmp_path / "phase3_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")
        assert "α = 0.05" in html or "α=0.05" in html

    def test_report_html_says_layer_3_drives_no_verdict(self, tmp_path):
        """Inverted by P4b: the report used to explain WHICH test drove the
        Layer 3 verdict. There is no verdict, so what it has to say now is that
        the layer describes and the pipeline decides elsewhere (`DG7`/`VT7`).
        """
        results = _make_walk_forward_results()
        output_path = tmp_path / "phase3_report.html"
        path = self.generator.generate_phase_report(results, output_path, _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        html_lower = html.lower()
        assert "no pass/fail verdict" in html_lower
        assert "4 formal gates + 1 descriptive consistency panel" in html_lower
        assert "drives the verdict" not in html_lower

    def test_the_header_is_neutral_and_carries_no_verdict_badge(self, tmp_path):
        """`verdict_pass` was never True, so every Layer 3 report rendered RED.

        A descriptive layer painted in fail red under a DESCRIPTIVE badge tells
        the reader the layer failed. There is no verdict here to badge and no
        outcome to colour.
        """
        results = _make_walk_forward_results()
        path = self.generator.generate_phase_report(results, tmp_path / "phase3.html", _make_strategy_info())
        html = path.read_text(encoding="utf-8")

        assert 'class="phase-header descriptive"' in html
        assert 'class="phase-header fail"' not in html
        assert 'class="phase-header pass"' not in html
        assert 'class="verdict-badge"' not in html
