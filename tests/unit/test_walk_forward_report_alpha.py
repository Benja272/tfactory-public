"""
Tests for WalkForwardReportGenerator real alpha threading.

WalkForwardResults now carries a real `alpha` field (populated from the layer's
config). The generator previously hardcoded `output["alpha"] = 0.05` regardless
of the actual configured significance threshold — this must use the real value.

Strict TDD: written before the generator fix.
"""

import numpy as np

from src.core.result_types.tester_results import (
    OOSPeriodResult,
    StatisticalTestResult,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.visualization.generators.phase_generators.walk_forward_report_generator import (
    WalkForwardReportGenerator,
)


def _make_oos_period(period: int, train_perf: float = 0.05, oos_perf: float = 0.03) -> OOSPeriodResult:
    train_size = 100
    oos_size = 20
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


def _make_walk_forward_results(*, alpha: float = 0.05) -> WalkForwardResults:
    oos_results = [_make_oos_period(1), _make_oos_period(2)]
    oos_performances = [r.oos_performance for r in oos_results]
    summary_stats = WalkForwardSummaryStats(
        mean_oos_performance=float(np.mean(oos_performances)),
        std_oos_performance=float(np.std(oos_performances)),
        min_oos_performance=float(np.min(oos_performances)),
        max_oos_performance=float(np.max(oos_performances)),
        positive_periods=2,
        total_periods=2,
        valid_periods=2,
        nan_periods=0,
    )
    consistency_test = StatisticalTestResult(
        statistic=2.5, p_value=0.03, is_significant=True, interpretation="Mean OOS performance significantly > 0"
    )
    return WalkForwardResults(
        oos_results=oos_results,
        n_periods=2,
        window_type="fixed",
        summary_stats=summary_stats,
        statistical_tests=WalkForwardStatisticalTests(consistency_test=consistency_test),
        parameter_stability=[{"fast_window": 10}, {"fast_window": 11}],
        recommendation="PASS",
        alpha=alpha,
    )


class TestWalkForwardStatisticalTestsAlpha:
    def setup_method(self):
        self.generator = WalkForwardReportGenerator()

    def test_uses_real_alpha_not_hardcoded_default(self):
        results = _make_walk_forward_results(alpha=0.10)
        output = self.generator._build_statistical_tests(results)
        assert output["alpha"] == 0.10

    def test_uses_real_alpha_when_strict(self):
        results = _make_walk_forward_results(alpha=0.01)
        output = self.generator._build_statistical_tests(results)
        assert output["alpha"] == 0.01

    def test_legacy_default_alpha_still_works(self):
        """WalkForwardResults.alpha defaults to 0.05 for legacy pickles."""
        results = _make_walk_forward_results(alpha=0.05)
        output = self.generator._build_statistical_tests(results)
        assert output["alpha"] == 0.05

    def test_report_html_reflects_configured_alpha(self, tmp_path):
        results = _make_walk_forward_results(alpha=0.10)
        strategy_info = {"name": "TestStrategy", "description": "Synthetic"}
        output_path = tmp_path / "phase3_report.html"

        path = self.generator.generate_phase_report(results, output_path, strategy_info)
        html = path.read_text(encoding="utf-8")

        assert "0.10" in html
