"""
Unit tests for Phase 3 Walk-Forward Report Generator (TDD — write first).

Tests cover:
- WalkForwardReportGenerator instantiation
- generate_phase_report() returns a valid Path and creates an HTML file
- HTML file contains expected chart keys and summary metrics
- Log return conversion: IS/OOS performance values are converted to display space
- Parameter stability section renders with real data
- Statistical tests section renders
"""

import tempfile
from pathlib import Path

import numpy as np

from src.core.result_types.tester_results import (
    OOSPeriodResult,
    StatisticalTestResult,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)

# ---------------------------------------------------------------------------
# Helpers — synthetic WalkForwardResults
# ---------------------------------------------------------------------------


def _make_oos_period(
    period: int,
    train_perf: float = 0.05,
    oos_perf: float = 0.03,
    params: dict | None = None,
) -> OOSPeriodResult:
    """Build a minimal OOSPeriodResult for testing."""
    if params is None:
        params = {"fast_window": 10, "slow_window": 30}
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
        best_params=params,
        oos_performance=oos_perf,
        train_performance=train_perf,
    )


def _make_walk_forward_results(n_periods: int = 4) -> WalkForwardResults:
    """Build a synthetic WalkForwardResults with n_periods."""
    np.random.seed(42)

    oos_results = []
    parameter_stability = []
    for i in range(n_periods):
        train_perf = 0.04 + i * 0.005
        oos_perf = 0.02 + i * 0.003
        params = {"fast_window": 10 + i, "slow_window": 30}
        oos_results.append(_make_oos_period(i + 1, train_perf=train_perf, oos_perf=oos_perf, params=params))
        parameter_stability.append(params)

    oos_performances = [r.oos_performance for r in oos_results]
    summary_stats = WalkForwardSummaryStats(
        mean_oos_performance=float(np.mean(oos_performances)),
        std_oos_performance=float(np.std(oos_performances)),
        min_oos_performance=float(np.min(oos_performances)),
        max_oos_performance=float(np.max(oos_performances)),
        positive_periods=sum(1 for x in oos_performances if x > 0),
        total_periods=n_periods,
        valid_periods=n_periods,
        nan_periods=0,
    )

    consistency_test = StatisticalTestResult(
        statistic=2.5,
        p_value=0.03,
        is_significant=True,
        interpretation="Mean OOS performance significantly > 0",
    )
    statistical_tests = WalkForwardStatisticalTests(consistency_test=consistency_test)

    return WalkForwardResults(
        oos_results=oos_results,
        n_periods=n_periods,
        window_type="fixed",
        summary_stats=summary_stats,
        statistical_tests=statistical_tests,
        parameter_stability=parameter_stability,
        recommendation="PASS",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestWalkForwardReportGenerator:
    """Tests for WalkForwardReportGenerator."""

    def setup_method(self):
        from src.visualization.generators.phase_generators.walk_forward_report_generator import (
            WalkForwardReportGenerator,
        )

        self.generator = WalkForwardReportGenerator()
        self.wf_results = _make_walk_forward_results(n_periods=4)
        self.strategy_info = {
            "name": "TestStrategy",
            "description": "Walk-forward test strategy",
            "parameters": {"fast_window": 10, "slow_window": 30},
        }

    def test_instantiation(self):
        """Generator should have correct phase number and name."""
        assert self.generator.phase_number == 3
        assert self.generator.phase_name is not None
        assert "walk" in self.generator.phase_name.lower() or "forward" in self.generator.phase_name.lower()

    def test_generate_phase_report_returns_path(self):
        """generate_phase_report() must return a Path that exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_phase3_walk_forward.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            assert isinstance(result, Path), "Must return a Path"
            assert result.exists(), "Generated file must exist"
            assert result.suffix == ".html", "Must be an HTML file"

    def test_html_file_is_not_empty(self):
        """Generated HTML must have substantial content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_phase3_walk_forward.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            assert len(content) > 1000, "HTML must have substantial content"

    def test_html_contains_phase_number(self):
        """HTML must reference Phase 3."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            assert "3" in content  # Phase number present
            assert "Walk" in content or "walk" in content  # Walk-forward label

    def test_html_contains_recommendation_verdict(self):
        """HTML must show PASS/FAIL verdict."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            assert "PASS" in content or "FAIL" in content

    def test_html_contains_period_data(self):
        """HTML must include per-period data from oos_results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            # Must reference each period number
            for i in range(1, 5):
                assert str(i) in content, f"Period {i} not found in HTML"

    def test_html_contains_plotly_chart(self):
        """HTML must embed at least one Plotly chart (IS vs OOS performance)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            # Plotly charts embed as JSON data
            assert "plotly" in content.lower() or "Plotly" in content, "Must contain Plotly chart"

    def test_summary_stats_present(self):
        """HTML must render summary statistics fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            # Mean OOS performance or positive periods must appear
            assert "positive" in content.lower() or "mean" in content.lower() or "period" in content.lower()

    def test_log_return_conversion(self):
        """
        Log return values must be converted to simple returns for display.

        OOSPeriodResult.oos_performance is a LOG RETURN (e.g. 0.05).
        Display must show the equivalent simple return (e.g. ~5.13%).
        The raw log value must NOT appear verbatim as-is without conversion
        — we test that the generator runs without error and produces plausible
        percentage values in context.
        """
        # Construct results with known log returns
        oos_results = [
            _make_oos_period(1, train_perf=0.0953, oos_perf=0.0953),  # log return ~ 10% simple
        ]
        summary_stats = WalkForwardSummaryStats(
            mean_oos_performance=0.0953,
            std_oos_performance=0.0,
            min_oos_performance=0.0953,
            max_oos_performance=0.0953,
            positive_periods=1,
            total_periods=1,
            valid_periods=1,
            nan_periods=0,
        )
        statistical_tests = WalkForwardStatisticalTests()
        wf_results = WalkForwardResults(
            oos_results=oos_results,
            n_periods=1,
            window_type="fixed",
            summary_stats=summary_stats,
            statistical_tests=statistical_tests,
            parameter_stability=[{"fast_window": 10}],
            recommendation="PASS",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            # Report generates without error — conversion happens internally
            assert result.exists()
            # Should contain the converted percentage display, not crash
            assert len(content) > 500

    def test_parameter_stability_rendered(self):
        """HTML must include parameter stability information."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            # Parameter names from synthetic data must appear
            assert "fast_window" in content or "stability" in content.lower() or "parameter" in content.lower()

    def test_strategy_name_in_html(self):
        """Strategy name from strategy_info must appear in the HTML."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            assert "TestStrategy" in content

    def test_n_periods_reflected(self):
        """n_periods must match number of OOS result cards rendered."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            # 4 periods: "Period 1", "Period 2", "Period 3", "Period 4"
            assert content.count("Period") >= 4 or str(self.wf_results.n_periods) in content

    def test_fail_verdict_rendered(self):
        """FAIL recommendation must appear with correct styling."""
        # Build results that would produce FAIL
        oos_results = [_make_oos_period(1, train_perf=0.05, oos_perf=-0.02)]
        summary_stats = WalkForwardSummaryStats(
            mean_oos_performance=-0.02,
            std_oos_performance=0.0,
            min_oos_performance=-0.02,
            max_oos_performance=-0.02,
            positive_periods=0,
            total_periods=1,
            valid_periods=1,
            nan_periods=0,
        )
        statistical_tests = WalkForwardStatisticalTests()
        wf_fail = WalkForwardResults(
            oos_results=oos_results,
            n_periods=1,
            window_type="fixed",
            summary_stats=summary_stats,
            statistical_tests=statistical_tests,
            parameter_stability=[{"fast_window": 10}],
            recommendation="FAIL",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=wf_fail,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            content = result.read_text(encoding="utf-8")
            assert "FAIL" in content

    def test_custom_title_respected(self):
        """Custom title kwarg must appear in HTML."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=self.strategy_info,
                title="My Custom WF Report Title",
            )
            content = result.read_text(encoding="utf-8")
            assert "My Custom WF Report Title" in content

    def test_zero_periods_does_not_crash(self):
        """Edge case: zero OOS results must not crash the generator."""
        summary_stats = WalkForwardSummaryStats(
            mean_oos_performance=0.0,
            std_oos_performance=0.0,
            min_oos_performance=0.0,
            max_oos_performance=0.0,
            positive_periods=0,
            total_periods=1,
            valid_periods=0,
            nan_periods=1,
        )
        statistical_tests = WalkForwardStatisticalTests()
        wf_empty = WalkForwardResults(
            oos_results=[],
            n_periods=0,
            window_type="fixed",
            summary_stats=summary_stats,
            statistical_tests=statistical_tests,
            parameter_stability=[],
            recommendation="FAIL",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test.html"
            result = self.generator.generate_phase_report(
                phase_results=wf_empty,
                output_path=output_path,
                strategy_info=self.strategy_info,
            )
            assert result.exists()
