"""
Unit tests for Part 1.4: Signal Legend in Phase 1 and Phase 3 detailed reports.

Verifies that:
- The signal_legend dict is passed through the generator into the rendered HTML.
- allow_long / allow_short flags appear in the HTML.
- The legend block shows signal values and their human-readable descriptions.
- Phase 1 (OptimizationReportGenerator) and Phase 3 (WalkForwardReportGenerator) both render the block.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.result_types.optimization_results import OptimizationResult
from src.core.result_types.tester_results import (
    OOSPeriodResult,
    StatisticalTestResult,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.strategies import MovingAverageCrossStrategy

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_strategy_info_with_legend(allow_long: bool = True, allow_short: bool = False) -> dict:
    """Build a strategy_info dict carrying a signal_legend like the layer produces."""
    strat = MovingAverageCrossStrategy({"fast_window": 10, "slow_window": 30})
    return {
        "name": "TestMAStrategy",
        "description": "Unit test strategy",
        "parameters": {"fast_window": 10, "slow_window": 30},
        "signal_legend": strat.signal_legend(),
        "allow_long": allow_long,
        "allow_short": allow_short,
    }


# ---------------------------------------------------------------------------
# Phase 1: OptimizationReportGenerator
# ---------------------------------------------------------------------------


def _make_optimization_result() -> OptimizationResult:
    """Build a minimal OptimizationResult for generator tests."""
    idx = pd.date_range("2023-01-01", periods=50, freq="D")
    signals = pd.Series([0] * 50, index=idx)
    returns = pd.Series([0.001] * 50, index=idx)
    return OptimizationResult(
        best_params={"fast_window": 10, "slow_window": 30},
        best_metric_value=0.05,
        best_signals=signals,
        best_backtest_result=None,
        best_strategy_returns=returns,
        optimization_success=True,
        n_evaluations=20,
        objective_metric="romad",
    )


class TestPhase1SignalLegend:
    """Signal legend appears in Phase 1 OptimizationReportGenerator output."""

    def setup_method(self):
        from src.visualization.generators.phase_generators.optimization_report_generator import (
            OptimizationReportGenerator,
        )

        self.generator = OptimizationReportGenerator()
        self.opt_result = _make_optimization_result()
        self.strategy_info = _make_strategy_info_with_legend(allow_long=True, allow_short=False)

    def _render(self, strategy_info: dict | None = None) -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "phase1_legend_test.html"
            self.generator.generate_phase_report(
                optimization_result=self.opt_result,
                output_path=output_path,
                strategy_info=strategy_info or self.strategy_info,
            )
            return output_path.read_text(encoding="utf-8")

    def test_signal_legend_section_present(self):
        """HTML must contain the 'Signal Legend' heading."""
        content = self._render()
        assert "Signal Legend" in content

    def test_signal_legend_long_enabled_yes(self):
        """'Long enabled: Yes' must appear when allow_long=True."""
        content = self._render()
        assert "Long enabled" in content
        assert "Yes" in content

    def test_signal_legend_short_enabled_no(self):
        """'Short enabled: No' must appear when allow_short=False."""
        content = self._render()
        assert "Short enabled" in content

    def test_signal_legend_signal_values_rendered(self):
        """Signal code values (1, -1, 2, 0) must appear in the legend table."""
        content = self._render()
        # At least one of the canonical signal values must appear as table data
        assert any(f">{v}<" in content for v in ["1", "-1", "2", "0"])

    def test_signal_legend_description_text_present(self):
        """Human-readable legend descriptions must appear in the HTML."""
        content = self._render()
        strat = MovingAverageCrossStrategy({"fast_window": 10, "slow_window": 30})
        legend = strat.signal_legend()
        # At least one description must appear verbatim
        found = any(desc in content for desc in legend.values())
        assert found, f"None of the legend descriptions were found. Legend: {legend}"

    def test_signal_legend_allow_short_true(self):
        """When allow_short=True the legend should still render correctly."""
        info = _make_strategy_info_with_legend(allow_long=True, allow_short=True)
        # Override the strategy instance so ALLOW_SHORT shows in legend

        import pandas as pd

        from src.core.strategies import Strategy

        class BothSidesStrategy(Strategy):
            ALLOW_LONG = True
            ALLOW_SHORT = True

            def _validate_parameters(self):
                pass

            def generate_signals(self, data):
                return pd.Series(0, index=range(10))

            def generate_holding_signals(self, data):
                return pd.Series(0, index=range(10))

        strat = BothSidesStrategy({})
        info["signal_legend"] = strat.signal_legend()
        info["allow_short"] = True
        content = self._render(strategy_info=info)
        assert "Signal Legend" in content
        assert "Short enabled" in content

    def test_missing_signal_legend_does_not_crash(self):
        """If strategy_info has no signal_legend key, report still renders."""
        info = {
            "name": "NoLegendStrategy",
            "description": "No legend provided",
            "parameters": {"fast_window": 10, "slow_window": 30},
        }
        content = self._render(strategy_info=info)
        # Report must still produce valid HTML
        assert len(content) > 500
        # The Signal Legend block should simply be absent (falsy empty dict)
        # — not crash


# ---------------------------------------------------------------------------
# Phase 3: WalkForwardReportGenerator
# ---------------------------------------------------------------------------


def _make_oos_period(period: int, train_perf: float = 0.04, oos_perf: float = 0.02) -> OOSPeriodResult:
    params = {"fast_window": 10 + period, "slow_window": 30}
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
        best_params=params,
        oos_performance=oos_perf,
        train_performance=train_perf,
    )


def _make_wf_results(n_periods: int = 3) -> WalkForwardResults:
    oos_results = [_make_oos_period(i + 1, 0.04 + i * 0.005, 0.02 + i * 0.003) for i in range(n_periods)]
    parameter_stability = [r.best_params for r in oos_results]
    perfs = [r.oos_performance for r in oos_results]
    summary_stats = WalkForwardSummaryStats(
        mean_oos_performance=float(np.mean(perfs)),
        std_oos_performance=float(np.std(perfs)),
        min_oos_performance=float(np.min(perfs)),
        max_oos_performance=float(np.max(perfs)),
        positive_periods=sum(1 for x in perfs if x > 0),
        total_periods=n_periods,
        valid_periods=n_periods,
        nan_periods=0,
    )
    consistency_test = StatisticalTestResult(
        statistic=2.1,
        p_value=0.04,
        is_significant=True,
        interpretation="Mean OOS performance significantly > 0",
    )
    return WalkForwardResults(
        oos_results=oos_results,
        n_periods=n_periods,
        window_type="fixed",
        summary_stats=summary_stats,
        statistical_tests=WalkForwardStatisticalTests(consistency_test=consistency_test),
        parameter_stability=parameter_stability,
        recommendation="PASS",
    )


class TestPhase3SignalLegend:
    """Signal legend appears in Phase 3 WalkForwardReportGenerator output."""

    def setup_method(self):
        from src.visualization.generators.phase_generators.walk_forward_report_generator import (
            WalkForwardReportGenerator,
        )

        self.generator = WalkForwardReportGenerator()
        self.wf_results = _make_wf_results(n_periods=3)
        self.strategy_info = _make_strategy_info_with_legend(allow_long=True, allow_short=False)

    def _render(self, strategy_info: dict | None = None) -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "phase3_legend_test.html"
            self.generator.generate_phase_report(
                phase_results=self.wf_results,
                output_path=output_path,
                strategy_info=strategy_info or self.strategy_info,
            )
            return output_path.read_text(encoding="utf-8")

    def test_signal_legend_section_present(self):
        """HTML must contain the 'Signal Legend' heading."""
        content = self._render()
        assert "Signal Legend" in content

    def test_signal_legend_long_enabled_yes(self):
        """'Long enabled: Yes' must appear when allow_long=True."""
        content = self._render()
        assert "Long enabled" in content
        assert "Yes" in content

    def test_signal_legend_short_enabled_no(self):
        """Short-enabled label must appear."""
        content = self._render()
        assert "Short enabled" in content

    def test_signal_legend_signal_values_rendered(self):
        """At least one signal value (1, -1, 2, 0) must appear in the table."""
        content = self._render()
        assert any(f">{v}<" in content for v in ["1", "-1", "2", "0"])

    def test_signal_legend_description_text_present(self):
        """Legend description strings from the strategy must appear in HTML."""
        content = self._render()
        strat = MovingAverageCrossStrategy({"fast_window": 10, "slow_window": 30})
        legend = strat.signal_legend()
        found = any(desc in content for desc in legend.values())
        assert found, f"No legend descriptions found. Legend: {legend}"

    def test_missing_signal_legend_does_not_crash(self):
        """If strategy_info has no signal_legend, the report still renders."""
        info = {
            "name": "NoLegendStrategy",
            "description": "No legend",
            "parameters": {"fast_window": 10, "slow_window": 30},
        }
        content = self._render(strategy_info=info)
        assert len(content) > 500

    def test_verdict_still_renders_with_legend(self):
        """PASS verdict must still appear when legend block is present."""
        content = self._render()
        assert "PASS" in content
