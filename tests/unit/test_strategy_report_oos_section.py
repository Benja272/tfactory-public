"""
Unit tests for Strategy Analysis Report fix #1:
- _extract_oos_pooled_metrics returns correct values from log-return arrays
- _extract_oos_pooled_metrics returns None for missing/empty data
- Rendered HTML contains in-sample overfit warning when strategy_metrics present
- Rendered HTML contains OOS section when oos_pooled_metrics present
- Rendered HTML omits OOS section when oos_pooled_metrics is None

TDD: these tests are written BEFORE implementation and must fail RED first.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.core.result_types.tester_results import (
    ComprehensiveResults,
    OOSPeriodResult,
    StatisticalTestResult,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.visualization.generators.strategy_generator import StrategyReportGenerator

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_log_returns(n: int = 252, seed: int = 42) -> np.ndarray:
    """Deterministic daily-ish log return series (mean ~0.0005, std ~0.01)."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0005, scale=0.01, size=n)


def _make_oos_period(period: int, oos_perf: float = 0.02) -> OOSPeriodResult:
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
        best_params={"fast_window": 10 + period},
        oos_performance=oos_perf,
        train_performance=0.04,
    )


def _make_wf_results(log_returns: np.ndarray, n_periods: int = 3) -> WalkForwardResults:
    oos_results = [_make_oos_period(i + 1, 0.02 + i * 0.003) for i in range(n_periods)]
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
    stat_test = StatisticalTestResult(
        statistic=2.1,
        p_value=0.04,
        is_significant=True,
        interpretation="Significant",
    )
    return WalkForwardResults(
        oos_results=oos_results,
        n_periods=n_periods,
        window_type="fixed",
        summary_stats=summary_stats,
        statistical_tests=WalkForwardStatisticalTests(consistency_test=stat_test),
        parameter_stability=[r.best_params for r in oos_results],
        recommendation="PASS",
        oos_bar_returns_pooled=log_returns,
    )


def _make_comprehensive_results(log_returns: np.ndarray) -> ComprehensiveResults:
    wf = _make_wf_results(log_returns)
    return ComprehensiveResults(
        walk_forward_test=wf,
        layers_passed=3,
        total_layers=5,
        robustness_rating="GOOD",
        deployment_ready=True,
    )


def _make_minimal_backtest_result():
    """Duck-typed BacktestResult stub with enough attributes to exercise the generator.

    The strategy generator accesses: trade_returns, trades, cumulative_returns,
    price_data.  We build a MagicMock that satisfies all those paths.
    """
    from src.core.result_types.backtest_results import Trade

    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    trades = []
    for i in range(0, 8, 2):
        trades.append(
            Trade(
                entry_date=dates[i],
                exit_date=dates[i + 1],
                gross_trade_return=0.01,
                net_trade_return=0.009,
                commission_cost_pct=0.001,
                slippage_cost=0.0,
            )
        )

    log_ret_vals = [0.00995] * 4  # log(101/100) ≈ 0.00995
    cum_log = list(np.cumsum(log_ret_vals))

    result = MagicMock()
    result.trade_returns = log_ret_vals
    result.trades = trades
    result.cumulative_returns = cum_log
    result.total_return = float(np.sum(log_ret_vals))
    result.total_costs = 0.004
    result.n_trades = 4
    result.price_data = None
    return result


def _make_ohlc_df() -> pd.DataFrame:
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    prices = np.linspace(100, 110, 10)
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.01,
            "Low": prices * 0.99,
            "Close": prices,
            "Volume": [1000] * 10,
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# Tests: _extract_oos_pooled_metrics
# ---------------------------------------------------------------------------


class TestExtractOosPooledMetrics:
    """Unit tests for StrategyReportGenerator._extract_oos_pooled_metrics."""

    def setup_method(self):
        self.generator = StrategyReportGenerator()
        self.log_returns = _make_log_returns(n=252)

    def test_returns_none_when_no_walk_forward(self):
        """Returns None when comprehensive_results.walk_forward_test is None."""
        cr = ComprehensiveResults(walk_forward_test=None)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result is None

    def test_returns_none_when_oos_bar_returns_none(self):
        """Returns None when oos_bar_returns_pooled is None."""
        wf = _make_wf_results(self.log_returns)
        wf.oos_bar_returns_pooled = None
        cr = ComprehensiveResults(walk_forward_test=wf)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result is None

    def test_returns_none_when_oos_bar_returns_empty(self):
        """Returns None when oos_bar_returns_pooled is an empty array."""
        wf = _make_wf_results(self.log_returns)
        wf.oos_bar_returns_pooled = np.array([])
        cr = ComprehensiveResults(walk_forward_test=wf)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result is None

    def test_returns_dict_with_required_keys(self):
        """Returns a dict with all required keys."""
        cr = _make_comprehensive_results(self.log_returns)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result is not None
        required_keys = {
            "total_return",
            "annual_return",
            "max_drawdown",
            "sharpe_ratio",
            "n_oos_bars",
            "n_oos_windows",
            "success_rate",
            "mean_oos_performance",
        }
        assert required_keys.issubset(result.keys()), f"Missing keys: {required_keys - result.keys()}"

    def test_total_return_formula(self):
        """total_return == exp(sum(log_returns)) - 1 (log-space correct)."""
        r = self.log_returns
        cr = _make_comprehensive_results(r)
        result = self.generator._extract_oos_pooled_metrics(cr)
        expected = np.exp(np.sum(r)) - 1
        assert abs(result["total_return"] - expected) < 1e-10, (
            f"total_return {result['total_return']} != expected {expected}"
        )

    def test_max_drawdown_formula(self):
        """max_drawdown == 1 - exp(-max(running_max - cumsum)) in log-space."""
        r = self.log_returns
        cr = _make_comprehensive_results(r)
        result = self.generator._extract_oos_pooled_metrics(cr)

        cum = np.cumsum(r)
        peak = np.maximum.accumulate(cum)
        dd_log = float(np.max(peak - cum))
        expected_dd = 1 - np.exp(-dd_log)

        assert abs(result["max_drawdown"] - expected_dd) < 1e-10, (
            f"max_drawdown {result['max_drawdown']} != expected {expected_dd}"
        )

    def test_sharpe_ratio_formula(self):
        """sharpe == (mean/std)*sqrt(252) — bar-annualized."""
        r = self.log_returns
        cr = _make_comprehensive_results(r)
        result = self.generator._extract_oos_pooled_metrics(cr)

        mean = np.mean(r)
        std = np.std(r, ddof=1)
        expected_sharpe = (mean / std) * np.sqrt(252) if std > 0 else 0.0

        assert abs(result["sharpe_ratio"] - expected_sharpe) < 1e-8, (
            f"sharpe_ratio {result['sharpe_ratio']} != expected {expected_sharpe}"
        )

    def test_n_oos_bars_equals_array_length(self):
        """n_oos_bars must equal len(oos_bar_returns_pooled)."""
        r = self.log_returns
        cr = _make_comprehensive_results(r)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result["n_oos_bars"] == len(r)

    def test_n_oos_windows_equals_period_count(self):
        """n_oos_windows must equal len(walk_forward_test.oos_results)."""
        r = self.log_returns
        cr = _make_comprehensive_results(r)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result["n_oos_windows"] == len(cr.walk_forward_test.oos_results)

    def test_success_rate_from_summary_stats(self):
        """success_rate must equal walk_forward_test.summary_stats.success_rate."""
        r = self.log_returns
        cr = _make_comprehensive_results(r)
        expected = cr.walk_forward_test.summary_stats.success_rate
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert abs(result["success_rate"] - expected) < 1e-12

    def test_max_drawdown_non_negative(self):
        """max_drawdown must be >= 0 (it's a loss magnitude)."""
        cr = _make_comprehensive_results(self.log_returns)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result["max_drawdown"] >= 0.0

    def test_sharpe_zero_when_zero_std(self):
        """sharpe is 0 when all returns are identical (std==0)."""
        r = np.full(50, 0.001)
        wf = _make_wf_results(r)
        cr = ComprehensiveResults(walk_forward_test=wf)
        result = self.generator._extract_oos_pooled_metrics(cr)
        assert result["sharpe_ratio"] == 0.0


# ---------------------------------------------------------------------------
# Tests: generate_strategy_report context + template rendering
# ---------------------------------------------------------------------------


class TestStrategyReportOosSection:
    """Integration tests: rendered HTML must contain expected sections."""

    def setup_method(self):
        self.generator = StrategyReportGenerator()
        self.backtest = _make_minimal_backtest_result()
        self.ohlc = _make_ohlc_df()
        self.log_returns = _make_log_returns(n=252)

    def _render(self, comprehensive_results=None) -> str:
        """Render the strategy report.

        We mock _create_validation_dashboard to avoid the full Plotly gauge
        chart construction path — that path requires a completely populated
        ComprehensiveResults and is covered by the validation_charts tests.
        We only care about the OOS section and in-sample warning here.
        """
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "strategy_test.html"
            with patch.object(
                self.generator,
                "_create_validation_dashboard",
                return_value="<!-- validation_dashboard_stub -->",
            ):
                self.generator.generate_strategy_report(
                    backtest_result=self.backtest,
                    output_path=output_path,
                    ohlc_data=self.ohlc,
                    strategy_params={"fast_window": 10, "slow_window": 30},
                    comprehensive_results=comprehensive_results,
                )
            return output_path.read_text(encoding="utf-8")

    def test_in_sample_overfit_warning_present(self):
        """Report with strategy_metrics must include the in-sample/overfit-prone warning."""
        content = self._render()
        assert "In-Sample" in content or "in-sample" in content or "overfit" in content.lower(), (
            "Expected in-sample overfit warning not found in HTML"
        )

    def test_oos_section_present_when_metrics_available(self):
        """OOS section heading (h2) appears when walk-forward data is available."""
        cr = _make_comprehensive_results(self.log_returns)
        content = self._render(comprehensive_results=cr)
        assert "Out-of-Sample Performance (Walk-Forward, Pooled)" in content, "OOS section h2 heading not found in HTML"

    def test_oos_section_absent_when_no_comprehensive_results(self):
        """OOS section h2 heading is not rendered when comprehensive_results is None."""
        content = self._render(comprehensive_results=None)
        assert "Walk-Forward, Pooled" not in content, "OOS section must not appear when data is absent"

    def test_oos_section_absent_when_no_walk_forward(self):
        """OOS section h2 heading is not rendered when walk_forward_test is None."""
        cr = ComprehensiveResults(walk_forward_test=None)
        content = self._render(comprehensive_results=cr)
        assert "Walk-Forward, Pooled" not in content

    def test_oos_section_absent_when_empty_bar_returns(self):
        """OOS section h2 heading is not rendered when oos_bar_returns_pooled is empty."""
        wf = _make_wf_results(self.log_returns)
        wf.oos_bar_returns_pooled = np.array([])
        cr = ComprehensiveResults(walk_forward_test=wf)
        content = self._render(comprehensive_results=cr)
        assert "Walk-Forward, Pooled" not in content

    def test_oos_n_bars_appears_in_html(self):
        """n_oos_bars value (252) must appear somewhere in the rendered OOS section."""
        cr = _make_comprehensive_results(self.log_returns)
        content = self._render(comprehensive_results=cr)
        assert "252" in content, "n_oos_bars (252) not found in rendered HTML"

    def test_sharpe_basis_footnote_present(self):
        """Footnote explaining OOS Sharpe is bar-annualized must be present."""
        cr = _make_comprehensive_results(self.log_returns)
        content = self._render(comprehensive_results=cr)
        # A note about bar-level or bar-annualized Sharpe
        assert "bar" in content.lower() or "annualized" in content.lower(), (
            "Sharpe basis footnote not found in rendered HTML"
        )

    def test_report_renders_without_crash_when_oos_absent(self):
        """Report renders and produces valid HTML even without OOS data."""
        content = self._render(comprehensive_results=None)
        assert len(content) > 500
        assert "<html" in content.lower()

    def test_oos_pooled_metrics_in_context(self):
        """oos_pooled_metrics is passed into context and triggers OOS block render."""
        cr = _make_comprehensive_results(self.log_returns)
        content = self._render(comprehensive_results=cr)
        assert "Out-of-Sample Performance (Walk-Forward, Pooled)" in content
