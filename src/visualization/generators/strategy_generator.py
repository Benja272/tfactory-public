"""
Strategy report generator using Jinja2 templates.

Generates comprehensive HTML reports for trading strategy analysis including
equity curves, performance metrics, risk analysis, and trade statistics.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from src.visualization.charts.metrics_charts import MetricsCharts
from src.visualization.charts.validation_charts import ValidationCharts
from src.visualization.core.chart_factory import ChartFactory
from src.visualization.generators.base_generator import BaseGenerator

if TYPE_CHECKING:
    from src.core.result_types.tester_results import ComprehensiveResults
    from src.preprocessing import OHLCData
from src.core.result_types.backtest_results import BacktestResult, DataInfo
from src.core.result_types.metrics_results import LSMMetricsResult
from src.core.result_types.position_sizing_results import OptimalFResult
from src.core.result_types.tester_results import LAYERS_PASSED_NOTE


class StrategyReportGenerator(BaseGenerator):
    """
    Generate comprehensive strategy analysis reports.

    Creates detailed HTML reports from backtest results including:
    - Performance summary with key metrics
    - Interactive equity curves and drawdown charts
    - LSM dashboard with position sizing analysis
    - Risk metrics and trade analysis
    - Monthly returns heatmap
    - Strategy configuration details
    """

    def __init__(self, template_dir: Optional[str] = None):
        """Initialize strategy report generator."""
        super().__init__(template_dir)
        self.chart_factory = ChartFactory()
        self.strategy_color = None  # Will be set by ComparisonReportGenerator for consistent coloring

    def generate_strategy_report(
        self,
        backtest_result: BacktestResult,
        output_path: Union[str, Path],
        ohlc_data: Union["OHLCData", pd.DataFrame],
        lsm_result: Optional[LSMMetricsResult] = None,
        optimal_f_result: Optional[OptimalFResult] = None,
        strategy_params: Optional[Dict[str, Any]] = None,
        title: Optional[str] = None,
        comprehensive_results: Optional["ComprehensiveResults"] = None,
    ) -> Path:
        """
        Generate complete strategy analysis report.

        Parameters
        ----------
        backtest_result : BacktestResult
            Backtest results with performance data
        output_path : str or Path
            Output file path for HTML report
        lsm_result : LSMMetricsResult, optional
            LSM metrics for position sizing analysis
        optimal_f_result : OptimalFResult, optional
            Optimal f position sizing results
        strategy_params : Dict[str, Any], optional
            Strategy configuration parameters
        title : str, optional
            Report title (defaults to "Strategy Analysis Report")
        comprehensive_results : ComprehensiveResults, optional
            5-layer validation results for enhanced analysis

        Returns
        -------
        Path
            Path to generated HTML report
        """
        if title is None:
            title = "Strategy Analysis Report"

        # Build template context
        context = self.get_default_context(title)

        # Add strategy-specific data
        context.update(
            {
                "strategy_metrics": self._extract_strategy_metrics(backtest_result),
                "equity_chart": self._create_equity_chart(backtest_result),
                "price_chart": self._create_price_chart(backtest_result, ohlc_data),  # NEW: Price chart with trades
                "drawdown_chart": self._create_drawdown_chart(backtest_result),
                "returns_chart": self._create_returns_distribution_chart(backtest_result),
                "monthly_returns_chart": self._create_monthly_returns_chart(backtest_result),
                "rolling_performance_chart": self._create_rolling_performance_chart(backtest_result),
                "trade_analysis": self._create_trade_analysis(backtest_result),
                "risk_analysis": self._create_risk_analysis(backtest_result),
                "data_info": self._extract_data_info(backtest_result),
                "strategy_params": self._format_strategy_params(strategy_params),
            }
        )

        # Add LSM dashboard if available
        if lsm_result is not None:
            context["lsm_dashboard"] = self._create_lsm_dashboard(lsm_result)

        # Add validation dashboard + OOS pooled metrics if available
        if comprehensive_results is not None:
            context.update(
                {
                    "validation_summary": self._extract_validation_summary(comprehensive_results),
                    "validation_dashboard": self._create_validation_dashboard(comprehensive_results),
                    "oos_pooled_metrics": self._extract_oos_pooled_metrics(comprehensive_results),
                }
            )

        # Generate and save report
        return self.generate_report("strategy_report.html", output_path, context)

    def _extract_strategy_metrics(self, backtest_result: BacktestResult) -> Dict[str, float]:
        """Extract key strategy metrics for summary display.

        Note: trade_returns are LOG RETURNS (from backtester using log_returns).
        - Sum of log returns = total log return
        - To convert to simple return: exp(log_return) - 1
        """
        trade_returns = backtest_result.trade_returns
        if trade_returns is None or len(trade_returns) == 0:
            return {}

        trade_returns_array = np.array(trade_returns)

        # Total return: sum of log returns, then convert to simple return
        total_log_return = float(np.sum(trade_returns_array))
        total_return = np.exp(total_log_return) - 1  # Convert to simple return for display

        # Calculate annualized return using trade data timeframe
        annual_return = 0.0
        years = 0.0
        if backtest_result.trades and len(backtest_result.trades) > 1:
            first_trade = backtest_result.trades[0]
            last_trade = backtest_result.trades[-1]
            time_diff = last_trade.exit_date - first_trade.entry_date
            years = time_diff.days / 365.25
            if years > 0:
                # Annualize using simple return
                annual_return = (1 + total_return) ** (1 / years) - 1

        # Sharpe ratio from log returns (annualized by trades per year)
        sharpe_ratio = 0.0
        if len(trade_returns_array) > 1 and years > 0:
            trades_per_year = len(trade_returns_array) / years
            mean_return = np.mean(trade_returns_array)
            std_return = np.std(trade_returns_array, ddof=1)
            if std_return > 0:
                sharpe_ratio = (mean_return / std_return) * np.sqrt(trades_per_year)

        # Max drawdown in log space: cumsum of log returns, then running max - current
        cumulative_log = np.cumsum(trade_returns_array)
        running_max_log = np.maximum.accumulate(cumulative_log)
        drawdown_log = running_max_log - cumulative_log  # Drawdown in log terms
        max_drawdown_log = float(np.max(drawdown_log)) if len(drawdown_log) > 0 else 0.0
        # Convert to simple drawdown percentage: 1 - exp(-drawdown_log)
        max_drawdown = 1 - np.exp(-max_drawdown_log)

        # Trade statistics
        winning_trades = trade_returns_array[trade_returns_array > 0]
        win_rate = len(winning_trades) / len(trade_returns_array)
        total_trades = len(trade_returns_array)

        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
            "total_trades": total_trades,
        }

    def _create_equity_chart(self, backtest_result: BacktestResult) -> str:
        """Create equity curve chart with consistent colors.

        Note: trade_returns/cumulative_returns are LOG RETURNS.
        ChartFactory expects simple returns, so we convert: exp(log_return) - 1
        """
        config = {}
        if self.strategy_color:
            config["line_color"] = self.strategy_color

        # Get cumulative log returns and convert to simple returns
        if backtest_result.cumulative_returns is None or len(backtest_result.cumulative_returns) == 0:
            equity_series = pd.Series([0.0])
        else:
            # cumulative_returns is cumsum of log returns
            # Convert to simple cumulative returns: exp(cumsum_log) - 1
            cumulative_log = backtest_result.cumulative_returns
            cumulative_simple = np.exp(cumulative_log) - 1

            # Build index from trade exit dates
            if backtest_result.trades and len(backtest_result.trades) > 0:
                exit_dates = [trade.exit_date for trade in backtest_result.trades]
                equity_series = pd.Series(cumulative_simple, index=exit_dates)
            else:
                equity_series = pd.Series(cumulative_simple)

        # Extract buy/sell timestamps from trades
        buy_timestamps = []
        sell_timestamps = []
        if backtest_result.trades:
            for trade in backtest_result.trades:
                buy_timestamps.append(trade.entry_date)
                sell_timestamps.append(trade.exit_date)

        figure = ChartFactory.create_equity_curve(
            equity_series=equity_series,
            buy_timestamps=buy_timestamps,
            sell_timestamps=sell_timestamps,
            title="Strategy Equity Curve",
            config=config,
        )
        return self.serialize_chart(figure)

    def _create_price_chart(self, backtest_result: BacktestResult, ohlc_data: Union["OHLCData", pd.DataFrame]) -> str:
        """Create price chart with trade overlays and consistent colors."""

        # Handle both OHLCData and DataFrame input
        if isinstance(ohlc_data, pd.DataFrame):
            # Direct DataFrame - already in price space
            close_prices = ohlc_data["Close"]
        else:
            # OHLCData object - need to convert to price space
            price_ohlc = ohlc_data.to_price_space()
            close_prices = price_ohlc.data["Close"]

        # Create config with strategy color if available
        config = {}
        if self.strategy_color:
            config["line_color"] = self.strategy_color

        # Extract buy/sell timestamps from trades
        buy_timestamps = []
        sell_timestamps = []

        if backtest_result.trades:
            for trade in backtest_result.trades:
                buy_timestamps.append(trade.entry_date)
                sell_timestamps.append(trade.exit_date)

        figure = ChartFactory.create_price_chart_with_trades(
            price_data=close_prices,
            buy_timestamps=buy_timestamps,
            sell_timestamps=sell_timestamps,
            title="Asset Price with Trade Signals",
            config=config,
        )
        return self.serialize_chart(figure)

    def _create_drawdown_chart(self, backtest_result: BacktestResult) -> str:
        """Create drawdown chart.

        Note: ChartFactory.create_drawdown_chart expects simple cumulative returns.
        We convert from log returns: exp(cumsum_log) - 1
        """
        if backtest_result.cumulative_returns is None or len(backtest_result.cumulative_returns) == 0:
            equity_series = pd.Series([0.0])
        else:
            cumulative_log = backtest_result.cumulative_returns
            cumulative_simple = np.exp(cumulative_log) - 1

            if backtest_result.trades and len(backtest_result.trades) > 0:
                exit_dates = [trade.exit_date for trade in backtest_result.trades]
                equity_series = pd.Series(cumulative_simple, index=exit_dates)
            else:
                equity_series = pd.Series(cumulative_simple)

        figure = ChartFactory.create_drawdown_chart(equity_series=equity_series, title="Strategy Drawdown")
        return self.serialize_chart(figure)

    def _create_returns_distribution_chart(self, backtest_result: BacktestResult) -> str:
        """Create returns distribution histogram."""
        # Use trade returns directly for distribution analysis
        if len(backtest_result.trade_returns) > 0:
            returns_series = pd.Series(backtest_result.trade_returns)
        else:
            # If no trade returns, calculate from individual trades
            if backtest_result.trades:
                trade_returns = [trade.gross_trade_return for trade in backtest_result.trades]
                returns_series = pd.Series(trade_returns)
            else:
                # No trades at all - create a minimal chart placeholder
                returns_series = pd.Series([0.0])  # Single zero return

        if len(returns_series) == 0:
            returns_series = pd.Series([0.0])  # Fallback to avoid empty series

        figure = ChartFactory.create_histogram(
            returns_series, title="Daily Returns Distribution", x_label="Daily Return", y_label="Frequency"
        )
        return self.serialize_chart(figure)

    def _create_monthly_returns_chart(self, backtest_result: BacktestResult) -> str:
        """Create monthly returns heatmap."""
        # For trade-based backtests, we need to aggregate by month
        if not backtest_result.trades:
            # No trades - create placeholder data
            monthly_returns = pd.Series([0.0], index=pd.date_range("2024-01-01", periods=1, freq="ME"))
        else:
            # Group trades by month and calculate monthly returns
            trade_data = []
            for trade in backtest_result.trades:
                trade_data.append({"date": trade.exit_date, "return": trade.gross_trade_return})

            if trade_data:
                trade_df = pd.DataFrame(trade_data)
                trade_df["date"] = pd.to_datetime(trade_df["date"])
                monthly_returns = trade_df.groupby(trade_df["date"].dt.to_period("M"))["return"].sum()
                monthly_returns.index = monthly_returns.index.to_timestamp("M")
            else:
                monthly_returns = pd.Series([0.0], index=pd.date_range("2024-01-01", periods=1, freq="ME"))

        figure = ChartFactory.create_monthly_heatmap(monthly_returns, title="Monthly Returns Heatmap")
        return self.serialize_chart(figure)

    def _create_rolling_performance_chart(self, backtest_result: BacktestResult) -> str:
        """Create rolling performance metrics chart.

        Shows cumulative simple returns over trade sequence.
        """
        if not backtest_result.trades or len(backtest_result.trades) < 3:
            dummy_data = pd.Series([0.0, 0.0, 0.0], index=pd.date_range("2024-01-01", periods=3, freq="D"))
            figure = ChartFactory.create_line_chart(
                dummy_data, title="Rolling Performance (Insufficient Data)", y_label="Performance"
            )
        else:
            # Convert cumulative log returns to simple returns for display
            if backtest_result.cumulative_returns is not None and len(backtest_result.cumulative_returns) > 0:
                cumulative_simple = np.exp(backtest_result.cumulative_returns) - 1
                exit_dates = [trade.exit_date for trade in backtest_result.trades]
                cumulative_series = pd.Series(cumulative_simple, index=exit_dates)
            else:
                cumulative_series = pd.Series([0.0])

            figure = ChartFactory.create_line_chart(
                cumulative_series, title="Cumulative Performance Over Trades", y_label="Cumulative Return"
            )
        return self.serialize_chart(figure)

    def _create_lsm_dashboard(self, lsm_result: LSMMetricsResult) -> str:
        """Create LSM metrics dashboard."""
        figure = MetricsCharts.create_lsm_dashboard(lsm_result, title="LSM Position Sizing Analysis")
        return self.serialize_chart(figure)

    def _create_trade_analysis(self, backtest_result: BacktestResult) -> Optional[Dict[str, Any]]:
        """Create trade analysis section."""
        if not backtest_result.trades or len(backtest_result.trades) == 0:
            return None

        trades_data = backtest_result.trades

        # Extract trade metrics
        trade_returns = [trade.gross_trade_return for trade in trades_data]
        trade_durations = [(trade.exit_date - trade.entry_date).days for trade in trades_data]

        if not trade_returns:
            return None

        # Trade summary statistics
        winning_trades = [r for r in trade_returns if r > 0]
        losing_trades = [r for r in trade_returns if r < 0]

        summary = {
            "Total Trades": len(trade_returns),
            "Winning Trades": len(winning_trades),
            "Losing Trades": len(losing_trades),
            "Win Rate": len(winning_trades) / len(trade_returns) if trade_returns else 0.0,
            "Average Win": np.mean(winning_trades) if winning_trades else 0.0,
            "Average Loss": np.mean(losing_trades) if losing_trades else 0.0,
            "Largest Win": max(trade_returns) if trade_returns else 0.0,
            "Largest Loss": min(trade_returns) if trade_returns else 0.0,
            "Average Duration": np.mean(trade_durations) if trade_durations else 0.0,
        }

        return {
            "summary": summary,
            "duration_chart": None,  # Could implement duration histogram
            "pnl_chart": None,  # Could implement P&L scatter plot
        }

    def _create_risk_analysis(self, backtest_result: BacktestResult) -> Optional[Dict[str, Any]]:
        """Create risk analysis section.

        Uses trade_returns (log returns) directly for risk metrics.
        Log returns are approximately normally distributed, suitable for VaR/ES.
        """
        trade_returns = backtest_result.trade_returns
        if trade_returns is None or len(trade_returns) < 10:
            return None

        returns_array = np.array(trade_returns)

        # Annualization factor based on trades per year
        years = 1.0
        if backtest_result.trades and len(backtest_result.trades) > 1:
            first_trade = backtest_result.trades[0]
            last_trade = backtest_result.trades[-1]
            time_diff = last_trade.exit_date - first_trade.entry_date
            years = time_diff.days / 365.25 if time_diff.days > 0 else 1.0
        trades_per_year = len(returns_array) / years if years > 0 else len(returns_array)

        # VaR at 95% - 5th percentile of returns
        var_95_log = np.percentile(returns_array, 5)
        var_95 = 1 - np.exp(var_95_log)  # Convert to simple return loss

        # Expected Shortfall (CVaR) - mean of returns below VaR
        tail_returns = returns_array[returns_array <= var_95_log]
        if len(tail_returns) > 0:
            es_log = np.mean(tail_returns)
            expected_shortfall = 1 - np.exp(es_log)
        else:
            expected_shortfall = var_95

        # Annualized volatility from log returns
        annual_volatility = np.std(returns_array, ddof=1) * np.sqrt(trades_per_year)

        # Downside deviation (semi-deviation of negative returns)
        downside_returns = returns_array[returns_array < 0]
        if len(downside_returns) > 1:
            downside_deviation = np.std(downside_returns, ddof=1) * np.sqrt(trades_per_year)
        else:
            downside_deviation = 0.0

        return {
            "var_95": abs(var_95),
            "expected_shortfall": abs(expected_shortfall),
            "annual_volatility": annual_volatility,
            "downside_deviation": downside_deviation,
            "risk_chart": None,
        }

    def _extract_data_info(self, backtest_result: BacktestResult) -> Optional[DataInfo]:
        """Extract data information for display."""
        # Try to get timestamps from price_data index first
        if hasattr(backtest_result, "price_data") and backtest_result.price_data is not None:
            timestamps = backtest_result.price_data.index
            if len(timestamps) > 0:
                return DataInfo(
                    start_date=pd.Timestamp(timestamps[0]) if timestamps[0] is not None else None,
                    end_date=pd.Timestamp(timestamps[-1]) if timestamps[-1] is not None else None,
                    total_periods=len(timestamps),
                    frequency="Daily",
                )

        # Fallback: extract from trade dates if available
        if backtest_result.trades and len(backtest_result.trades) > 0:
            trade_dates = []
            for trade in backtest_result.trades:
                # Ensure dates are pd.Timestamp objects
                entry_date = (
                    trade.entry_date if isinstance(trade.entry_date, pd.Timestamp) else pd.Timestamp(trade.entry_date)
                )
                exit_date = (
                    trade.exit_date if isinstance(trade.exit_date, pd.Timestamp) else pd.Timestamp(trade.exit_date)
                )
                trade_dates.extend([entry_date, exit_date])

            if trade_dates:
                trade_dates = sorted(set(trade_dates))  # Remove duplicates and sort
                return DataInfo(
                    start_date=trade_dates[0],
                    end_date=trade_dates[-1],
                    total_periods=len(trade_dates),
                    frequency="Trade-based",
                )

        # No timestamp information available
        return None

    def _format_strategy_params(self, strategy_params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Dict[str, Any]]]:
        """Format strategy parameters for display."""
        if not strategy_params:
            return None

        formatted = {}
        for param, value in strategy_params.items():
            if isinstance(value, dict) and "value" in value:
                formatted[param] = value
            else:
                formatted[param] = {"value": value, "description": "Strategy parameter"}

        return formatted

    def _extract_oos_pooled_metrics(self, comprehensive_results: "ComprehensiveResults") -> Optional[Dict[str, Any]]:
        """Compute OOS pooled metrics from walk-forward bar-level log returns.

        Returns None when:
        - comprehensive_results.walk_forward_test is None
        - oos_bar_returns_pooled is None
        - oos_bar_returns_pooled has length 0

        When data is present, returns a dict with keys:
            total_return, annual_return, max_drawdown, sharpe_ratio,
            n_oos_bars, n_oos_windows, success_rate, mean_oos_performance

        All return/drawdown values are in simple-return space (display-ready).
        Sharpe is bar-annualized (daily bars assumed, 252/yr).
        """
        wf = comprehensive_results.walk_forward_test
        if wf is None:
            return None

        r: Optional[np.ndarray] = wf.oos_bar_returns_pooled
        if r is None or len(r) == 0:
            return None

        r = np.asarray(r, dtype=float)
        n = len(r)

        # Total return: exp(sum of log returns) - 1
        total_return = float(np.exp(np.sum(r)) - 1)

        # Annual return: annualize from per-bar mean assuming 252 bars/year
        mean_r = float(np.mean(r))
        annual_return = float(np.exp(mean_r * 252) - 1)

        # Max drawdown in log space, then convert to simple
        cum = np.cumsum(r)
        peak = np.maximum.accumulate(cum)
        dd_log = float(np.max(peak - cum))
        max_drawdown = float(1 - np.exp(-dd_log))

        # Sharpe: bar-level annualized (daily, 252/yr)
        std_r = float(np.std(r, ddof=1))
        sharpe_ratio = float((mean_r / std_r) * np.sqrt(252)) if std_r > 0 else 0.0

        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe_ratio,
            "n_oos_bars": n,
            "n_oos_windows": len(wf.oos_results),
            "success_rate": wf.summary_stats.success_rate,
            "mean_oos_performance": wf.summary_stats.mean_oos_performance,
        }

    def _extract_validation_summary(self, comprehensive_results: "ComprehensiveResults") -> Dict[str, Any]:
        """Extract validation summary for template display.

        A DESCRIPTIVE layer runs no gate, so it cannot be one of the failed
        ones; it travels on its own list instead. `passed_layers/total_layers`
        still counts every executed layer, which is why it ships with the note
        explaining why the ratio cannot reach 5/5.
        """
        layer_details = comprehensive_results.get_validation_layer_details()
        failed_layers = [
            name
            for name, detail in layer_details.items()
            if not detail.passed and detail.status not in ("SKIPPED", "NOT_VALIDATABLE") and not detail.is_descriptive
        ]

        return {
            "deployment_ready": comprehensive_results.deployment_ready,
            "validation_strength": comprehensive_results.validation_strength,
            "robustness_rating": comprehensive_results.robustness_rating,
            "overall_score": comprehensive_results.overall_score,
            "failed_layers": failed_layers,
            "descriptive_layers": [name for name, detail in layer_details.items() if detail.is_descriptive],
            "total_layers": len(
                [d for name, d in layer_details.items() if d.status != "SKIPPED" and name != "optional_monkey_test"]
            ),
            "passed_layers": len(
                [d for name, d in layer_details.items() if d.passed and name != "optional_monkey_test"]
            ),
            "layers_passed_note": LAYERS_PASSED_NOTE,
        }

    def _create_validation_dashboard(self, comprehensive_results: "ComprehensiveResults") -> str:
        """Create validation dashboard chart."""
        figure = ValidationCharts.create_5_layer_dashboard(comprehensive_results)
        return self.serialize_chart(figure)
