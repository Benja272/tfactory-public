"""
Strategy Comparison Report Generator

Generates comprehensive comparison reports for multiple trading strategies
on the same data source with cross-references and detailed analysis.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.backtest import Backtester
from src.core.data_fetcher import DataFetcher
from src.core.result_types.backtest_results import DetailedBacktestResult
from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult
from src.logger_instance import validation_logger
from src.preprocessing import OHLCData
from src.visualization.generators.base_generator import BaseGenerator
from src.visualization.generators.strategy_generator import StrategyReportGenerator


class StrategyComparisonConfig:
    """Configuration for strategy comparison analysis."""

    def __init__(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        initial_capital: float = 100000.0,
        position_size_pct: float = 0.20,
        slippage: float = 0.001,
        commission: float = 0.001,
        commission_type: str = "percentage",
    ):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.slippage = slippage
        self.commission = commission
        self.commission_type = commission_type


class StrategyResult:
    """Container for individual strategy results."""

    def __init__(
        self,
        name: str,
        strategy_class: type,
        parameters: Dict[str, Any],
        backtest_result: DetailedBacktestResult,
        lsm_result: Optional[VinceDrawdownRiskResult] = None,
    ):
        self.name = name
        self.strategy_class = strategy_class
        self.parameters = parameters
        self.backtest_result = backtest_result
        self.lsm_result = lsm_result


@dataclass(frozen=True)
class ComparisonReportPaths:
    """Paths of the reports written by a comparison analysis."""

    dashboard: Path
    detailed: Path
    individual: Dict[str, Path]  # strategy name -> report path


@dataclass(frozen=True)
class ComparisonDataInfo:
    """Description of the market data a comparison ran on."""

    symbol: str
    start_date: date
    end_date: date
    total_periods: int
    price_range: Tuple[float, float]


@dataclass(frozen=True)
class ComparisonAnalysisResult:
    """Everything produced by `ComparisonReportGenerator.analyze_strategies`."""

    strategy_results: List[StrategyResult]
    comparison_metrics: Dict[str, Any]
    report_paths: ComparisonReportPaths
    data_info: ComparisonDataInfo


class ComparisonReportGenerator(BaseGenerator):
    """
    Generator for multi-strategy comparison reports.

    Creates comprehensive comparison analysis across multiple strategies
    on the same data source with cross-referenced HTML reports.
    """

    # Default color palette for strategy visualization
    DEFAULT_COLORS = [
        "#1f77b4",  # Blue
        "#ff7f0e",  # Orange
        "#2ca02c",  # Green
        "#d62728",  # Red
        "#9467bd",  # Purple
        "#8c564b",  # Brown
        "#e377c2",  # Pink
        "#7f7f7f",  # Gray
        "#bcbd22",  # Olive
        "#17becf",  # Cyan
    ]

    def __init__(self, template_dir: Optional[str] = None):
        super().__init__(template_dir)
        self.data_fetcher = DataFetcher()
        self.strategy_colors = {}  # Map strategy names to colors

    def analyze_strategies(
        self,
        config: StrategyComparisonConfig,
        strategies: List[Dict[str, Any]],
        output_dir: Union[str, Path] = "comparison_reports",
    ) -> ComparisonAnalysisResult:
        """
        Analyze multiple strategies and generate comparison reports.

        Parameters
        ----------
        config : StrategyComparisonConfig
            Configuration for the comparison analysis
        strategies : List[Dict[str, Any]]
            List of strategy configurations, each containing:
            - 'name': Strategy display name
            - 'class': Strategy class
            - 'parameters': Strategy parameters dict
        output_dir : str or Path
            Output directory for generated reports

        Returns
        -------
        ComparisonAnalysisResult
            Analysis results and report paths
        """
        validation_logger.log_progress(f"Strategy Comparison Analysis for {config.symbol}")
        validation_logger.log_progress(f"Period: {config.start_date} to {config.end_date}")
        validation_logger.log_progress(f"Initial Capital: ${config.initial_capital:,.2f}")
        validation_logger.log_progress("=" * 60)

        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Fetch data using OHLCData everywhere
        validation_logger.log_progress("\n1. Fetching Market Data...")
        ohlc_data = self.data_fetcher.get_historical(
            symbol=config.symbol,
            start=config.start_date,
            end=config.end_date,
            return_ohlc_data=True,  # Use OHLCData
            log_space=True,  # Default to log space for performance
        )

        # Validate we got proper OHLCData
        if not isinstance(ohlc_data, type(ohlc_data)) or not hasattr(ohlc_data, "data"):
            raise ValueError(f"Expected OHLCData from data fetcher, got {type(ohlc_data)}")

        if len(ohlc_data) == 0:
            raise ValueError(f"No data available for {config.symbol} in the specified period")

        # Use OHLCData's efficient log returns computation
        log_returns = ohlc_data.compute_log_returns()

        # Get price space data for display
        price_space_data = ohlc_data.to_price_space()
        validation_logger.log_progress(f"Fetched {len(ohlc_data)} days of data")
        validation_logger.log_progress(
            f"Price range: ${price_space_data['Close'].min():.2f} - ${price_space_data['Close'].max():.2f}"
        )

        # Run strategy analysis
        validation_logger.log_progress("\n2. Running Strategy Analysis...")
        strategy_results = self._run_strategies(strategies, ohlc_data, log_returns, config)

        # Generate comparison metrics
        validation_logger.log_progress("\n3. Computing Comparison Metrics...")
        comparison_metrics = self._compute_comparison_metrics(strategy_results)

        # Generate reports
        validation_logger.log_progress("\n4. Generating Reports...")
        report_paths = self._generate_reports(strategy_results, comparison_metrics, ohlc_data, config, output_path)

        return ComparisonAnalysisResult(
            strategy_results=strategy_results,
            comparison_metrics=comparison_metrics,
            report_paths=report_paths,
            data_info=ComparisonDataInfo(
                symbol=config.symbol,
                start_date=config.start_date,
                end_date=config.end_date,
                total_periods=len(ohlc_data),
                price_range=(price_space_data["Close"].min(), price_space_data["Close"].max()),
            ),
        )

    def _run_strategies(
        self,
        strategies: List[Dict[str, Any]],
        ohlc_data: "OHLCData",
        log_returns: pd.Series,
        config: StrategyComparisonConfig,
    ) -> List[StrategyResult]:
        """Run backtest analysis for all strategies."""
        results = []

        # Setup backtester
        backtester = Backtester(
            initial_capital=config.initial_capital,
            estimated_trade_size_pct=config.position_size_pct,
            slippage=config.slippage,
            commission=config.commission,
            commission_type=config.commission_type,
            dynamic_stepping=True,
        )

        for i, strategy_config in enumerate(strategies):
            validation_logger.log_progress(f"Testing {strategy_config['name']}...")

            # Assign color to strategy (either from config or default palette)
            strategy_color = strategy_config.get("color", self.DEFAULT_COLORS[i % len(self.DEFAULT_COLORS)])
            self.strategy_colors[strategy_config["name"]] = strategy_color

            # Initialize strategy with color
            strategy = strategy_config["class"](strategy_config["parameters"], color=strategy_color)

            # Generate signals using price space data for strategy calculations
            price_space_data = ohlc_data.to_price_space()
            signals = strategy.generate_signals(price_space_data.data)
            total_signals = signals.abs().sum()
            validation_logger.log_progress(f"Generated {total_signals} total signals")

            # Run backtest
            [matrix_result] = backtester.run_backtest(signals.to_frame(name=strategy_config["name"]), log_returns)
            backtest_result = DetailedBacktestResult.from_parts(matrix_result, backtester.extract_trades([0])[0])

            # F7-c batch item d: this block called vince_drawdown_risk with
            # non-existent kwargs (trade_returns=, max_f=) and was permanently
            # dead behind its own except Exception. No LSM computation ever ran
            # here; removed rather than fixed to call the real signature, since
            # no caller of this generator has ever needed lsm_result populated.
            lsm_result = None

            # Create result
            result = StrategyResult(
                name=strategy_config["name"],
                strategy_class=strategy_config["class"],
                parameters=strategy_config["parameters"],
                backtest_result=backtest_result,
                lsm_result=lsm_result,
            )
            results.append(result)

            # Log performance (convert log return to simple return for display)
            total_return_pct = (np.exp(backtest_result.total_return) - 1) * 100
            validation_logger.log_progress(f"Total Return: {total_return_pct:.2f}%")
            validation_logger.log_progress(f"Total Trades: {backtest_result.num_trades}")

        return results

    def _compute_comparison_metrics(self, strategy_results: List[StrategyResult]) -> Dict[str, Any]:
        """Compute comparative metrics across strategies."""
        metrics = {}

        # Extract key metrics for each strategy
        # Note: trade_returns are LOG RETURNS from backtester
        strategy_metrics = {}
        for result in strategy_results:
            br = result.backtest_result
            trade_returns_array = np.array(br.trade_returns) if br.trade_returns is not None else np.array([])

            if len(trade_returns_array) == 0:
                strategy_metrics[result.name] = {
                    "total_return": 0.0,
                    "annual_return": 0.0,
                    "sharpe_ratio": 0.0,
                    "max_drawdown": 0.0,
                    "win_rate": 0.0,
                    "total_trades": 0,
                    "total_commission": 0.0,
                    "total_slippage": 0.0,
                }
                continue

            # Total return: convert log sum to simple return
            total_log_return = float(np.sum(trade_returns_array))
            total_return = np.exp(total_log_return) - 1

            # Annualized return
            years = 1.0
            if br.trades and len(br.trades) > 1:
                time_diff = br.trades[-1].exit_date - br.trades[0].entry_date
                years = time_diff.days / 365.25 if time_diff.days > 0 else 1.0
            annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0

            # Sharpe ratio from log returns
            trades_per_year = len(trade_returns_array) / years if years > 0 else len(trade_returns_array)
            mean_ret = np.mean(trade_returns_array)
            std_ret = np.std(trade_returns_array, ddof=1)
            sharpe_ratio = (mean_ret / std_ret) * np.sqrt(trades_per_year) if std_ret > 0 else 0.0

            # Max drawdown in log space
            cumulative_log = np.cumsum(trade_returns_array)
            running_max_log = np.maximum.accumulate(cumulative_log)
            drawdown_log = running_max_log - cumulative_log
            max_drawdown_log = float(np.max(drawdown_log)) if len(drawdown_log) > 0 else 0.0
            max_drawdown = 1 - np.exp(-max_drawdown_log)

            # Win rate
            win_rate = len(trade_returns_array[trade_returns_array > 0]) / len(trade_returns_array)

            strategy_metrics[result.name] = {
                "total_return": total_return,
                "annual_return": annual_return,
                "sharpe_ratio": sharpe_ratio,
                "max_drawdown": max_drawdown,
                "win_rate": win_rate,
                "total_trades": br.num_trades,
                "total_commission": br.total_commission_costs,
                "total_slippage": br.total_slippage_costs,
            }

        metrics["individual_metrics"] = strategy_metrics

        # Ranking analysis
        metrics["rankings"] = self._compute_rankings(strategy_metrics)

        # Correlation analysis
        metrics["correlations"] = self._compute_correlations(strategy_results)

        return metrics

    def _calculate_annual_return(self, backtest_result: DetailedBacktestResult, daily_returns: pd.Series) -> float:
        """Calculate annualized return from log return total.

        backtest_result.total_return is a sum of log returns.
        Annualized simple return = exp(total_log_return / years) - 1
        """
        if len(daily_returns) == 0:
            return 0.0

        total_days = len(daily_returns)
        years = total_days / 252.0  # Approximate trading days per year

        if years > 0:
            return np.exp(backtest_result.total_return / years) - 1
        else:
            return np.exp(backtest_result.total_return) - 1

    def _compute_rankings(self, strategy_metrics: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, int]]:
        """Compute rankings for each metric across strategies."""
        if not strategy_metrics:
            return {}

        rankings = {}
        metric_names = list(next(iter(strategy_metrics.values())).keys())

        for metric in metric_names:
            # Get values for this metric
            values = [(name, metrics[metric]) for name, metrics in strategy_metrics.items()]

            # Sort based on metric (higher is better for most metrics)
            if metric in ["max_drawdown", "total_commission", "total_slippage"]:
                # Lower is better for these metrics
                values.sort(key=lambda x: x[1])
            else:
                # Higher is better
                values.sort(key=lambda x: x[1], reverse=True)

            # Assign rankings
            rankings[metric] = {name: rank + 1 for rank, (name, _) in enumerate(values)}

        return rankings

    def _compute_correlations(self, strategy_results: List[StrategyResult]) -> Dict[str, Any]:
        """Compute correlation analysis between strategies.

        Uses trade_returns (log returns) directly for correlation.
        """
        if len(strategy_results) < 2:
            return {}

        # Get trade returns for each strategy (log returns)
        return_series = {}
        for result in strategy_results:
            br = result.backtest_result
            if br.trade_returns is not None and len(br.trade_returns) > 0:
                # Use trade exit dates as index
                if br.trades and len(br.trades) == len(br.trade_returns):
                    exit_dates = [trade.exit_date for trade in br.trades]
                    return_series[result.name] = pd.Series(br.trade_returns, index=exit_dates)
                else:
                    return_series[result.name] = pd.Series(br.trade_returns)

        if len(return_series) < 2:
            return {}

        # Create correlation matrix - align by date where possible
        df = pd.DataFrame(return_series)
        correlation_matrix = df.corr()

        # Get upper triangle values for average
        upper_tri = correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)]
        avg_corr = float(np.nanmean(upper_tri)) if len(upper_tri) > 0 else 0.0

        return {"correlation_matrix": correlation_matrix.to_dict(), "average_correlation": avg_corr}

    def _generate_reports(
        self,
        strategy_results: List[StrategyResult],
        comparison_metrics: Dict[str, Any],
        ohlc_data: "OHLCData",
        config: StrategyComparisonConfig,
        output_path: Path,
    ) -> ComparisonReportPaths:
        """Generate all comparison reports."""
        # 1. Generate main comparison dashboard
        dashboard_path = output_path / "strategy_comparison_dashboard.html"
        self._generate_comparison_dashboard(strategy_results, comparison_metrics, config, dashboard_path)

        # 2. Generate individual strategy reports with cross-references
        individual_paths = {}
        for result in strategy_results:
            safe_name = result.name.lower().replace(" ", "_").replace("-", "_")
            individual_path = output_path / f"strategy_{safe_name}.html"

            self._generate_individual_strategy_report(
                result,
                ohlc_data,
                config,
                individual_path,
                other_strategies=[r.name for r in strategy_results if r != result],
            )
            individual_paths[result.name] = individual_path

        # 3. Generate detailed comparison report
        detailed_path = output_path / "detailed_comparison.html"
        self._generate_detailed_comparison_report(
            strategy_results, comparison_metrics, ohlc_data, config, detailed_path
        )

        validation_logger.log_progress(f"Generated reports in {output_path}")
        validation_logger.log_progress(f"Main dashboard: {dashboard_path.name}")
        validation_logger.log_progress(f"Individual reports: {len(individual_paths)}")
        validation_logger.log_progress(f"Detailed comparison: {detailed_path.name}")

        return ComparisonReportPaths(
            dashboard=dashboard_path,
            detailed=detailed_path,
            individual=individual_paths,
        )

    def _generate_comparison_dashboard(
        self,
        strategy_results: List[StrategyResult],
        comparison_metrics: Dict[str, Any],
        config: StrategyComparisonConfig,
        output_path: Path,
    ):
        """Generate main comparison dashboard."""
        # Create comparison charts
        performance_chart = self._create_performance_comparison_chart(strategy_results)
        metrics_chart = self._create_metrics_comparison_chart(comparison_metrics)

        # Build context
        context = self.get_default_context(
            title=f"Strategy Comparison Dashboard - {config.symbol}",
            subtitle=f"Performance comparison from {config.start_date} to {config.end_date}",
        )

        context.update(
            {
                "symbol": config.symbol,
                "start_date": config.start_date,
                "end_date": config.end_date,
                "strategy_count": len(strategy_results),
                "strategies": [{"name": r.name, "params": r.parameters} for r in strategy_results],
                "performance_chart": self.serialize_chart(performance_chart),
                "metrics_chart": self.serialize_chart(metrics_chart),
                "comparison_metrics": comparison_metrics,
                "config": config,
            }
        )

        # Generate report (you would need to create this template)
        html_content = self._create_dashboard_html(context)
        self.save_html(html_content, output_path)

    def _create_performance_comparison_chart(self, strategy_results: List[StrategyResult]) -> go.Figure:
        """Create performance comparison chart with consistent colors.

        Converts cumulative log returns to simple returns for display.
        """
        fig = go.Figure()

        for result in strategy_results:
            br = result.backtest_result

            # Convert cumulative log returns to simple returns
            if br.cumulative_returns is not None and len(br.cumulative_returns) > 0:
                cumulative_simple = np.exp(br.cumulative_returns) - 1
                equity_pct = cumulative_simple * 100

                # Build index from trade exit dates
                if br.trades and len(br.trades) == len(br.cumulative_returns):
                    exit_dates = [trade.exit_date for trade in br.trades]
                    index = exit_dates
                else:
                    index = range(len(cumulative_simple))
            else:
                equity_pct = [0.0]
                index = [0]

            strategy_color = self.strategy_colors.get(result.name, "#1f77b4")

            fig.add_trace(
                go.Scatter(
                    x=index,
                    y=equity_pct,
                    mode="lines",
                    name=result.name,
                    line=dict(width=2, color=strategy_color),
                    hovertemplate=f"<b>{result.name}</b><br>"
                    + "<b>Date:</b> %{x}<br>"
                    + "<b>Return:</b> %{y:.2f}%<br>"
                    + "<extra></extra>",
                )
            )

        fig.update_layout(
            title="Strategy Performance Comparison",
            xaxis_title="Date",
            yaxis_title="Cumulative Return (%)",
            width=1200,
            height=600,
            template="plotly_white",
            hovermode="x unified",
        )

        return fig

    def _create_metrics_comparison_chart(self, comparison_metrics: Dict[str, Any]) -> go.Figure:
        """Create metrics comparison bar chart with consistent strategy colors."""
        individual_metrics = comparison_metrics.get("individual_metrics", {})
        if not individual_metrics:
            return go.Figure()

        strategies = list(individual_metrics.keys())
        metrics = ["total_return", "sharpe_ratio", "win_rate", "max_drawdown"]

        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=["Total Return (%)", "Sharpe Ratio", "Win Rate (%)", "Max Drawdown (%)"],
            specs=[[{"secondary_y": False}, {"secondary_y": False}], [{"secondary_y": False}, {"secondary_y": False}]],
        )

        for i, metric in enumerate(metrics):
            row = (i // 2) + 1
            col = (i % 2) + 1

            values = [individual_metrics[strategy][metric] for strategy in strategies]

            # Convert to percentages for display
            if metric in ["total_return", "win_rate", "max_drawdown"]:
                values = [v * 100 for v in values]

            # Use consistent strategy colors for each bar
            bar_colors = [self.strategy_colors.get(strategy, "#1f77b4") for strategy in strategies]

            fig.add_trace(
                go.Bar(x=strategies, y=values, name=metric, marker_color=bar_colors, showlegend=False), row=row, col=col
            )

        fig.update_layout(title="Strategy Metrics Comparison", width=1200, height=800, template="plotly_white")

        return fig

    def _generate_individual_strategy_report(
        self,
        result: StrategyResult,
        ohlc_data: "OHLCData",
        config: StrategyComparisonConfig,
        output_path: Path,
        other_strategies: List[str],
    ):
        """Generate individual strategy report with cross-references and consistent colors."""
        # Use the existing StrategyReportGenerator with price space data
        # Create a custom generator that uses consistent colors
        generator = StrategyReportGenerator()
        price_space_data = ohlc_data.to_price_space()

        # Get the strategy color for consistent visualization
        strategy_color = self.strategy_colors.get(result.name, "#1f77b4")

        # Store the color in the generator for use in chart creation
        generator.strategy_color = strategy_color

        generator.generate_strategy_report(
            backtest_result=result.backtest_result,
            output_path=str(output_path),
            ohlc_data=price_space_data.data,  # Pass DataFrame for compatibility
            lsm_result=result.lsm_result,
            title=f"{result.name} Strategy Analysis",
            strategy_params=result.parameters,
        )

    def _generate_detailed_comparison_report(
        self,
        strategy_results: List[StrategyResult],
        comparison_metrics: Dict[str, Any],
        ohlc_data: "OHLCData",
        config: StrategyComparisonConfig,
        output_path: Path,
    ):
        """Generate detailed comparison report."""
        # Create detailed analysis charts and tables
        context = self.get_default_context(
            title=f"Detailed Strategy Comparison - {config.symbol}",
            subtitle="Comprehensive analysis and cross-strategy insights",
        )

        # Add detailed comparison context
        context.update(
            {
                "strategy_results": strategy_results,
                "comparison_metrics": comparison_metrics,
                "symbol": config.symbol,
                "config": config,
            }
        )

        # Generate detailed HTML (you would create this template)
        html_content = self._create_detailed_comparison_html(context)
        self.save_html(html_content, output_path)

    def _create_dashboard_html(self, context: Dict[str, Any]) -> str:
        """Create dashboard HTML content."""
        # This is a simplified version - you would create a proper template
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{context["title"]}</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ text-align: center; margin-bottom: 30px; }}
                .chart-container {{ margin: 20px 0; }}
                .strategy-list {{ display: flex; flex-wrap: wrap; gap: 10px; }}
                .strategy-card {{ background: #f5f5f5; padding: 10px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{context["title"]}</h1>
                <p>{context["subtitle"]}</p>
                <p><strong>Strategies Compared:</strong> {context["strategy_count"]}</p>
            </div>

            <div class="chart-container">
                <h2>Performance Comparison</h2>
                {context["performance_chart"]}
            </div>

            <div class="chart-container">
                <h2>Metrics Comparison</h2>
                {context["metrics_chart"]}
            </div>

            <div class="strategy-list">
                <h2>Strategies Analyzed</h2>
                {"".join([f'<div class="strategy-card"><strong>{s["name"]}</strong><br>Params: {s["params"]}</div>' for s in context["strategies"]])}
            </div>
        </body>
        </html>
        """

    def _create_detailed_comparison_html(self, context: Dict[str, Any]) -> str:
        """Create detailed comparison HTML content."""
        # Simplified version - you would create a comprehensive template
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{context["title"]}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .metrics-table {{ width: 100%; border-collapse: collapse; }}
                .metrics-table th, .metrics-table td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
                .metrics-table th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <h1>{context["title"]}</h1>
            <p>Detailed comparison analysis for {context["symbol"]}</p>

            <h2>Strategy Performance Summary</h2>
            <table class="metrics-table">
                <tr>
                    <th>Strategy</th>
                    <th>Total Return</th>
                    <th>Sharpe Ratio</th>
                    <th>Max Drawdown</th>
                    <th>Win Rate</th>
                </tr>
                {"".join([f"<tr><td>{result.name}</td><td>{(np.exp(result.backtest_result.total_return) - 1) * 100:.2f}%</td><td>-</td><td>-</td><td>-</td></tr>" for result in context["strategy_results"]])}
            </table>
        </body>
        </html>
        """
