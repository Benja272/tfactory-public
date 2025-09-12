"""
Strategy report generator using Jinja2 templates.

Generates comprehensive HTML reports for trading strategy analysis including
equity curves, performance metrics, risk analysis, and trade statistics.
"""

from typing import Dict, Any, Optional, Union, TYPE_CHECKING
from pathlib import Path
import pandas as pd
import numpy as np

from src.visualization.generators.base_generator import BaseGenerator
from src.visualization.core.chart_factory import ChartFactory
from src.visualization.charts.metrics_charts import MetricsCharts
from src.visualization.charts.validation_charts import ValidationCharts

if TYPE_CHECKING:
    from src.preprocessing import OHLCData
    from src.core.result_types.tester_results import ComprehensiveResults
from src.core.result_types.backtest_results import BacktestResult, DataInfo
from src.core.result_types.metrics_results import LSMMetricsResult
from src.core.result_types.position_sizing_results import OptimalFResult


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
        ohlc_data: Union['OHLCData', pd.DataFrame],
        lsm_result: Optional[LSMMetricsResult] = None,
        optimal_f_result: Optional[OptimalFResult] = None,
        strategy_params: Optional[Dict[str, Any]] = None,
        title: Optional[str] = None,
        comprehensive_results: Optional['ComprehensiveResults'] = None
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
        context.update({
            'strategy_metrics': self._extract_strategy_metrics(backtest_result),
            'equity_chart': self._create_equity_chart(backtest_result),
            'price_chart': self._create_price_chart(backtest_result, ohlc_data),  # NEW: Price chart with trades
            'drawdown_chart': self._create_drawdown_chart(backtest_result),
            'returns_chart': self._create_returns_distribution_chart(backtest_result),
            'monthly_returns_chart': self._create_monthly_returns_chart(backtest_result),
            'rolling_performance_chart': self._create_rolling_performance_chart(backtest_result),
            'trade_analysis': self._create_trade_analysis(backtest_result),
            'risk_analysis': self._create_risk_analysis(backtest_result),
            'data_info': self._extract_data_info(backtest_result),
            'strategy_params': self._format_strategy_params(strategy_params)
        })
        
        # Add LSM dashboard if available
        if lsm_result is not None:
            context['lsm_dashboard'] = self._create_lsm_dashboard(lsm_result)
        
        # Add validation dashboard if available
        if comprehensive_results is not None:
            context.update({
                'validation_summary': self._extract_validation_summary(comprehensive_results),
                'validation_dashboard': self._create_validation_dashboard(comprehensive_results)
            })
        
        # Generate and save report
        return self.generate_report('strategy_report.html', output_path, context)
    
    def _extract_strategy_metrics(self, backtest_result: BacktestResult) -> Dict[str, float]:
        """Extract key strategy metrics for summary display."""
        if backtest_result.cumulative_returns is None or len(backtest_result.cumulative_returns) == 0:
            return {}
        
        returns_series = backtest_result.to_series()
        daily_returns = returns_series.pct_change().dropna()
        
        # Calculate basic metrics
        # Use total_return directly from backtest_result instead of recalculating incorrectly
        total_return = backtest_result.total_return
        
        # Calculate annualized return properly using trade data timeframe
        if backtest_result.trades and len(backtest_result.trades) > 1:
            # Calculate actual time period from first to last trade
            first_trade = backtest_result.trades[0]
            last_trade = backtest_result.trades[-1]
            time_diff = last_trade.exit_date - first_trade.entry_date
            years = time_diff.days / 365.25
            annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
        else:
            annual_return = 0.0
        
        # Sharpe ratio (assuming 252 trading days)
        if len(daily_returns) > 1:
            sharpe_ratio = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
        else:
            sharpe_ratio = 0.0
        
        # Max drawdown
        cumulative = returns_series
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Trade statistics
        if backtest_result.trades and len(backtest_result.trades) > 0:
            trade_returns = [trade.gross_trade_return for trade in backtest_result.trades]
            winning_trades = [r for r in trade_returns if r > 0]
            win_rate = len(winning_trades) / len(trade_returns) if trade_returns else 0.0
            total_trades = len(trade_returns)
        else:
            win_rate = 0.0
            total_trades = 0
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': abs(max_drawdown),
            'win_rate': win_rate,
            'total_trades': total_trades
        }
    
    def _create_equity_chart(self, backtest_result: BacktestResult) -> str:
        """Create equity curve chart with consistent colors."""
        # Create config with strategy color if available
        config = {}
        if self.strategy_color:
            config['line_color'] = self.strategy_color
        
        # Extract equity series
        equity_series = backtest_result.to_series()
        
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
            config=config
        )
        return self.serialize_chart(figure)
    
    def _create_price_chart(self, backtest_result: BacktestResult, ohlc_data: Union['OHLCData', pd.DataFrame]) -> str:
        """Create price chart with trade overlays and consistent colors."""
        
        # Handle both OHLCData and DataFrame input
        if isinstance(ohlc_data, pd.DataFrame):
            # Direct DataFrame - already in price space
            close_prices = ohlc_data['Close']
        else:
            # OHLCData object - need to convert to price space
            price_ohlc = ohlc_data.to_price_space()
            close_prices = price_ohlc.data['Close']
        
        # Create config with strategy color if available
        config = {}
        if self.strategy_color:
            config['line_color'] = self.strategy_color
        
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
            config=config
        )
        return self.serialize_chart(figure)
    
    def _create_drawdown_chart(self, backtest_result: BacktestResult) -> str:
        """Create drawdown chart."""
        # Extract equity series for drawdown calculation
        equity_series = backtest_result.to_series()
        
        figure = ChartFactory.create_drawdown_chart(
            equity_series=equity_series,
            title="Strategy Drawdown"
        )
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
            returns_series,
            title="Daily Returns Distribution",
            x_label="Daily Return",
            y_label="Frequency"
        )
        return self.serialize_chart(figure)
    
    def _create_monthly_returns_chart(self, backtest_result: BacktestResult) -> str:
        """Create monthly returns heatmap."""
        # For trade-based backtests, we need to aggregate by month
        if not backtest_result.trades:
            # No trades - create placeholder data
            monthly_returns = pd.Series([0.0], index=pd.date_range('2024-01-01', periods=1, freq='ME'))
        else:
            # Group trades by month and calculate monthly returns
            trade_data = []
            for trade in backtest_result.trades:
                trade_data.append({
                    'date': trade.exit_date,
                    'return': trade.gross_trade_return
                })
            
            if trade_data:
                trade_df = pd.DataFrame(trade_data)
                trade_df['date'] = pd.to_datetime(trade_df['date'])
                monthly_returns = trade_df.groupby(trade_df['date'].dt.to_period('M'))['return'].sum()
                monthly_returns.index = monthly_returns.index.to_timestamp('M')
            else:
                monthly_returns = pd.Series([0.0], index=pd.date_range('2024-01-01', periods=1, freq='ME'))
        
        figure = ChartFactory.create_monthly_heatmap(
            monthly_returns,
            title="Monthly Returns Heatmap"
        )
        return self.serialize_chart(figure)
    
    def _create_rolling_performance_chart(self, backtest_result: BacktestResult) -> str:
        """Create rolling performance metrics chart."""
        # For trade-based data, rolling metrics don't make much sense
        # Instead, show cumulative performance over time
        if not backtest_result.trades or len(backtest_result.trades) < 3:
            # Create a simple placeholder chart
            dummy_data = pd.Series([0.0, 0.0, 0.0], 
                                 index=pd.date_range('2024-01-01', periods=3, freq='D'))
            figure = ChartFactory.create_line_chart(
                dummy_data,
                title="Rolling Performance (Insufficient Data)",
                y_label="Performance"
            )
        else:
            # Show cumulative returns over trade sequence
            cumulative_series = backtest_result.to_series()
            figure = ChartFactory.create_line_chart(
                cumulative_series,
                title="Cumulative Performance Over Trades",
                y_label="Cumulative Return"
            )
        return self.serialize_chart(figure)
    
    def _create_lsm_dashboard(self, lsm_result: LSMMetricsResult) -> str:
        """Create LSM metrics dashboard."""
        figure = MetricsCharts.create_lsm_dashboard(
            lsm_result,
            title="LSM Position Sizing Analysis"
        )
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
            'Total Trades': len(trade_returns),
            'Winning Trades': len(winning_trades),
            'Losing Trades': len(losing_trades),
            'Win Rate': len(winning_trades) / len(trade_returns) if trade_returns else 0.0,
            'Average Win': np.mean(winning_trades) if winning_trades else 0.0,
            'Average Loss': np.mean(losing_trades) if losing_trades else 0.0,
            'Largest Win': max(trade_returns) if trade_returns else 0.0,
            'Largest Loss': min(trade_returns) if trade_returns else 0.0,
            'Average Duration': np.mean(trade_durations) if trade_durations else 0.0
        }
        
        return {
            'summary': summary,
            'duration_chart': None,  # Could implement duration histogram
            'pnl_chart': None       # Could implement P&L scatter plot
        }
    
    def _create_risk_analysis(self, backtest_result: BacktestResult) -> Optional[Dict[str, Any]]:
        """Create risk analysis section."""
        returns_series = backtest_result.to_series().pct_change().dropna()
        
        if len(returns_series) < 30:  # Need sufficient data
            return None
        
        # Calculate risk metrics
        var_95 = returns_series.quantile(0.05)  # 5th percentile for 95% VaR
        expected_shortfall = returns_series[returns_series <= var_95].mean()
        annual_volatility = returns_series.std() * np.sqrt(252)
        downside_returns = returns_series[returns_series < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0.0
        
        return {
            'var_95': abs(var_95),
            'expected_shortfall': abs(expected_shortfall),
            'annual_volatility': annual_volatility,
            'downside_deviation': downside_deviation,
            'risk_chart': None  # Could implement risk metrics chart
        }
        
    
    def _extract_data_info(self, backtest_result: BacktestResult) -> Optional[DataInfo]:
        """Extract data information for display."""
        # Try to get timestamps from price_data index first
        if hasattr(backtest_result, 'price_data') and backtest_result.price_data is not None:
            timestamps = backtest_result.price_data.index
            if len(timestamps) > 0:
                return DataInfo(
                    start_date=pd.Timestamp(timestamps[0]) if timestamps[0] is not None else None,
                    end_date=pd.Timestamp(timestamps[-1]) if timestamps[-1] is not None else None,
                    total_periods=len(timestamps),
                    frequency='Daily'
                )
        
        # Fallback: extract from trade dates if available
        if backtest_result.trades and len(backtest_result.trades) > 0:
            trade_dates = []
            for trade in backtest_result.trades:
                # Ensure dates are pd.Timestamp objects
                entry_date = trade.entry_date if isinstance(trade.entry_date, pd.Timestamp) else pd.Timestamp(trade.entry_date)
                exit_date = trade.exit_date if isinstance(trade.exit_date, pd.Timestamp) else pd.Timestamp(trade.exit_date)
                trade_dates.extend([entry_date, exit_date])
            
            if trade_dates:
                trade_dates = sorted(set(trade_dates))  # Remove duplicates and sort
                return DataInfo(
                    start_date=trade_dates[0],
                    end_date=trade_dates[-1],
                    total_periods=len(trade_dates),
                    frequency='Trade-based'
                )
        
        # No timestamp information available
        return None
    
    def _format_strategy_params(self, strategy_params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Dict[str, Any]]]:
        """Format strategy parameters for display."""
        if not strategy_params:
            return None
        
        formatted = {}
        for param, value in strategy_params.items():
            if isinstance(value, dict) and 'value' in value:
                formatted[param] = value
            else:
                formatted[param] = {
                    'value': value,
                    'description': 'Strategy parameter'
                }
        
        return formatted
    
    def _extract_validation_summary(self, comprehensive_results: 'ComprehensiveResults') -> Dict[str, Any]:
        """Extract validation summary for template display."""
        layer_details = comprehensive_results.get_validation_layer_details()
        failed_layers = [
            name for name, detail in layer_details.items() 
            if not detail.passed and detail.status != "SKIPPED"
        ]
        
        return {
            'deployment_ready': comprehensive_results.deployment_ready,
            'validation_strength': comprehensive_results.validation_strength,
            'robustness_rating': comprehensive_results.robustness_rating,
            'overall_score': comprehensive_results.overall_score,
            'failed_layers': failed_layers,
            'total_layers': len([d for d in layer_details.values() if d.status != "SKIPPED"]),
            'passed_layers': len([d for d in layer_details.values() if d.passed])
        }
    
    def _create_validation_dashboard(self, comprehensive_results: 'ComprehensiveResults') -> str:
        """Create validation dashboard chart."""
        figure = ValidationCharts.create_5_layer_dashboard(comprehensive_results)
        return self.serialize_chart(figure)