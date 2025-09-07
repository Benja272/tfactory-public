"""
Phase 1: In-Sample Optimization Report Generator

Generates detailed HTML reports for Phase 1 optimization results including:
- Parameter optimization surface plots and heatmaps
- Optimization convergence analysis  
- Parameter sensitivity analysis
- Best parameter backtest with trades
- Asset price chart with trade signals
"""

from typing import Dict, Any, Optional, Union, List, TYPE_CHECKING
from pathlib import Path
import pandas as pd
import numpy as np

from .base_phase_generator import BasePhaseGenerator
from src.visualization.core.chart_factory import ChartFactory
from src.visualization.charts.metrics_charts import MetricsCharts

if TYPE_CHECKING:
    from src.preprocessing import OHLCData
    from src.core.result_types.optimization_results import OptimizationResult
    from src.core.result_types.backtest_results import BacktestResult


class OptimizationReportGenerator(BasePhaseGenerator):
    """
    Generate Phase 1 In-Sample Optimization detailed reports.
    
    Creates comprehensive analysis of parameter optimization process including
    visual exploration of parameter spaces, convergence analysis, and 
    detailed backtest results using the optimal parameters found.
    """
    
    def __init__(self, template_dir: Optional[str] = None):
        """Initialize optimization report generator."""
        super().__init__(template_dir)
        self.phase_number = 1
        self.phase_name = "In-Sample Optimization"
        
    def generate_phase_report(
        self,
        optimization_result: 'OptimizationResult',
        output_path: Union[str, Path],
        strategy_info: Dict[str, Any],
        ohlc_data: Optional['OHLCData'] = None,
        title: Optional[str] = None,
        **kwargs
    ) -> Path:
        """
        Generate Phase 1 optimization detailed report.
        
        Parameters
        ----------
        optimization_result : OptimizationResult
            Results from Phase 1 optimization
        output_path : str or Path
            Output file path for HTML report
        strategy_info : Dict[str, Any]
            Information about the strategy being optimized
        ohlc_data : OHLCData, optional
            Original OHLC data for price charts
        title : str, optional
            Custom report title
        **kwargs
            Additional parameters
            
        Returns
        -------
        Path
            Path to generated HTML report
        """
        if title is None:
            strategy_name = strategy_info.get('name', 'Strategy')
            title = f"{strategy_name} - Phase 1: In-Sample Optimization"
        
        # Build template context
        context = self.get_phase_template_context(
            optimization_result, 
            strategy_info, 
            title
        )
        
        # Add optimization-specific data
        context.update({
            'optimization_summary': self._create_optimization_summary(optimization_result),
            'best_parameters': self._format_best_parameters(optimization_result.best_params),
            'optimization_charts': self._create_optimization_charts(optimization_result),
            'backtest_analysis': self._create_backtest_analysis(optimization_result),
            'convergence_analysis': self._create_convergence_analysis(optimization_result),
            'parameter_sensitivity': self._create_parameter_sensitivity(optimization_result)
        })
        
        # Add price chart if OHLC data available
        if ohlc_data and optimization_result.best_backtest_result:
            context['price_chart_with_trades'] = self._create_price_chart_with_trades(
                optimization_result.best_backtest_result, 
                ohlc_data
            )
        
        # Generate report using optimization template
        return self.generate_report('optimization_report.html', output_path, context)
    
    def _create_optimization_summary(self, result: 'OptimizationResult') -> Dict[str, Any]:
        """Create optimization summary statistics."""
        summary = {
            'optimization_success': result.optimization_success,
            'n_evaluations': result.n_evaluations,
            'objective_metric': result.objective_metric,
            'best_metric_value': result.best_metric_value,
            'optimization_method': 'Hybrid Bayesian Optimization'  # Since we're using HybridBayesianOptimizer
        }
        
        # Add error information if optimization failed
        if not result.optimization_success and result.error:
            summary['error_message'] = result.error
            
        return summary
    
    def _format_best_parameters(self, params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Format best parameters for display."""
        formatted = {}
        for param, value in params.items():
            formatted[param] = {
                'value': value,
                'display_value': f"{value:.4f}" if isinstance(value, float) else str(value),
                'parameter_name': param.replace('_', ' ').title()
            }
        return formatted
    
    def _create_optimization_charts(self, result: 'OptimizationResult') -> Dict[str, str]:
        """Create optimization-specific charts."""
        charts = {}
        
        # For now, create placeholder charts - these would be enhanced with actual optimization data
        # In a real implementation, we'd extract iteration data from the HybridBayesianOptimizer
        
        # Placeholder for parameter optimization surface (would need 2D parameter data)
        charts['parameter_surface'] = self._create_placeholder_chart("Parameter Optimization Surface")
        
        # Placeholder for optimization convergence (would need iteration history)
        charts['convergence_plot'] = self._create_placeholder_chart("Optimization Convergence")
        
        # Placeholder for parameter correlation (would need parameter sweep data)
        charts['parameter_correlation'] = self._create_placeholder_chart("Parameter Correlation Matrix")
        
        return charts
    
    def _create_backtest_analysis(self, result: 'OptimizationResult') -> Dict[str, Any]:
        """Create backtest analysis from optimization result."""
        if not result.best_backtest_result:
            return {'available': False}
        
        backtest_result = result.best_backtest_result
        
        analysis = {
            'available': True,
            'equity_chart': self._create_equity_chart(backtest_result),
            'drawdown_chart': self._create_drawdown_chart(backtest_result),
            'performance_metrics': self._extract_performance_metrics(backtest_result),
            'trade_analysis': self._create_trade_analysis(backtest_result)
        }
        
        return analysis
    
    def _create_convergence_analysis(self, result: 'OptimizationResult') -> Dict[str, Any]:
        """Create convergence analysis section."""
        # Placeholder - in real implementation would analyze convergence from optimization history
        return {
            'total_evaluations': result.n_evaluations,
            'convergence_achieved': result.optimization_success,
            'final_objective_value': result.best_metric_value
        }
    
    def _create_parameter_sensitivity(self, result: 'OptimizationResult') -> Dict[str, Any]:
        """Create parameter sensitivity analysis."""
        # Placeholder - would analyze how sensitive performance is to parameter changes
        return {
            'analysis_available': False,
            'note': 'Parameter sensitivity analysis would be implemented with optimization history data'
        }
    
    def _create_equity_chart(self, backtest_result: 'BacktestResult') -> str:
        """Create equity curve chart."""
        figure = ChartFactory.create_equity_curve(
            backtest_result,
            title="Optimized Strategy Equity Curve",
            show_trades=True
        )
        return self.serialize_chart(figure)
    
    def _create_drawdown_chart(self, backtest_result: 'BacktestResult') -> str:
        """Create drawdown chart.""" 
        figure = ChartFactory.create_drawdown_chart(
            backtest_result,
            title="Strategy Drawdown Analysis"
        )
        return self.serialize_chart(figure)
    
    def _create_price_chart_with_trades(
        self, 
        backtest_result: 'BacktestResult', 
        ohlc_data: 'OHLCData'
    ) -> str:
        """Create price chart with trade overlays."""
        # Convert to price space for chart
        price_ohlc = ohlc_data.to_price_space()
        close_prices = price_ohlc.data['Close']
        
        figure = ChartFactory.create_price_chart_with_trades(
            backtest_result,
            price_data=close_prices,
            title="Asset Price with Optimized Strategy Signals"
        )
        return self.serialize_chart(figure)
    
    def _extract_performance_metrics(self, backtest_result: 'BacktestResult') -> Dict[str, Any]:
        """Extract performance metrics from backtest result."""
        if not backtest_result.cumulative_returns or len(backtest_result.cumulative_returns) == 0:
            return {}
        
        # Calculate basic metrics
        total_return = backtest_result.total_return
        
        # Calculate metrics from trade data
        metrics = {}
        if backtest_result.trades and len(backtest_result.trades) > 0:
            trade_returns = [trade.gross_trade_return for trade in backtest_result.trades]
            winning_trades = [r for r in trade_returns if r > 0]
            
            metrics = {
                'total_return': total_return,
                'total_trades': len(trade_returns),
                'winning_trades': len(winning_trades),
                'win_rate': len(winning_trades) / len(trade_returns) if trade_returns else 0.0,
                'average_trade_return': np.mean(trade_returns) if trade_returns else 0.0,
                'best_trade': max(trade_returns) if trade_returns else 0.0,
                'worst_trade': min(trade_returns) if trade_returns else 0.0
            }
        
        return self._format_phase_metrics(metrics)
    
    def _create_trade_analysis(self, backtest_result: 'BacktestResult') -> Optional[Dict[str, Any]]:
        """Create trade analysis section."""
        if not backtest_result.trades or len(backtest_result.trades) == 0:
            return None
        
        trades = backtest_result.trades
        trade_returns = [trade.gross_trade_return for trade in trades]
        trade_durations = [(trade.exit_date - trade.entry_date).days for trade in trades]
        
        winning_trades = [r for r in trade_returns if r > 0]
        losing_trades = [r for r in trade_returns if r < 0]
        
        return {
            'total_trades': len(trade_returns),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / len(trade_returns) if trade_returns else 0.0,
            'average_win': np.mean(winning_trades) if winning_trades else 0.0,
            'average_loss': np.mean(losing_trades) if losing_trades else 0.0,
            'average_duration': np.mean(trade_durations) if trade_durations else 0.0,
            'profit_factor': abs(np.sum(winning_trades) / np.sum(losing_trades)) if losing_trades else float('inf')
        }
    
    def _create_placeholder_chart(self, title: str) -> str:
        """Create placeholder chart for features not yet implemented."""
        # Create simple placeholder chart
        dummy_data = pd.Series([0, 1, 0], index=pd.date_range('2024-01-01', periods=3))
        figure = ChartFactory.create_line_chart(
            dummy_data,
            title=f"{title} (Coming Soon)",
            y_label="Value"
        )
        return self.serialize_chart(figure)