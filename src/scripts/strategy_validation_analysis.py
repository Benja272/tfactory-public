#!/usr/bin/env python3
"""
Strategy Validation Analysis Script

Professional script for comprehensive 5-layer validation analysis of trading strategies.
Generates detailed validation reports using real-world market data.
"""

import sys
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Any, List
import argparse
import json
import numpy as np
import pandas as pd

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..', '..')
sys.path.insert(0, project_root)

from src.core.data_fetcher import DataFetcher
from src.preprocessing import create_ohlc_data
from src.core.strategies import MovingAverageCrossStrategy, BreakoutStrategy, MeanReversionStrategy, Strategy
from src.core.backtest import Backtester
from src.core.validation import ValidationOrchestrator
from src.core.metrics import compute_lsm_metrics
from src.visualization.generators.validation_generator import ValidationReportGenerator
from src.visualization.generators.strategy_generator import StrategyReportGenerator
from src.logger_instance import validation_logger


class ValidationConfig:
    """Configuration for validation analysis."""
    
    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: date = date.today() - timedelta(days=1095),
        end_date: date = date.today(),
        initial_capital: float = 100000.0,
        position_size_pct: float = 0.20,
        slippage: float = 0.001,
        commission: float = 0.001,
        commission_type: str = 'percentage',
        optimization_iterations: int = 100,
        permutation_tests: int = 1000,
        walkforward_windows: int = 5,
        bootstrap_samples: int = 500,
        position_sizing_tests: int = 50,
        data_splitting: Dict[str, Any] = None
    ):
        self.symbol = symbol
        self.start_date = start_date or (date.today() - timedelta(days=1095))
        self.end_date = end_date or date.today()
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.slippage = slippage
        self.commission = commission
        self.commission_type = commission_type
        
        self.optimization_iterations = optimization_iterations
        self.permutation_tests = permutation_tests
        self.walkforward_windows = walkforward_windows
        self.bootstrap_samples = bootstrap_samples
        self.position_sizing_tests = position_sizing_tests
        
        # Data splitting configuration - use provided or defaults
        self.data_splitting = data_splitting or {
            "insample_ratio": 0.60,        # 60% oldest data for Layers 1-2
            "oos_start_ratio": 0.60,       # Walk-forward starts at 60% point
            "minimum_oos_periods": 5       # Ensure adequate OOS testing
        }


def get_default_strategies() -> List[Dict[str, Any]]:
    """Get default strategy configurations for validation."""
    return [
        {
            'name': 'MovingAverageCross',
            'strategy_class': MovingAverageCrossStrategy,
            'parameters': {
                'fast_window': 20,
                'slow_window': 50
            },
            'description': 'Moving average crossover strategy',
            'color': '#1f77b4'
        },
        {
            'name': 'BreakoutStrategy',
            'strategy_class': BreakoutStrategy,
            'parameters': {
                'lookback_window': 20,
                'breakout_threshold': 0.02
            },
            'description': 'Price breakout strategy',
            'color': '#ff7f0e'
        },
        {
            'name': 'MeanReversion',
            'strategy_class': MeanReversionStrategy,
            'parameters': {
                'lookback_window': 20,
                'entry_threshold': 2.0,
                'exit_threshold': 1.0
            },
            'description': 'Mean reversion strategy',
            'color': '#2ca02c'
        }
    ]


def fetch_market_data(symbol: str, start_date: date, end_date: date):
    """Fetch real market data for validation analysis using cached data when possible."""
    print(f"📊 Fetching market data for {symbol}")
    print(f"   📅 Period: {start_date} to {end_date}")
    
    data_fetcher = DataFetcher()
    
    try:
        # Use cached data when available for faster loading
        ohlc_data = data_fetcher.get_historical(
            symbol=symbol,
            start=start_date,
            end=end_date,
            return_ohlc_data=True,
            log_space=True
        )
        
        if len(ohlc_data) == 0:
            raise ValueError(f"No data available for {symbol} in the specified period")
        
        price_data = ohlc_data.to_price_space()
        
        print(f"   ✅ Fetched {len(ohlc_data)} trading days")
        print(f"   📈 Price range: ${price_data.data['Close'].min():.2f} - ${price_data.data['Close'].max():.2f}")
        print(f"   💾 Using {'cached' if hasattr(data_fetcher, '_cache_hit') else 'fresh'} data for optimal performance")
        
        return ohlc_data, price_data.data
        
    except Exception as e:
        print(f"   ❌ Data fetching failed: {e}")
        raise


def run_optimized_backtest(strategy_class, best_params, ohlc_data, validation_config: ValidationConfig):
    """Run backtest using optimal parameters from validation."""
    
    backtester = Backtester(
        initial_capital=validation_config.initial_capital,
        estimated_trade_size_pct=validation_config.position_size_pct,
        slippage=validation_config.slippage,
        commission=validation_config.commission,
        commission_type=validation_config.commission_type
    )
    
    # Use optimal parameters from validation
    optimized_strategy = strategy_class(best_params)
    price_space_data = ohlc_data.to_price_space()
    # Pass OHLCData object directly to strategy for proper interface compatibility
    signals = optimized_strategy.generate_signals(price_space_data)
    # Ensure signals is a DataFrame (some strategies return Series)
    if isinstance(signals, pd.Series):
        signals = signals.to_frame('signals')
    log_returns = ohlc_data.compute_log_returns()
    
    # Run matrix backtest
    matrix_results = backtester.run_backtest(signals, log_returns)
    if isinstance(matrix_results, list):
        backtest_result = matrix_results[0]  # Get first strategy result
    else:
        backtest_result = matrix_results
    
    # Extract detailed trades for professional validation
    # Matrix backtesting separates fast aggregate metrics from detailed trade analysis
    detailed_trades = backtester.extract_trades([0])  # Extract trades for strategy 0
    trade_analysis = detailed_trades[0]  # Get DetailedTradeAnalysis for strategy 0
    
    # Create a combined result that maintains professional validation compatibility
    # This preserves the mathematical rigor of individual trade analysis
    class BacktestResult:
        def __init__(self, matrix_result, trade_analysis):
            # Matrix aggregate metrics (fast)
            self.total_return = matrix_result.total_return
            self.total_commission_costs = matrix_result.total_commission_costs
            self.total_slippage_costs = matrix_result.total_slippage_costs
            self.commission_cost_per_trade_pct = matrix_result.commission_cost_per_trade_pct
            self.slippage_cost_per_trade = matrix_result.slippage_cost_per_trade
            self.commission_type = matrix_result.commission_type
            self.net_return_after_costs = matrix_result.net_return_after_costs
            self.total_costs = matrix_result.total_costs
            
            # Detailed trade analysis (professional validation)
            self.num_trades = trade_analysis.num_trades
            self.trade_returns = trade_analysis.trade_returns  # Individual trade returns
            self.trades = trade_analysis.trades  # Individual Trade objects
            self.cumulative_returns = trade_analysis.cumulative_returns
            
            # LSM compatibility - use detailed trade returns for position sizing
            self.pl_array = trade_analysis.trade_returns  # Professional: actual trade returns, not simplified
            
            # Professional validation properties
            self.winning_trades = trade_analysis.winning_trades
            self.losing_trades = trade_analysis.losing_trades
            self.win_rate = trade_analysis.win_rate
            self.average_trade_return = trade_analysis.average_trade_return
            self.best_trade_return = trade_analysis.best_trade_return
            self.worst_trade_return = trade_analysis.worst_trade_return

    return BacktestResult(backtest_result, trade_analysis)


def calculate_lsm_metrics(backtest_result, comprehensive_results=None):
    """Calculate LSM metrics using optimal f from validation when available."""
    
    # Professional validation: use detailed trade returns for LSM calculations
    if backtest_result.num_trades > 0 and len(backtest_result.trade_returns) > 0:
        try:
            trade_returns_array = np.array(backtest_result.trade_returns)
            
            if len(trade_returns_array) > 0:
                # Try to extract optimal f from validation results
                optimal_f = 1.0  # Default fallback
                
                if (comprehensive_results and 
                    hasattr(comprehensive_results, 'position_sizing_results') and 
                    comprehensive_results.position_sizing_results and
                    hasattr(comprehensive_results.position_sizing_results, 'final_optimal_f')):
                    optimal_f = comprehensive_results.position_sizing_results.final_optimal_f
                    print(f"      ✅ Using optimal f from validation: {optimal_f:.4f}")
                else:
                    print(f"      ⚠️ Using default f=1.0 (no position sizing from validation)")
                
                # Calculate LSM metrics with optimal or default f
                lsm_result = compute_lsm_metrics(
                    trade_returns_array,
                    f=optimal_f
                )
                
                if lsm_result:
                    return lsm_result
                    
        except Exception as e:
            print(f"      ⚠️ LSM calculation failed: {e}")
    
    return None


def create_optimized_param_grid(strategy_params: Dict[str, Any]) -> Dict[str, List]:
    """Create optimized parameter grid for better coverage and faster convergence."""
    param_grid = {}
    
    for param_name, param_value in strategy_params.items():
        if isinstance(param_value, (int, float)):
            if isinstance(param_value, int):
                # For integer parameters - optimized ranges
                if param_name in ['fast_window', 'short_window']:
                    # Fast windows: focus on short-term signals
                    param_grid[param_name] = [5, 8, 10, 12, 15, 20]
                elif param_name in ['slow_window', 'long_window']:
                    # Slow windows: focus on medium to long-term trends
                    param_grid[param_name] = [25, 30, 40, 50, 60, 75]
                elif param_name in ['lookback_window', 'window', 'period']:
                    # Lookback periods: balanced distribution
                    base = param_value
                    param_grid[param_name] = [
                        max(5, base//2), 
                        max(8, int(base*0.75)), 
                        base, 
                        int(base*1.25), 
                        int(base*1.5),
                        min(100, base*2)
                    ]
                else:
                    # Other integer parameters
                    param_grid[param_name] = [
                        max(1, param_value - 3), 
                        max(1, param_value - 1), 
                        param_value, 
                        param_value + 1, 
                        param_value + 3
                    ]
            else:
                # For float parameters - optimized ranges
                if param_name in ['breakout_threshold', 'entry_threshold']:
                    # Threshold parameters: focus on practical ranges
                    param_grid[param_name] = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03]
                elif param_name in ['exit_threshold']:
                    # Exit thresholds: typically smaller than entry
                    param_grid[param_name] = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
                elif param_name in ['factor', 'multiplier']:
                    # Factor parameters: reasonable multipliers
                    param_grid[param_name] = [0.8, 1.0, 1.2, 1.5, 2.0, 2.5]
                else:
                    # General float parameters
                    param_grid[param_name] = [
                        param_value * 0.6, 
                        param_value * 0.8, 
                        param_value, 
                        param_value * 1.2, 
                        param_value * 1.4
                    ]
        else:
            # For non-numeric values, use single value
            param_grid[param_name] = [param_value]
    
    return param_grid


def run_strategy_validation(
    strategy_config: Dict[str, Any],
    validation_config: ValidationConfig,
    ohlc_data,
    price_data,
    output_dir: Path,
    interactive: bool = True,
    enable_cache: bool = True,
    start_from_layer: int = 1
) -> Dict[str, Any]:
    """Run comprehensive validation for a single strategy."""
    
    strategy_name = strategy_config['name']
    print(f"\n🧪 Running 5-Layer validation for {strategy_name}")
    print("-" * 60)
    
    # Create parameter grid - use custom optimization grid if available
    if 'optimization_grid' in strategy_config and strategy_config['optimization_grid']:
        param_grid = strategy_config['optimization_grid']
        print(f"   🎯 Using custom optimization grid from strategy config")
    else:
        param_grid = create_optimized_param_grid(strategy_config['parameters'])
        print(f"   🔧 Using auto-generated parameter grid")
    
    print("   🔧 Initializing ValidationOrchestrator for comprehensive validation...")
    print(f"   📊 Optimized parameter grid: {param_grid}")
    
    # Create WalkForwardConfig with data splitting parameters
    from src.core.validation import WalkForwardLayerConfig
    
    # Pass walk-forward config through layer configurations instead of hardcoding
    # The ValidationOrchestrator will use default WalkForwardLayerConfig values unless overridden
    walkforward_layer_config = {
        'min_oos_size': validation_config.data_splitting.get("minimum_oos_periods", 60),
        'commission_type': validation_config.commission_type
    }
    
    # Calculate walk-forward train_size and step_size based on OOS data length
    if hasattr(validation_config, 'walkforward_windows') and validation_config.walkforward_windows:
        total_periods = len(ohlc_data.data)
        oos_ratio = 1.0 - validation_config.data_splitting.get("oos_start_ratio", 0.6)
        oos_periods = int(total_periods * oos_ratio)
        # Train on 50% of OOS data, step to create the requested number of windows
        train_periods = oos_periods // 2
        step_periods = max(1, (oos_periods - train_periods) // validation_config.walkforward_windows)

        walkforward_layer_config.update({
            'train_size': train_periods,
            'step_size': step_periods
        })
    
    # Create optimizer with strategy and parameter grid
    from src.core.optimization import StrategyOptimizer
    from src.core.backtest import Backtester
    
    backtester = Backtester(
        initial_capital=validation_config.initial_capital,
        estimated_trade_size_pct=validation_config.position_size_pct,
        slippage=validation_config.slippage,
        commission=validation_config.commission,
        commission_type=validation_config.commission_type
    )
    
    optimizer = StrategyOptimizer(
        strategy_class=strategy_config['strategy_class'],
        param_grid=param_grid,
        backtester=backtester,
        random_state=42
    )
    
    # Initialize ValidationOrchestrator with optimizer
    orchestrator = ValidationOrchestrator(
        data=ohlc_data,
        strategy_class=strategy_config['strategy_class'],
        optimizer=optimizer,
        enable_persistent_cache=enable_cache,
        random_state=42
    )
    
    # Configure data boundaries using the validation config data splitting parameters
    orchestrator.configure_data_boundaries(
        insample_ratio=validation_config.data_splitting.get("insample_ratio", 0.60),
        oos_start_ratio=validation_config.data_splitting.get("oos_start_ratio", 0.60)
    )
    
    # Configure phase reports for individual layer analysis
    orchestrator.configure_phase_reports(
        enable=True,
        output_dir=output_dir,
        strategy_name=strategy_name
    )
    print("   📊 Phase reports configured - individual layer reports will be generated")
    
    print("   🧪 Running comprehensive 5-layer validation...")
    print("       Layer 1: In-sample optimization")
    print("       Layer 2: Permutation testing") 
    print("       Layer 3: Walk-forward validation")
    print("       Layer 4: Walk-forward permutation")
    print("       Layer 5: Position sizing optimization")
    
    # Set up progressive report path in the strategy's reports directory
    progressive_report_path = output_dir / f"progressive_validation_{strategy_name.lower().replace(' ', '_')}.html"
    
    # Run comprehensive validation with configurable interactive mode and progressive reporting
    comprehensive_results = orchestrator.run_comprehensive(
        include_monkey_test=False,
        interactive=interactive,  # Use the passed interactive flag
        progressive_reporting=True,  # Enable progressive HTML report generation
        progressive_report_path=str(progressive_report_path),  # Save to strategy's reports directory
        start_from_layer=start_from_layer,
        layer_2={'n_permutations': validation_config.permutation_tests},  # Permutation layer
        layer_3=walkforward_layer_config,  # Walk-forward layer
        layer_4={'n_permutations': validation_config.permutation_tests},  # WF Permutation layer
    )
    
    # Determine best parameters to use for backtest report
    best_params = strategy_config['parameters']  # Default fallback
    
    # Extract best parameters from validation results if available
    if (hasattr(comprehensive_results, 'in_sample_optimization') and
        comprehensive_results.in_sample_optimization is not None and
        hasattr(comprehensive_results.in_sample_optimization, 'best_params')):
        best_params = comprehensive_results.in_sample_optimization.best_params
        print(f"   Using optimized parameters from validation: {best_params}")
    elif (hasattr(comprehensive_results, 'best_parameters_used') and 
          comprehensive_results.best_parameters_used):
        best_params = comprehensive_results.best_parameters_used
        print(f"   ✅ Using validated parameters: {best_params}")
    else:
        print(f"   ⚠️  Using default parameters (validation incomplete): {best_params}")
    
    # Get optimized backtest for strategy report
    print("   📈 Running optimized backtest for strategy analysis...")
    backtest_result = run_optimized_backtest(
        strategy_config['strategy_class'],
        best_params,
        ohlc_data, 
        validation_config
    )
    
    # Calculate LSM metrics using optimal f from validation when available
    print("   💰 Calculating LSM metrics...")
    lsm_result = calculate_lsm_metrics(backtest_result, comprehensive_results)
    
    # Only generate reports if validation has meaningful results
    strategy_safe_name = strategy_name.lower().replace(' ', '_').replace('-', '_')
    validation_report_path = None
    strategy_report_path = None
    
    # Check if validation produced any successful results
    validation_successful = (
        hasattr(comprehensive_results, 'layers_passed') and 
        comprehensive_results.layers_passed > 0
    )
    
    if validation_successful:
        print("   📄 Generating validation report...")
        try:
            validation_generator = ValidationReportGenerator()
            validation_report_path = output_dir / f"{strategy_safe_name}_validation_report.html"
            
            validation_generator.generate_validation_report(
                comprehensive_results=comprehensive_results,
                output_path=validation_report_path,
                title=f"{strategy_name} - 5-Layer Validation Analysis"
            )
            print(f"   ✅ Validation report generated: {validation_report_path.name}")
            
        except Exception as e:
            print(f"   ❌ Validation report generation failed: {e}")
            validation_report_path = None
    else:
        print("   ⚠️  Skipping validation report - no validation layers passed")
    
    # Generate strategy report if backtest was successful
    if backtest_result.num_trades > 0:
        print("   📈 Generating strategy report...")
        try:
            strategy_generator = StrategyReportGenerator()
            strategy_report_path = output_dir / f"{strategy_safe_name}_strategy_report.html"
            
            # Pass comprehensive results if validation was successful
            validation_results_to_pass = None
            if (validation_successful and 
                hasattr(comprehensive_results, 'layers_passed') and 
                comprehensive_results.layers_passed > 0):
                validation_results_to_pass = comprehensive_results
                print(f"   📊 Including validation results in strategy report ({comprehensive_results.layers_passed}/{comprehensive_results.total_layers} layers passed)")
            
            strategy_generator.generate_strategy_report(
                backtest_result=backtest_result,
                output_path=strategy_report_path,
                ohlc_data=price_data,
                lsm_result=lsm_result,
                strategy_params=best_params,  # Use optimized parameters
                title=f"{strategy_name} - Optimized Strategy Analysis",
                comprehensive_results=validation_results_to_pass
            )
            print(f"   ✅ Strategy report generated: {strategy_report_path.name}")
            
        except Exception as e:
            print(f"   ❌ Strategy report generation failed: {e}")
            strategy_report_path = None
    else:
        print("   ⚠️  Skipping strategy report - no trades generated")
    
    # Report final status
    if validation_report_path or strategy_report_path:
        reports_generated = []
        if validation_report_path: reports_generated.append(validation_report_path.name)
        if strategy_report_path: reports_generated.append(strategy_report_path.name)
        print(f"   ✅ Reports generated: {', '.join(reports_generated)}")
    else:
        print("   ❌ No reports generated - validation and strategy analysis both failed")
    
    return {
        'strategy_name': strategy_name,
        'validation_results': comprehensive_results,
        'backtest_result': backtest_result,
        'lsm_result': lsm_result,
        'validation_report_path': validation_report_path,
        'strategy_report_path': strategy_report_path,
        'deployment_ready': comprehensive_results.deployment_ready,
        'overall_score': comprehensive_results.layers_passed / comprehensive_results.total_layers if comprehensive_results.total_layers > 0 else 0.0
    }


def create_summary_report(validation_results: List[Dict[str, Any]], output_dir: Path, symbol: str):
    """Create a summary report comparing all validated strategies."""
    
    print("\n📊 Creating Summary Report")
    print("-" * 40)
    
    successful_validations = [r for r in validation_results if 'error' not in r and (r.get('validation_report_path') or r.get('strategy_report_path'))]
    
    if not successful_validations:
        print("   ⚠️  No successful validations to summarize")
        return
    
    summary_html = generate_summary_html(successful_validations, symbol)
    
    summary_path = output_dir / "validation_summary.html"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_html)
    
    export_summary_json(successful_validations, output_dir)
    
    print(f"   ✅ Summary report saved: {summary_path.name}")
    
    deployment_ready_strategies = [r for r in successful_validations if r['deployment_ready']]
    
    print(f"\n🎯 Deployment Readiness Summary:")
    print(f"   📊 Total Strategies Analyzed: {len(validation_results)}")
    print(f"   ✅ Successful Validations: {len(successful_validations)}")
    print(f"   🚀 Deployment Ready: {len(deployment_ready_strategies)}")
    
    if deployment_ready_strategies:
        print("\n   🚀 Strategies Ready for Deployment:")
        for result in sorted(deployment_ready_strategies, key=lambda x: x['overall_score'], reverse=True):
            score = result['overall_score'] * 100
            # total_return is log return, convert to simple return for display
            log_return = result['backtest_result'].total_return
            simple_return = (np.exp(log_return) - 1) * 100
            print(f"      • {result['strategy_name']}: {score:.1f}% validation score, {simple_return:.2f}% return")
    else:
        print("\n   ⚠️  No strategies passed all validation requirements")


def generate_summary_html(validation_results: List[Dict[str, Any]], symbol: str) -> str:
    """Generate summary HTML report."""
    
    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Strategy Validation Summary - {symbol}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 20px rgba(0,0,0,0.1); }}
        .header {{ text-align: center; margin-bottom: 40px; border-bottom: 2px solid #e0e0e0; padding-bottom: 20px; }}
        .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 25px; margin-bottom: 40px; }}
        .strategy-card {{ border: 1px solid #ddd; padding: 25px; border-radius: 10px; background: #fafafa; }}
        .ready {{ border-left: 5px solid #28a745; }}
        .not-ready {{ border-left: 5px solid #dc3545; }}
        .score {{ font-size: 28px; font-weight: bold; color: #333; }}
        .metric {{ margin: 10px 0; }}
        .metric-label {{ font-weight: bold; color: #666; }}
        .metric-value {{ font-family: monospace; font-size: 16px; }}
        .reports {{ margin-top: 20px; }}
        .reports a {{ display: inline-block; margin-right: 15px; padding: 8px 16px; background: #007bff; color: white; text-decoration: none; border-radius: 5px; }}
        .reports a:hover {{ background: #0056b3; }}
        .summary-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 30px; }}
        .stat-box {{ text-align: center; padding: 20px; background: #e9ecef; border-radius: 8px; }}
        .stat-number {{ font-size: 32px; font-weight: bold; color: #007bff; }}
        .stat-label {{ font-size: 14px; color: #666; margin-top: 5px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Strategy Validation Summary</h1>
            <h2>{symbol}</h2>
            <p>Comprehensive 5-Layer Validation Analysis Results</p>
            <p>Generated on {date.today().strftime('%Y-%m-%d')}</p>
        </div>
        
        <div class="summary-stats">
            <div class="stat-box">
                <div class="stat-number">{len(validation_results)}</div>
                <div class="stat-label">Strategies Tested</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{len([r for r in validation_results if r['deployment_ready']])}</div>
                <div class="stat-label">Deployment Ready</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{(sum(r['overall_score'] for r in validation_results) / len(validation_results) * 100):.1f}%</div>
                <div class="stat-label">Average Score</div>
            </div>
        </div>
        
        <div class="summary-grid">"""
    
    for result in sorted(validation_results, key=lambda x: x['overall_score'], reverse=True):
        ready_class = "ready" if result['deployment_ready'] else "not-ready"
        ready_text = "✅ Ready for Deployment" if result['deployment_ready'] else "⚠️ Requires Further Development"
        score = result['overall_score'] * 100
        # total_return is log return, convert to simple return for display
        log_return = result['backtest_result'].total_return
        total_return = (np.exp(log_return) - 1) * 100
        # Professional validation: use actual trade count from detailed analysis
        num_trades = result['backtest_result'].num_trades
        
        html += f"""
            <div class="strategy-card {ready_class}">
                <h3>{result['strategy_name']}</h3>
                <div class="score">{score:.1f}%</div>
                <p><strong>{ready_text}</strong></p>
                
                <div class="metric">
                    <span class="metric-label">Total Return:</span>
                    <span class="metric-value">{total_return:.2f}%</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Number of Trades:</span>
                    <span class="metric-value">{num_trades}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Layers Passed:</span>
                    <span class="metric-value">{result['validation_results'].layers_passed}/{result['validation_results'].total_layers}</span>
                </div>
                <div class="metric">
                    <span class="metric-label">Robustness Rating:</span>
                    <span class="metric-value">{result['validation_results'].robustness_rating}</span>
                </div>
                
                <div class="reports">"""
    
    # Add report links only if they exist
    if result.get('validation_report_path'):
        html += f'<a href="{result["validation_report_path"].name}">Validation Report</a>'
    if result.get('strategy_report_path'):
        html += f'<a href="{result["strategy_report_path"].name}">Strategy Report</a>'
    
    html += """
                </div>
            </div>"""
    
    html += """
        </div>
    </div>
</body>
</html>"""
    
    return html


def export_summary_json(validation_results: List[Dict[str, Any]], output_dir: Path):
    """Export summary data as JSON for further analysis."""
    
    summary_data = {
        'generated_on': date.today().isoformat(),
        'total_strategies': len(validation_results),
        'deployment_ready_count': len([r for r in validation_results if r['deployment_ready']]),
        'strategies': []
    }
    
    for result in validation_results:
        strategy_data = {
            'name': result['strategy_name'],
            'deployment_ready': result['deployment_ready'],
            'overall_score': result['overall_score'],
            'total_return': result['backtest_result'].total_return,
            'num_trades': result['backtest_result'].num_trades,
            'layers_passed': result['validation_results'].layers_passed,
            'total_layers': result['validation_results'].total_layers,
            'robustness_rating': result['validation_results'].robustness_rating
        }
        summary_data['strategies'].append(strategy_data)
    
    json_path = output_dir / "validation_summary.json"
    with open(json_path, 'w') as f:
        json.dump(summary_data, f, indent=2)


def load_custom_strategies() -> List[Dict[str, Any]]:
    """Load custom strategies from strategies/ folder structure."""
    strategies = []
    strategies_dir = Path('strategies')
    
    if not strategies_dir.exists():
        print("   ⚠️  No strategies/ folder found, using default strategies only")
        return strategies
    
    for strategy_folder in strategies_dir.iterdir():
        if not strategy_folder.is_dir():
            continue
            
        strategy_py_path = strategy_folder / 'strategy'
        if not strategy_py_path.exists():
            continue
            
        # Look for Python files in strategy subfolder
        strategy_files = list(strategy_py_path.glob('*.py'))
        if not strategy_files:
            continue
            
        try:
            # Import the strategy module dynamically
            import importlib.util
            import sys
            
            strategy_file = strategy_files[0]  # Take first .py file
            module_name = f"custom_strategy_{strategy_folder.name}"
            
            spec = importlib.util.spec_from_file_location(module_name, strategy_file)
            if spec is None or spec.loader is None:
                print(f"   ❌ Failed to load module spec for {strategy_file}")
                continue
                
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            
            # Find Strategy class in module
            strategy_class = None
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (isinstance(attr, type) and 
                    hasattr(attr, '__bases__') and 
                    any('Strategy' in str(base) for base in attr.__bases__)):
                    strategy_class = attr
                    break
            
            if strategy_class is None:
                print(f"   ⚠️  No Strategy class found in {strategy_file}")
                continue
            
            # Load strategy configuration if exists
            config_path = strategy_folder / 'config' / 'strategy_config.json'
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config_data = json.load(f)
            else:
                config_data = {
                    'name': strategy_folder.name.replace('_', ' ').title(),
                    'parameters': {},
                    'description': f'Custom strategy from {strategy_folder.name}',
                    'color': '#17becf'
                }

            # Load validation configuration if exists (separate file)
            val_config_path = strategy_folder / 'config' / 'validation_config.json'
            val_config_data = {}
            if val_config_path.exists():
                with open(val_config_path, 'r') as f:
                    val_config_data = json.load(f)
                print(f"   📋 Loaded validation config from {val_config_path.name}")

            # Merge: validation_config.json overrides strategy_config.json's validation_config
            merged_validation_config = config_data.get('validation_config', {})
            merged_validation_config.update(val_config_data)

            strategy_config = {
                'name': config_data.get('name', strategy_folder.name),
                'strategy_class': strategy_class,
                'parameters': config_data.get('parameters', {}),
                'description': config_data.get('description', f'Custom strategy: {strategy_folder.name}'),
                'color': config_data.get('color', '#17becf'),
                'folder': strategy_folder,
                'optimization_grid': config_data.get('optimization_grid', None),
                'validation_config': merged_validation_config
            }
            
            strategies.append(strategy_config)
            print(f"   ✅ Loaded custom strategy: {strategy_config['name']}")
            
        except Exception as e:
            print(f"   ❌ Failed to load strategy from {strategy_folder}: {e}")
            continue
    
    return strategies


def add_custom_strategy(strategy_class: type, name: str, parameters: Dict[str, Any], 
                       description: str = "", color: str = "#17becf") -> Dict[str, Any]:
    """Helper function to add custom strategy configuration."""
    return {
        'name': name,
        'strategy_class': strategy_class,
        'parameters': parameters,
        'description': description,
        'color': color
    }


def main():
    """Main function for strategy validation analysis."""
    
    parser = argparse.ArgumentParser(description="Strategy Validation Analysis")
    parser.add_argument('--symbol', default='AAPL', help='Market symbol to analyze')
    parser.add_argument('--strategy', choices=['ma', 'breakout', 'meanrev', 'custom', 'all'], 
                       default='all', help='Strategy to validate')
    parser.add_argument('--custom-strategy', help='Specific custom strategy folder name to validate')
    parser.add_argument('--days', type=int, default=1095, help='Days of historical data')
    parser.add_argument('--config', help='JSON config file path')
    parser.add_argument('--non-interactive', action='store_true',
                       help='Run all validation layers without asking for confirmation between layers')
    parser.add_argument('--start-phase', type=int, default=1, choices=[1, 2, 3, 4, 5, 6],
                        help='Start validation from this phase (1=optimization, 2=permutation, etc.)')
    parser.add_argument('--no-cache', action='store_true',
                       help='Disable persistent caching, recompute all layers from scratch')

    args = parser.parse_args()
    
    print("🚀 Professional Strategy Validation Analysis")
    print("=" * 70)
    
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config_data = json.load(f)
        validation_config = ValidationConfig(**config_data)
    else:
        validation_config = ValidationConfig(
            symbol=args.symbol,
            start_date=date.today() - timedelta(days=args.days),
            end_date=date.today()
        )
    
    # Load custom strategies
    print("🔍 Loading custom strategies...")
    custom_strategies = load_custom_strategies()
    
    # Determine output directory based on strategy type
    if args.strategy == 'custom' and args.custom_strategy:
        # Output to specific custom strategy folder
        custom_strategy_dir = Path('strategies') / args.custom_strategy
        if custom_strategy_dir.exists():
            output_dir = custom_strategy_dir / 'reports'
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            print(f"❌ Custom strategy folder not found: {args.custom_strategy}")
            return 1
    else:
        # Use default test_outputs location
        output_dir = Path('test_outputs') / f'{validation_config.symbol.lower()}_validation'
        output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📊 Symbol: {validation_config.symbol}")
    print(f"📅 Period: {validation_config.start_date} to {validation_config.end_date}")
    print(f"💾 Output: {output_dir}")
    
    ohlc_data, price_data = fetch_market_data(
        validation_config.symbol, 
        validation_config.start_date, 
        validation_config.end_date
    )
    
    all_strategies = get_default_strategies()
    
    if args.strategy == 'all':
        strategies_to_test = all_strategies + custom_strategies
    elif args.strategy == 'ma':
        strategies_to_test = [s for s in all_strategies if 'MovingAverage' in s['name']]
    elif args.strategy == 'breakout':
        strategies_to_test = [s for s in all_strategies if 'Breakout' in s['name']]
    elif args.strategy == 'meanrev':
        strategies_to_test = [s for s in all_strategies if 'MeanReversion' in s['name']]
    elif args.strategy == 'custom':
        if args.custom_strategy:
            strategies_to_test = [s for s in custom_strategies if s.get('folder', Path()).name == args.custom_strategy]
            if not strategies_to_test:
                print(f"❌ Custom strategy not found: {args.custom_strategy}")
                return 1
        else:
            strategies_to_test = custom_strategies
    
    print(f"\n🎯 Validating {len(strategies_to_test)} strategies")
    
    validation_results = []
    
    for strategy_config in strategies_to_test:
        try:
            # Use strategy-specific validation config if available
            strategy_validation_config = validation_config
            if 'validation_config' in strategy_config and strategy_config['validation_config']:
                # Get valid ValidationConfig parameters
                import inspect
                valid_params = set(inspect.signature(ValidationConfig.__init__).parameters.keys()) - {'self'}
                
                # Filter strategy validation config to only include valid parameters
                strategy_val_config = strategy_config['validation_config']
                filtered_config = {k: v for k, v in strategy_val_config.items() if k in valid_params}
                
                # Handle days_history specially to calculate start_date
                days_to_use = args.days  # Default to command line argument
                if 'days_history' in strategy_val_config:
                    # Strategy config takes precedence, unless --days was explicitly provided
                    days_to_use = strategy_val_config['days_history']
                    print(f"   📅 Using days_history from strategy config: {days_to_use} days")
                    # If --days was explicitly provided (not default), use it as override
                    if args.days != 1095:  # 1095 is the default
                        days_to_use = args.days
                        print(f"   📅 Overriding with --days argument: {args.days} days")
                
                # Merge strategy validation config with default config
                config_dict = validation_config.__dict__.copy()
                config_dict.update(filtered_config)
                
                # Update dates based on days_to_use
                config_dict['start_date'] = date.today() - timedelta(days=days_to_use)
                config_dict['end_date'] = date.today()
                
                strategy_validation_config = ValidationConfig(**config_dict)
                print(f"   📋 Using custom validation config: n_permutations={strategy_validation_config.permutation_tests}")
                print(f"   📊 Data period: {strategy_validation_config.start_date} to {strategy_validation_config.end_date}")
            
            result = run_strategy_validation(
                strategy_config=strategy_config,
                validation_config=strategy_validation_config,
                ohlc_data=ohlc_data,
                price_data=price_data,
                output_dir=output_dir,
                interactive=not args.non_interactive,
                enable_cache=not args.no_cache,
                start_from_layer=args.start_phase
            )
            validation_results.append(result)
            
        except Exception as e:
            print(f"   ❌ Validation failed: {str(e)}")
            validation_results.append({
                'strategy_name': strategy_config['name'],
                'error': str(e),
                'deployment_ready': False,
                'overall_score': 0.0
            })
    
    create_summary_report(validation_results, output_dir, validation_config.symbol)
    
    print(f"\n✅ Validation analysis complete!")
    print(f"📁 Reports saved to: {output_dir.absolute()}")
    print(f"🌐 Open validation_summary.html to view results")
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("\n👋 Analysis interrupted by user")
        exit_code = 130
    except Exception as e:
        print(f"\n💥 Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
        exit_code = 1
    
    sys.exit(exit_code)