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
from typing import Dict, Any, Optional, List
import argparse
import json
import numpy as np

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..', '..')
sys.path.insert(0, project_root)

from src.core.data_fetcher import DataFetcher
from src.preprocessing import create_ohlc_data
from src.core.strategies import MovingAverageCrossStrategy, BreakoutStrategy, MeanReversionStrategy, Strategy
from src.core.backtest import Backtester
from src.core.tester import TesterCore
from src.core.metrics import compute_lsm_metrics
from src.core.position_sizing import vince_drawdown_risk
from src.visualization.generators.validation_generator import ValidationReportGenerator
from src.visualization.generators.strategy_generator import StrategyReportGenerator


class ValidationConfig:
    """Configuration for validation analysis."""
    
    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: date = None,
        end_date: date = None,
        initial_capital: float = 100000.0,
        position_size_pct: float = 0.20,
        slippage: float = 0.001,
        commission: float = 0.001,
        commission_type: str = 'percentage',
        optimization_iterations: int = 100,
        permutation_tests: int = 1000,
        walkforward_windows: int = 5,
        bootstrap_samples: int = 500,
        position_sizing_tests: int = 50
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
    """Fetch real market data for validation analysis."""
    print(f"📊 Fetching market data for {symbol}")
    print(f"   📅 Period: {start_date} to {end_date}")
    
    data_fetcher = DataFetcher()
    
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
    print(f"   📈 Price range: ${price_data['Close'].min():.2f} - ${price_data['Close'].max():.2f}")
    
    return ohlc_data, price_data.data


def run_basic_backtest(strategy, ohlc_data, validation_config: ValidationConfig):
    """Run basic backtest for strategy analysis."""
    
    backtester = Backtester(
        initial_capital=validation_config.initial_capital,
        estimated_trade_size_pct=validation_config.position_size_pct,
        slippage=validation_config.slippage,
        commission=validation_config.commission,
        commission_type=validation_config.commission_type,
        dynamic_stepping=True
    )
    
    price_space_data = ohlc_data.to_price_space()
    signals = strategy.generate_signals(price_space_data.data)
    log_returns = ohlc_data.compute_log_returns()
    
    backtest_result = backtester.run_backtest(signals, log_returns)
    
    return backtest_result


def calculate_lsm_metrics(backtest_result, validation_config: ValidationConfig):
    """Calculate LSM metrics if possible."""
    
    if backtest_result.num_trades > 0 and len(backtest_result.trade_returns) > 0:
        try:
            trade_returns_array = np.array(backtest_result.trade_returns)
            
            if len(trade_returns_array) > 0:
                vince_result = vince_drawdown_risk(
                    log_returns_array=trade_returns_array,
                    initial_capital=validation_config.initial_capital
                )
                
                if vince_result and hasattr(vince_result, 'f_fraction'):
                    return vince_result
                    
        except Exception as e:
            print(f"      ⚠️ LSM calculation failed: {e}")
    
    return None


def create_param_grid_from_strategy_params(strategy_params: Dict[str, Any]) -> Dict[str, List]:
    """Create a more distributed parameter grid for better optimization coverage."""
    param_grid = {}
    
    for param_name, param_value in strategy_params.items():
        if isinstance(param_value, (int, float)):
            if isinstance(param_value, int):
                # For integer parameters, create a wider distributed range
                if param_name in ['fast_window', 'slow_window', 'window', 'lookback']:
                    # Moving average windows - test multiple time horizons
                    base = param_value
                    if 'fast' in param_name or base <= 25:
                        # Fast windows: test short to medium term
                        param_grid[param_name] = [5, 10, 15, 20, 25, 30]
                    else:
                        # Slow windows: test medium to long term  
                        param_grid[param_name] = [30, 40, 50, 60, 75, 100]
                elif param_name in ['period', 'length']:
                    # General period parameters
                    param_grid[param_name] = [max(1, base//2), base, base*2, base*3]
                else:
                    # Other integer parameters - wider range
                    param_grid[param_name] = [
                        max(1, param_value - 5), 
                        max(1, param_value - 2), 
                        param_value, 
                        param_value + 2, 
                        param_value + 5,
                        param_value + 10
                    ]
            else:
                # For float parameters, create more distributed values
                if param_name in ['threshold', 'entry_threshold', 'exit_threshold']:
                    # Threshold parameters - test different sensitivity levels
                    param_grid[param_name] = [
                        param_value * 0.5,  # More sensitive
                        param_value * 0.75,
                        param_value,        # Base
                        param_value * 1.25,
                        param_value * 1.5,  # Less sensitive
                        param_value * 2.0
                    ]
                elif param_name in ['factor', 'multiplier']:
                    # Factor parameters
                    param_grid[param_name] = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
                else:
                    # General float parameters - wider range
                    param_grid[param_name] = [
                        param_value * 0.5, 
                        param_value * 0.8, 
                        param_value, 
                        param_value * 1.2, 
                        param_value * 1.5,
                        param_value * 2.0
                    ]
        else:
            # For non-numeric values, just use the single value
            param_grid[param_name] = [param_value]
    
    return param_grid


def run_strategy_validation(
    strategy_config: Dict[str, Any],
    validation_config: ValidationConfig,
    ohlc_data,
    price_data,
    output_dir: Path
) -> Dict[str, Any]:
    """Run comprehensive validation for a single strategy."""
    
    strategy_name = strategy_config['name']
    print(f"\n🧪 Running 5-Layer validation for {strategy_name}")
    print("-" * 60)
    
    # Create parameter grid for TesterCore
    param_grid = create_param_grid_from_strategy_params(strategy_config['parameters'])
    
    print("   🔧 Initializing TesterCore for comprehensive validation...")
    print(f"   📊 Parameter grid: {param_grid}")
    
    # Initialize TesterCore with proper configuration
    tester = TesterCore(
        strategy_class=strategy_config['strategy_class'],
        param_grid=param_grid,
        data=ohlc_data,
        random_state=42
    )
    
    print("   🧪 Running comprehensive 5-layer validation...")
    print("       Layer 1: In-sample optimization")
    print("       Layer 2: Permutation testing") 
    print("       Layer 3: Walk-forward validation")
    print("       Layer 4: Walk-forward permutation")
    print("       Layer 5: Position sizing optimization")
    
    # Run the actual comprehensive validation with early termination
    comprehensive_results = tester.run_comprehensive_validation(
        apply_position_sizing=True,
        run_permutation_tests=True,
        run_monkey_test=False,
        halt_on_failure=True,  # Halt on failure to save computation time
        n_permutations=validation_config.permutation_tests,
        n_bootstrap=validation_config.bootstrap_samples
    )
    
    # Get basic backtest for strategy report
    print("   📈 Running basic backtest for strategy analysis...")
    backtest_result = run_basic_backtest(
        strategy_config['strategy_class'](strategy_config['parameters']),
        ohlc_data, 
        validation_config
    )
    
    # Calculate LSM metrics
    print("   💰 Calculating LSM metrics...")
    lsm_result = calculate_lsm_metrics(backtest_result, validation_config)
    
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
    
    # Generate basic strategy report if backtest was successful
    if backtest_result.num_trades > 0:
        print("   📈 Generating strategy report...")
        try:
            strategy_generator = StrategyReportGenerator()
            strategy_report_path = output_dir / f"{strategy_safe_name}_strategy_report.html"
            
            strategy_generator.generate_strategy_report(
                backtest_result=backtest_result,
                output_path=strategy_report_path,
                ohlc_data=price_data,
                lsm_result=lsm_result,
                strategy_params=strategy_config['parameters'],
                title=f"{strategy_name} - Strategy Analysis",
                comprehensive_results=None  # Don't include failed validation results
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
        'overall_score': comprehensive_results.layers_passed / comprehensive_results.total_layers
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
            total_return = result['backtest_result'].total_return * 100
            print(f"      • {result['strategy_name']}: {score:.1f}% validation score, {total_return:.2f}% return")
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
        total_return = result['backtest_result'].total_return * 100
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
    parser.add_argument('--strategy', choices=['ma', 'breakout', 'meanrev', 'all'], 
                       default='all', help='Strategy to validate')
    parser.add_argument('--days', type=int, default=1095, help='Days of historical data')
    parser.add_argument('--config', help='JSON config file path')
    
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
        strategies_to_test = all_strategies
    elif args.strategy == 'ma':
        strategies_to_test = [s for s in all_strategies if 'MovingAverage' in s['name']]
    elif args.strategy == 'breakout':
        strategies_to_test = [s for s in all_strategies if 'Breakout' in s['name']]
    elif args.strategy == 'meanrev':
        strategies_to_test = [s for s in all_strategies if 'MeanReversion' in s['name']]
    
    print(f"\n🎯 Validating {len(strategies_to_test)} strategies")
    
    validation_results = []
    
    for strategy_config in strategies_to_test:
        try:
            result = run_strategy_validation(
                strategy_config=strategy_config,
                validation_config=validation_config,
                ohlc_data=ohlc_data,
                price_data=price_data,
                output_dir=output_dir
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