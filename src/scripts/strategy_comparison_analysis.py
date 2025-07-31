#!/usr/bin/env python3
"""
Strategy Comparison Analysis Script

Standalone script for comprehensive multi-strategy comparison analysis.
Generates cross-referenced reports comparing multiple strategies on the same data source.
"""

from datetime import date, timedelta
from pathlib import Path
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.visualization.generators.comparison_generator import (
    ComparisonReportGenerator, 
    StrategyComparisonConfig
)
from src.core.strategies import MovingAverageCrossStrategy, MeanReversionStrategy


def main():
    """Main function for strategy comparison analysis."""
    print("🚀 Strategy Comparison Analysis")
    print("=" * 60)
    
    # Configuration
    config = StrategyComparisonConfig(
        symbol='BTC-USD',  # Can be changed to any symbol supported by DataFetcher
        start_date=date.today() - timedelta(days=730),  # 2 years of data
        end_date=date.today(),
        initial_capital=100000.0,
        position_size_pct=0.20,
        slippage=0.001,
        commission=0.001,
        commission_type='percentage'
    )
    
    # Define strategies to compare with consistent colors
    strategies = [
        {
            'name': 'Moving Average Cross (Fast)',
            'class': MovingAverageCrossStrategy,
            'parameters': {'fast_window': 10, 'slow_window': 30},
            'color': '#1f77b4'  # Blue
        },
        {
            'name': 'Moving Average Cross (Slow)',
            'class': MovingAverageCrossStrategy,
            'parameters': {'fast_window': 20, 'slow_window': 50},
            'color': '#ff7f0e'  # Orange
        },
        {
            'name': 'Mean Reversion (Conservative)',
            'class': MeanReversionStrategy,
            'parameters': {
                'lookback_window': 20, 
                'entry_threshold': 2.0, 
                'exit_threshold': 1.0
            },
            'color': '#2ca02c'  # Green
        },
        {
            'name': 'Mean Reversion (Aggressive)',
            'class': MeanReversionStrategy,
            'parameters': {
                'lookback_window': 10, 
                'entry_threshold': 1.5, 
                'exit_threshold': 0.5
            },
            'color': '#d62728'  # Red
        }
    ]
    
    # Create output directory
    output_dir = Path("comparison_analysis_output")
    output_dir.mkdir(exist_ok=True)
    
    print(f"📊 Analyzing {len(strategies)} strategies on {config.symbol}")
    print(f"📅 Period: {config.start_date} to {config.end_date}")
    print(f"💾 Output directory: {output_dir}")
    
    # Run comparison analysis
    generator = ComparisonReportGenerator()
    
    try:
        results = generator.analyze_strategies(
            config=config,
            strategies=strategies,
            output_dir=output_dir
        )
        
        # Print summary results
        print("\n🎯 Analysis Results Summary:")
        print("-" * 40)
        
        for strategy_result in results['strategy_results']:
            name = strategy_result.name
            total_return = strategy_result.backtest_result.total_return * 100
            num_trades = strategy_result.backtest_result.num_trades
            
            print(f"📈 {name}:")
            print(f"   💰 Total Return: {total_return:.2f}%")
            print(f"   📊 Total Trades: {num_trades}")
        
        # Print report paths
        print("\n📄 Generated Reports:")
        print("-" * 40)
        report_paths = results['report_paths']
        
        print(f"📊 Main Dashboard: {report_paths['dashboard']}")
        print(f"📋 Detailed Comparison: {report_paths['detailed']}")
        print(f"📈 Individual Reports:")
        for strategy_name, path in report_paths['individual'].items():
            print(f"   • {strategy_name}: {path}")
        
        print(f"\n✅ Analysis complete! Open {report_paths['dashboard']} to view results.")
        
    except Exception as e:
        print(f"\n❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def run_custom_analysis():
    """Example of running custom analysis with different parameters."""
    print("\n🔧 Custom Analysis Example")
    print("-" * 40)
    
    # Custom configuration for equity analysis
    equity_config = StrategyComparisonConfig(
        symbol='SPY',  # S&P 500 ETF
        start_date=date(2022, 1, 1),
        end_date=date(2024, 12, 31),
        initial_capital=50000.0,
        position_size_pct=0.15,
        slippage=0.0005,
        commission=0.0005
    )
    
    # Different strategy configurations for equity markets with colors
    equity_strategies = [
        {
            'name': 'Conservative MA Cross',
            'class': MovingAverageCrossStrategy,
            'parameters': {'fast_window': 50, 'slow_window': 200},
            'color': '#1f77b4'  # Blue
        },
        {
            'name': 'Aggressive MA Cross',
            'class': MovingAverageCrossStrategy,
            'parameters': {'fast_window': 5, 'slow_window': 20},
            'color': '#ff7f0e'  # Orange
        }
    ]
    
    # Run custom analysis
    generator = ComparisonReportGenerator()
    
    try:
        results = generator.analyze_strategies(
            config=equity_config,
            strategies=equity_strategies,
            output_dir="custom_equity_analysis"
        )
        
        print("✅ Custom equity analysis complete!")
        return results
        
    except Exception as e:
        print(f"❌ Custom analysis failed: {e}")
        return None


if __name__ == "__main__":
    # Run main analysis
    exit_code = main()
    
    # Uncomment to run custom analysis as well
    # run_custom_analysis()
    
    sys.exit(exit_code)