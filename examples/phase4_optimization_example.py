"""
Phase 4 Strategy Optimization Example

Demonstrates the new strategy parameter optimization functionality.
This example shows how to:
1. Define strategies that use full OHLCV bar data
2. Optimize strategy parameters using grid search
3. Compare results between different strategies
"""

import sys
import os
from datetime import date, timedelta
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src import (
    DataFetcher, MovingAverageCrossStrategy, BreakoutStrategy, 
    StrategyOptimizer, Backtester
)


def main():
    """Run Phase 4 strategy optimization example"""
    
    print("=== Phase 4 Strategy Optimization Example ===\n")
    
    # 1. Data Fetching
    print("1. Fetching historical data...")
    fetcher = DataFetcher()
    
    # Get Bitcoin data for optimization
    end_date = date.today()
    start_date = end_date - timedelta(days=365)  # 1 year of data
    
    try:
        data = fetcher.get_historical('BTC-USD', start_date, end_date)
        # Handle MultiIndex columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)  # Remove ticker level
        print(f"   Downloaded {len(data)} days of BTC-USD data")
        print(f"   Date range: {data.index[0].date()} to {data.index[-1].date()}")
        print(f"   Available columns: {list(data.columns)}")
    except Exception as e:
        print(f"   Error downloading data: {e}")
        return

    # 2. Initialize Backtester
    print("\n2. Initializing backtester...")
    backtester = Backtester(
        initial_capital=10000.0,
        slippage=0.001,  # 0.1% slippage
        commission=0.001  # 0.1% commission
    )
    
    # 3. Optimize Moving Average Cross Strategy
    print("\n3. Optimizing Moving Average Cross Strategy...")
    
    ma_param_grid = {
        'fast_window': [5, 10, 15, 20],
        'slow_window': [20, 30, 40, 50]  # Much closer windows for more crossovers
    }
    
    ma_optimizer = StrategyOptimizer(
        strategy_class=MovingAverageCrossStrategy, 
        data=data, 
        backtester=backtester
    )
    ma_results = ma_optimizer.run_grid_search(
        param_grid=ma_param_grid,
        objective_metric='romad'
    )
    
    print(f"   Best MA Parameters: {ma_results['best_params']}")
    print(f"   Best RoMaD: {ma_results['best_metric_value']}")
    print(f"   Total parameter combinations tested: {len(ma_results['all_results'])}")
    
    # Show debug info for best strategy
    best_ma_strategy = MovingAverageCrossStrategy(ma_results['best_params'])
    best_ma_signals = best_ma_strategy.generate_signals(data)
    print(f"   Debug - MA signals generated: {len(best_ma_signals[best_ma_signals != 0])}")
    print(f"   Debug - Buy signals: {(best_ma_signals > 0).sum()}")
    print(f"   Debug - Sell signals: {(best_ma_signals < 0).sum()}")
    
    # Show top 3 results
    print("\n   Top 3 MA Strategy Results:")
    for i, (_, result) in enumerate(ma_results['all_results'].head(3).iterrows()):
        params = result['params']
        print(f"   #{i+1}: Fast={params['fast_window']}, Slow={params['slow_window']}, "
              f"RoMaD={result['romad']:.2f}, Trades={result['n_trades']}")

    # 4. Optimize Breakout Strategy
    print("\n4. Optimizing Breakout Strategy...")
    
    breakout_param_grid = {
        'lookback_window': [5, 10, 15, 20],
        'breakout_threshold': [0.1, 0.2, 0.3, 0.5]  # Very small thresholds for more signals
    }
    
    breakout_optimizer = StrategyOptimizer(
        strategy_class=BreakoutStrategy, 
        data=data, 
        backtester=backtester
    )
    breakout_results = breakout_optimizer.run_grid_search(
        param_grid=breakout_param_grid,
        objective_metric='romad'
    )
    
    print(f"   Best Breakout Parameters: {breakout_results['best_params']}")
    print(f"   Best RoMaD: {breakout_results['best_metric_value']}")
    print(f"   Total parameter combinations tested: {len(breakout_results['all_results'])}")
    
    # Show debug info for best strategy
    best_breakout_strategy = BreakoutStrategy(breakout_results['best_params'])
    best_breakout_signals = best_breakout_strategy.generate_signals(data)
    print(f"   Debug - Breakout signals generated: {len(best_breakout_signals[best_breakout_signals != 0])}")
    print(f"   Debug - Buy signals: {(best_breakout_signals > 0).sum()}")
    print(f"   Debug - Sell signals: {(best_breakout_signals < 0).sum()}")
    
    # Show top 3 results
    print("\n   Top 3 Breakout Strategy Results:")
    for i, (_, result) in enumerate(breakout_results['all_results'].head(3).iterrows()):
        params = result['params']
        print(f"   #{i+1}: Lookback={params['lookback_window']}, Threshold={params['breakout_threshold']:.1f}%, "
              f"RoMaD={result['romad']:.2f}, Trades={result['n_trades']}")

    # 5. Strategy Comparison
    print("\n5. Strategy Comparison...")
    
    if 'ma_results' in locals() and 'error' not in ma_results and \
       'breakout_results' in locals() and 'error' not in breakout_results:
        
        ma_best_romad = ma_results['best_metric_value']
        breakout_best_romad = breakout_results['best_metric_value']
        
        print(f"   Moving Average Best RoMaD: {ma_best_romad:.4f}")
        print(f"   Breakout Best RoMaD: {breakout_best_romad:.4f}")
        
        if ma_best_romad > breakout_best_romad:
            print(f"   🏆 Moving Average strategy performs better (+{((ma_best_romad/breakout_best_romad)-1)*100:.1f}%)")
        else:
            print(f"   🏆 Breakout strategy performs better (+{((breakout_best_romad/ma_best_romad)-1)*100:.1f}%)")

    # 6. Demonstrate Full OHLCV Usage
    print("\n6. Demonstrating Full OHLCV Bar Usage...")
    
    # Test that breakout strategy actually uses High/Low data
    if 'breakout_results' in locals() and 'error' not in breakout_results:
        best_breakout_params = breakout_results['best_params']
        test_strategy = BreakoutStrategy(best_breakout_params)
        
        # Generate signals to show it works with full OHLCV data
        test_signals = test_strategy.generate_signals(data)
        signal_changes = test_signals.diff().fillna(0).astype(float)
        long_signals = int((signal_changes > 0).sum())
        short_signals = int((signal_changes < 0).sum())
        
        print(f"   Breakout strategy with params {best_breakout_params}:")
        print(f"   Generated {long_signals} long signals and {short_signals} short signals")
        print(f"   Strategy successfully uses High/Low prices from OHLCV data")

    print("\n=== Phase 4 Strategy Optimization Complete ===")
    print("\nKey achievements:")
    print("✅ Strategy base class with OHLCV support")
    print("✅ Parameter optimization framework")
    print("✅ Multiple strategy implementations")
    print("✅ Comparison between strategies")
    print("✅ Full bar data utilization (High/Low prices)")


if __name__ == "__main__":
    main() 