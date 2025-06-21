"""
Phase 5 Enhanced Validation Example

Demonstrates the complete 5-layer validation system with:
1. Dynamic stepping for lookahead prevention
2. Both percentage-based and fixed-cost commission modeling
3. LSM position sizing as final validation layer
4. Comprehensive robustness testing
"""

import sys
import os
from datetime import date, datetime, timedelta
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import DataFetcher
from src.preprocessing import compute_log_returns, align_signals_and_prices
from src.backtest import Backtester
from src.strategies import MovingAverageCrossStrategy
from src.tests import comprehensive_robustness_test, lsm_validation_test
from src.position_sizing import find_optimal_f
from src.metrics import compute_lsm_metrics, simulate_equity_curve


def main():
    """Run comprehensive Phase 5 validation example"""
    
    print("🚀 PHASE 5 ENHANCED VALIDATION FRAMEWORK 🚀")
    print("=" * 60)
    print("Features demonstrated:")
    print("✅ Dynamic stepping for lookahead prevention")
    print("✅ Fixed-cost and percentage-based commissions")
    print("✅ 5-layer validation system with LSM final phase")
    print("✅ Comprehensive robustness testing")
    print("✅ LSM position sizing with empirical distributions")
    print("✅ Logarithmic differences for all calculations")
    print("=" * 60)
    
    # 1. Data Fetching
    print("\n1. Fetching historical data...")
    fetcher = DataFetcher()
    
    # Get Bitcoin data for testing
    end_date = date.today()
    start_date = end_date - timedelta(days=500)  # ~1.5 years of data
    
    try:
        data = fetcher.get_historical('BTC-USD', start_date, end_date)
        print(f"   Downloaded {len(data)} days of BTC-USD data")
        print(f"   Date range: {data.index[0].date()} to {data.index[-1].date()}")
        
        # Convert close prices to log returns for backtesting
        log_returns = compute_log_returns(data['Close'])
        print(f"   Calculated {len(log_returns)} log returns")
        print(f"   Mean daily log return: {log_returns.mean():.6f}")
        print(f"   Daily volatility (std): {log_returns.std():.6f}")
        
    except Exception as e:
        print(f"   Error downloading data: {e}")
        return
    
    # 2. Test Dynamic Stepping Backtester
    print("\n2. Testing Enhanced Backtester with Dynamic Stepping...")
    
    # Test with percentage-based commissions
    backtester_pct = Backtester(
        initial_capital=10000.0,
        estimated_trade_size_pct=0.10,  # 10% of capital per trade
        slippage=0.001,
        commission=0.001,  # 0.1% commission rate
        commission_type='percentage',
        dynamic_stepping=True,
        lookahead_period=3  # Skip 3 bars after entry
    )
    
    # Test with fixed-cost commissions
    backtester_fixed = Backtester(
        initial_capital=10000.0,
        estimated_trade_size_pct=0.10,  # 10% of capital per trade
        slippage=0.001,
        commission=0.001,
        commission_type='fixed',
        fixed_cost_per_trade=10.0,  # $10 per trade
        dynamic_stepping=True,
        lookahead_period=3
    )
    
    # Generate simple signals for testing
    strategy = MovingAverageCrossStrategy({'fast_window': 10, 'slow_window': 30})
    signals = strategy.generate_signals(data)
    
    # Test both commission types
    print("   Testing percentage-based commissions...")
    result_pct = backtester_pct.run_backtest(signals, log_returns)
    print(f"     Total return (log): {result_pct['total_return']:.4f}")
    print(f"     Total return (%): {(np.exp(result_pct['total_return']) - 1)*100:.2f}%")
    print(f"     Number of trades: {result_pct['num_trades']}")
    print(f"     Commission cost per trade: {result_pct.get('commission_cost_per_trade_pct', 0)*100:.3f}%")
    print(f"     Total commission cost: {result_pct.get('total_commission_costs', 0)*100:.3f}%")
    print(f"     Dynamic stepping used: {result_pct.get('dynamic_stepping_used', False)}")
    
    print("   Testing fixed-cost commissions...")
    result_fixed = backtester_fixed.run_backtest(signals, log_returns)
    print(f"     Total return (log): {result_fixed['total_return']:.4f}")
    print(f"     Total return (%): {(np.exp(result_fixed['total_return']) - 1)*100:.2f}%")
    print(f"     Number of trades: {result_fixed['num_trades']}")
    print(f"     Commission cost per trade: {result_fixed.get('commission_cost_per_trade_pct', 0)*100:.3f}%")
    print(f"     Total commission cost: {result_fixed.get('total_commission_costs', 0)*100:.3f}%")
    print(f"     Commission type: {result_fixed.get('commission_type', 'unknown')}")
    
    # Show commission calculation details
    print("\n   Commission Calculation Details:")
    print(f"     Initial capital: ${backtester_pct.initial_capital:,.0f}")
    print(f"     Estimated trade size: {backtester_pct.estimated_trade_size_pct*100:.0f}% = ${backtester_pct.initial_capital * backtester_pct.estimated_trade_size_pct:,.0f}")
    
    pct_commission_pct = backtester_pct._calculate_commission_cost_percentage()
    fixed_commission_pct = backtester_fixed._calculate_commission_cost_percentage()
    print(f"     Percentage commission: {pct_commission_pct*100:.3f}% per side")
    print(f"     Fixed commission: {fixed_commission_pct*100:.3f}% per side (${backtester_fixed.fixed_cost_per_trade:.0f} / ${backtester_fixed.initial_capital * backtester_fixed.estimated_trade_size_pct:,.0f})")
    
    # 3. Test LSM Validation on Realized Returns
    print("\n3. Testing LSM Validation on Realized Trade Returns...")
    
    if 'trade_returns' in result_pct and len(result_pct['trade_returns']) > 0:
        # Use trade returns directly (already in log return format with commissions applied)
        trade_returns = result_pct['trade_returns']
        
        # Calculate position size used in backtesting
        position_size_per_trade = backtester_pct.initial_capital * backtester_pct.estimated_trade_size_pct
        
        print(f"   Generated {len(trade_returns)} realized trade returns (net of commissions)")
        print(f"   Mean return per trade: {np.mean(trade_returns):.6f}")
        print(f"   Std return per trade: {np.std(trade_returns):.6f}")
        print(f"   Position size per trade: ${position_size_per_trade:.2f}")
        print(trade_returns)
        # Apply LSM validation
        lsm_result = lsm_validation_test(
            realized_trade_returns=trade_returns,
            n_clusters=8,
            max_dd_threshold=0.20,
            use_car=True,
            car_confidence=0.95,
            position_size_per_trade=position_size_per_trade
        )
        
        print("   LSM Validation Results:")
        print(f"     Optimization success: {lsm_result['lsm_optimization_success']}")
        print(f"     Optimal f: {lsm_result['optimal_f']:.4f}")
        print(f"     Optimal GHPR: {lsm_result['optimal_ghpr']:.4f}")
        print(f"     Constraint satisfied: {lsm_result['constraint_satisfied']}")
        print(f"     LSM validation pass: {lsm_result['lsm_pass']}")
        
        if lsm_result['final_metrics']:
            metrics = lsm_result['final_metrics']
            print(f"     Final RoMaD: {metrics.get('romad', 0):.4f}")
            print(f"     Final Max DD: {metrics.get('max_drawdown', 0):.4f}")
    else:
        print("   No trades generated for LSM validation")
    
    # 4. Comprehensive 5-Layer Robustness Testing
    print("\n4. Running Comprehensive 5-Layer Robustness Testing...")
    
    # Define parameter grid for testing
    param_grid = {
        'fast_window': [5, 10, 15],
        'slow_window': [20, 30, 40]
    }
    
    # Run comprehensive robustness test with all 5 layers
    try:
        comprehensive_results = comprehensive_robustness_test(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            data=data,
            alpha=0.05,
            n_permutations=50,  # Reduced significantly for testing re-optimization approach
            n_monkey_strategies=50,
            apply_lsm=True,
            dynamic_stepping=True,
            lookahead_period=3,
            commission_type='percentage',
            random_state=42
        )
        
        print("   5-Layer Validation Results:")
        print(f"     Layers passed: {comprehensive_results['layers_passed']}/{comprehensive_results['total_layers']}")
        print(f"     Robustness rating: {comprehensive_results['robustness_rating']}")
        print(f"     Deployment ready: {comprehensive_results['deployment_ready']}")
        print()
        print("   Individual Layer Results:")
        print(f"     Layer 1 (In-Sample Optimization): {comprehensive_results['layer_1_in_sample_optimization']}")
        print(f"     Layer 2 (In-Sample Permutation): {comprehensive_results['layer_2_in_sample_permutation']}")
        print(f"     Layer 3 (Walk-Forward): {comprehensive_results['layer_3_walk_forward']}")
        print(f"     Layer 4 (WF Permutation): {comprehensive_results['layer_4_walk_forward_permutation']}")
        print(f"     Layer 5 (LSM Validation): {comprehensive_results['layer_5_lsm_validation']}")
        print(f"     Optional (Monkey Test): {comprehensive_results.get('optional_monkey_test', 'SKIPPED')}")
        
        print(f"     Optimization performed: {comprehensive_results.get('optimization_performed', False)}")
        if comprehensive_results.get('best_parameters_used'):
            print(f"     Best parameters found: {comprehensive_results['best_parameters_used']}")
        
        # Show detailed LSM results if available
        if 'lsm_validation_test' in comprehensive_results:
            lsm_details = comprehensive_results['lsm_validation_test']
            if not isinstance(lsm_details, dict) or 'error' not in lsm_details:
                print("\n   Detailed LSM Results:")
                print(f"     Optimal position size: {lsm_details.get('optimal_f', 0):.4f}")
                print(f"     Expected GHPR: {lsm_details.get('optimal_ghpr', 0):.4f}")
                print(f"     Risk constraint satisfied: {lsm_details.get('constraint_satisfied', False)}")
                
                if lsm_details.get('final_metrics'):
                    final_metrics = lsm_details['final_metrics']
                    print(f"     Final portfolio metrics:")
                    print(f"       - RoMaD: {final_metrics.get('romad', 0):.4f}")
                    print(f"       - Max Drawdown: {final_metrics.get('max_drawdown', 0):.4f}")
                    print(f"       - Profit Factor: {final_metrics.get('profit_factor', 0):.4f}")
        
    except Exception as e:
        print(f"   Comprehensive testing failed: {e}")
        import traceback
        traceback.print_exc()
    
    # 5. Feature Comparison: Dynamic vs Static Stepping
    print("\n5. Feature Comparison: Dynamic vs Static Stepping...")
    
    # Test without dynamic stepping
    backtester_static = Backtester(
        initial_capital=10000.0,
        estimated_trade_size_pct=0.10,
        dynamic_stepping=False,
        commission_type='percentage'
    )
    
    result_static = backtester_static.run_backtest(signals, log_returns)
    
    print("   Dynamic Stepping Comparison:")
    print(f"     Dynamic stepping trades: {result_pct['num_trades']}")
    print(f"     Static stepping trades: {result_static['num_trades']}")
    print(f"     Dynamic stepping return: {(np.exp(result_pct['total_return']) - 1)*100:.2f}%")
    print(f"     Static stepping return: {(np.exp(result_static['total_return']) - 1)*100:.2f}%")
    print(f"     Difference in trades: {result_static['num_trades'] - result_pct['num_trades']}")
    
    # 6. Commission Type Comparison
    print("\n6. Commission Type Impact Analysis...")
    
    print("   Commission Cost Comparison:")
    pct_cost = result_pct.get('total_commission_costs', 0)
    fixed_cost = result_fixed.get('total_commission_costs', 0)
    print(f"     Percentage-based total cost: {pct_cost*100:.3f}%")
    print(f"     Fixed-cost total cost: {fixed_cost*100:.3f}%")
    print(f"     Cost difference: {abs(fixed_cost - pct_cost)*100:.3f}%")
    print(f"     More expensive: {'Fixed' if fixed_cost > pct_cost else 'Percentage'}")
    
    # Show detailed commission breakdown
    if result_pct['num_trades'] > 0:
        print(f"     Percentage commission per trade: {result_pct.get('commission_cost_per_trade_pct', 0)*100:.3f}%")
    if result_fixed['num_trades'] > 0:
        print(f"     Fixed commission per trade: {result_fixed.get('commission_cost_per_trade_pct', 0)*100:.3f}%")
    
    print("\n" + "=" * 60)
    print("✅ PHASE 5 ENHANCED VALIDATION COMPLETE")
    print("=" * 60)
    print("Key Features Demonstrated:")
    print("🔹 Dynamic stepping prevents lookahead bias")
    print("🔹 Flexible commission modeling (% and fixed)")
    print("🔹 5-layer validation system with LSM final phase")
    print("🔹 Comprehensive robustness assessment")
    print("🔹 LSM position sizing with empirical distributions")
    print("🔹 Realistic trade execution with enhanced costs")
    print("🔹 Logarithmic differences throughout backtesting")
    
    print("\nImplementation Status:")
    print("✅ Dynamic stepping implemented")
    print("✅ Fixed-cost commissions implemented") 
    print("✅ 5-layer validation system implemented")
    print("✅ LSM integration as final validation phase")
    print("✅ Enhanced backtesting with realistic fills")
    print("✅ Comprehensive robustness testing framework")
    print("✅ Logarithmic differences for all calculations")


if __name__ == "__main__":
    main() 