"""
Phase 5 Enhanced Validation Example

Demonstrates the complete 5-layer validation system with:
1. Dynamic stepping for lookahead prevention
2. Both percentage-based and fixed-cost commission modeling
3. Walk-forward position sizing as final validation layer
4. Comprehensive robustness testing
"""

import sys
import os
from datetime import date, datetime, timedelta
import numpy as np

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import DataFetcher
from src.preprocessing import compute_log_returns, align_signals_and_prices
from src.backtest import Backtester
from src.strategies import MovingAverageCrossStrategy
from src.tests import comprehensive_robustness_test, walk_forward_position_sizing


def main():
    """Run comprehensive Phase 5 validation example"""
    
    print("🚀 PHASE 5 ENHANCED VALIDATION FRAMEWORK 🚀")
    print("=" * 60)
    print("Features demonstrated:")
    print("✅ Dynamic stepping for lookahead prevention")
    print("✅ Fixed-cost and percentage-based commissions")
    print("✅ 5-layer validation system with walk-forward position sizing")
    print("✅ Comprehensive robustness testing")
    print("✅ Walk-forward position sizing with empirical distributions")
    print("✅ Logarithmic differences for all calculations")
    print("=" * 60)
    
    # 1. Data Fetching - Use more data for better position sizing results
    print("\n1. Fetching historical data...")
    fetcher = DataFetcher()
    
    # Get more data for better position sizing validation (2+ years)
    end_date = date.today()
    start_date = end_date - timedelta(days=800)  # ~2.2 years of data
    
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
        dynamic_stepping=True
    )
    
    # Test with fixed-cost commissions
    backtester_fixed = Backtester(
        initial_capital=10000.0,
        estimated_trade_size_pct=0.10,  # 10% of capital per trade
        slippage=0.001,
        commission=0.001,
        commission_type='fixed',
        fixed_cost_per_trade=10.0,  # $10 per trade
        dynamic_stepping=True
    )
    
    # Generate signals with more aggressive parameters for more trades
    strategy = MovingAverageCrossStrategy({'fast_window': 5, 'slow_window': 15})  # More aggressive
    signals = strategy.generate_signals(data)
    
    # Test both commission types
    print("   Testing percentage-based commissions...")
    result_pct = backtester_pct.run_backtest(signals, log_returns)
    print(f"     Total return (log): {result_pct['total_return']:.4f}")
    print(f"     Total return (%): {(np.exp(result_pct['total_return']) - 1)*100:.2f}%")
    print(f"     Number of trades: {result_pct['num_trades']}")
    print(f"     Commission cost per trade: {result_pct.get('commission_cost_per_trade_pct', 0)*100:.3f}%")
    print(f"     Total commission cost: {result_pct.get('total_commission_costs', 0)*100:.3f}%")
    
    print("   Testing fixed-cost commissions...")
    result_fixed = backtester_fixed.run_backtest(signals, log_returns)
    print(f"     Total return (log): {result_fixed['total_return']:.4f}")
    print(f"     Total return (%): {(np.exp(result_fixed['total_return']) - 1)*100:.2f}%")
    print(f"     Number of trades: {result_fixed['num_trades']}")
    print(f"     Commission cost per trade: {result_fixed.get('commission_cost_per_trade_pct', 0)*100:.3f}%")
    print(f"     Total commission cost: {result_fixed.get('total_commission_costs', 0)*100:.3f}%")
    
    # Show commission calculation details
    print("\n   Commission Calculation Details:")
    print(f"     Initial capital: ${backtester_pct.initial_capital:,.0f}")
    print(f"     Estimated trade size: {backtester_pct.estimated_trade_size_pct*100:.0f}% = ${backtester_pct.initial_capital * backtester_pct.estimated_trade_size_pct:,.0f}")
    
    pct_commission_pct = backtester_pct._calculate_commission_cost_percentage()
    fixed_commission_pct = backtester_fixed._calculate_commission_cost_percentage()
    print(f"     Percentage commission: {pct_commission_pct*100:.3f}% per side")
    print(f"     Fixed commission: {fixed_commission_pct*100:.3f}% per side (${backtester_fixed.fixed_cost_per_trade:.0f} / ${backtester_fixed.initial_capital * backtester_fixed.estimated_trade_size_pct:,.0f})")
    
    # 3. Test Walk-Forward Position Sizing with Better Parameters
    print("\n3. Testing Walk-Forward Position Sizing on Strategy...")
    
    # Define more comprehensive parameter grid for better results
    param_grid = {
        'fast_window': [3, 5, 8, 10],      # More aggressive fast windows
        'slow_window': [12, 15, 20, 25]    # Shorter slow windows for more trades
    }
    
    # Run walk-forward position sizing validation with better settings
    try:
        print("   Running walk-forward position sizing (this may take a moment)...")
        wf_position_sizing_result = walk_forward_position_sizing(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            data=data,
            train_size=200,  # Larger training window
            step_size=60,    # Smaller steps for more periods
            min_trades_for_sizing=15,  # Lower threshold for earlier position sizing
            n_clusters=6,    # Fewer clusters for better convergence
            max_dd_threshold=0.25,  # More lenient drawdown threshold
            use_car=True,
            commission_type='percentage'
        )
        
        print("   Walk-Forward Position Sizing Results:")
        print(f"     Total OOS periods: {wf_position_sizing_result['summary_stats']['total_periods']}")
        print(f"     Periods with trades: {wf_position_sizing_result['summary_stats']['periods_with_trades']}")
        print(f"     Periods with position sizing: {wf_position_sizing_result['summary_stats']['periods_with_sizing']}")
        print(f"     Final optimal f: {wf_position_sizing_result['final_optimal_f']:.4f}")
        print(f"     Total accumulated trades: {wf_position_sizing_result['total_accumulated_trades']}")
        
        # Show dual performance results
        unsized_stats = wf_position_sizing_result['summary_stats']['unsized_performance']
        sized_stats = wf_position_sizing_result['summary_stats']['sized_performance']
        sizing_benefits = wf_position_sizing_result['summary_stats']['sizing_benefits']
        
        print(f"     Unsized performance (f=1): mean={unsized_stats['mean']:.4f}, std={unsized_stats['std']:.4f}")
        print(f"     Sized performance (optimal f): mean={sized_stats['mean']:.4f}, std={sized_stats['std']:.4f}")
        print(f"     Sizing benefit: mean={sizing_benefits['mean']:.4f}, positive periods={sizing_benefits['positive_periods']}")
        print(f"     Position sizing validation: {wf_position_sizing_result['recommendation']}")
        
    except Exception as e:
        print(f"   Walk-forward position sizing failed: {e}")
        import traceback
        traceback.print_exc()
    
    # 4. Comprehensive 5-Layer Robustness Testing with Reduced Logging
    print("\n4. Running Comprehensive 5-Layer Robustness Testing...")
    print("   (Reduced logging for cleaner output)")
    
    # Run comprehensive robustness test with all 5 layers
    try:
        comprehensive_results = comprehensive_robustness_test(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            data=data,
            alpha=0.05,
            n_permutations=25,  # Reduced for faster execution and less logging
            n_monkey_strategies=25,  # Reduced for faster execution
            apply_position_sizing=True,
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
        print(f"     Layer 5 (WF Position Sizing): {comprehensive_results['layer_5_walk_forward_position_sizing']}")
        print(f"     Optional (Monkey Test): {comprehensive_results.get('optional_monkey_test', 'SKIPPED')}")
        
        if comprehensive_results.get('best_parameters_used'):
            print(f"     Best parameters found: {comprehensive_results['best_parameters_used']}")
        
        # Show detailed walk-forward position sizing results if available
        if 'walk_forward_position_sizing' in comprehensive_results:
            wf_pos_details = comprehensive_results['walk_forward_position_sizing']
            if isinstance(wf_pos_details, dict) and 'error' not in wf_pos_details:
                print("\n   Detailed Walk-Forward Position Sizing Results:")
                print(f"     Final optimal f: {wf_pos_details.get('final_optimal_f', 0):.4f}")
                print(f"     Total accumulated trades: {wf_pos_details.get('total_accumulated_trades', 0)}")
                
                if wf_pos_details.get('summary_stats'):
                    summary = wf_pos_details['summary_stats']
                    print(f"     Sizing benefit: {summary['sizing_benefits']['mean']:.4f}")
                    print(f"     Positive sizing periods: {summary['sizing_benefits']['positive_periods']}")
        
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
    print("📊 KEY RESULTS SUMMARY:")
    print(f"🔹 Strategy Performance: {(np.exp(result_pct['total_return']) - 1)*100:.1f}% total return with {result_pct['num_trades']} trades")
    print(f"🔹 Position Sizing Success: {wf_position_sizing_result['summary_stats']['periods_with_sizing']}/{wf_position_sizing_result['summary_stats']['total_periods']} periods used position sizing")
    print(f"🔹 Final Optimal f: {wf_position_sizing_result['final_optimal_f']:.3f} ({wf_position_sizing_result['final_optimal_f']*100:.1f}% of capital)")
    print(f"🔹 Sizing Benefit: {wf_position_sizing_result['summary_stats']['sizing_benefits']['mean']:.4f} average improvement")
    print(f"🔹 Validation Layers: {comprehensive_results['layers_passed']}/{comprehensive_results['total_layers']} passed ({comprehensive_results['robustness_rating']} rating)")
    print(f"🔹 Commission Impact: {abs(fixed_cost - pct_cost)*100:.1f}% difference between commission types")
    print("\n🎯 FRAMEWORK CAPABILITIES DEMONSTRATED:")
    print("✅ Walk-forward position sizing with empirical distributions")
    print("✅ Dual performance tracking (sized vs unsized)")
    print("✅ Dynamic stepping for lookahead prevention")
    print("✅ Comprehensive 5-layer validation system")
    print("✅ Flexible commission modeling (percentage and fixed)")
    print("✅ Statistical robustness testing with permutations")
    print("=" * 60)


if __name__ == "__main__":
    main() 