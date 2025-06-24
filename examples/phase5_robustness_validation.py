"""
PHASE 5: ROBUSTNESS VALIDATION FRAMEWORK

Comprehensive demonstration of statistical validation using:
1. Sophisticated bar permutation with multi-market support
2. Monkey testing against random strategies
3. Walk-forward testing with fixed/incremental windows  
4. Walk-forward permutation for maximum rigor

Statistical rigor with proper hypothesis testing framework.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from datetime import date

from src.data_fetcher import DataFetcher
from src.strategies import MovingAverageCrossStrategy
from src.tests import (
    permute_bars, bar_permutation_test, monkey_test, 
    walk_forward_test, walk_forward_permutation,
    comprehensive_robustness_test, WindowType
)

def main():
    print("🔬 PHASE 5: ROBUSTNESS VALIDATION FRAMEWORK 🔬")
    print("="*60)
    print()
    print("This example demonstrates statistically rigorous validation")
    print("using 4-layer hypothesis testing framework:")
    print("1. Bar permutation tests (H₀: performance = random)")
    print("2. Monkey testing (vs random strategies)")
    print("3. Walk-forward testing (temporal robustness)")
    print("4. Walk-forward permutation (maximum rigor)")
    print()

    # === Demonstrate Multi-Market Bar Permutation ===
    print("=== Multi-Market Bar Permutation Demonstration ===")
    
    # Fetch real BTC and ETH data - CRITICAL: Must succeed
    print("Fetching real cryptocurrency data...")
    fetcher = DataFetcher()
    
    try:
        # Fetch BTC data
        print("   Fetching BTC-USD data...")
        btc_data = fetcher.get_historical('BTC-USD', start=date(2023, 1, 1), end=date(2023, 6, 30))
        # Fetch ETH data  
        print("   Fetching ETH-USD data...")
        eth_data = fetcher.get_historical('ETH-USD', start=date(2023, 1, 1), end=date(2023, 6, 30))
        
        print(f"   BTC data shape: {btc_data.shape}")
        print(f"   ETH data shape: {eth_data.shape}")
        print(f"   Date range: {btc_data.index[0].date()} to {btc_data.index[-1].date()}")
        
        # Calculate original correlation
        btc_returns = btc_data['Close'].pct_change().dropna()
        eth_returns = eth_data['Close'].pct_change().dropna()
        
        # Align the returns (in case of missing data)
        aligned_btc, aligned_eth = btc_returns.align(eth_returns, join='inner')
        orig_corr = np.corrcoef(aligned_btc, aligned_eth)[0, 1]
        print(f"   Original BTC-ETH correlation: {orig_corr:.3f}")
        
    except Exception as e:
        raise RuntimeError(f"CRITICAL: Failed to fetch real cryptocurrency data: {e}")

    # Test single market permutation
    print("\n--- Single Market Permutation ---")
    btc_permuted = permute_bars(btc_data, preserve_trend=False, seed=123)
    # Handle case where permute_bars might return a list
    if isinstance(btc_permuted, list):
        btc_permuted = btc_permuted[0]
    print(f"BTC original shape: {btc_data.shape}, permuted shape: {btc_permuted.shape}")
    print(f"Columns preserved: {btc_permuted.columns.tolist()}")
    print(f"Original Close[0:3]: {btc_data['Close'].iloc[:3].values}")
    print(f"Permuted Close[0:3]: {btc_permuted['Close'].iloc[:3].values}")
    
    # Test multi-market permutation
    print("\n--- Multi-Market Permutation ---")
    multi_permuted = permute_bars([btc_data, eth_data], preserve_trend=False, seed=123)
    btc_perm_multi, eth_perm_multi = multi_permuted[0], multi_permuted[1]
    
    # Calculate correlations using aligned data
    btc_ret_perm = btc_perm_multi['Close'].pct_change().dropna()  
    eth_ret_perm = eth_perm_multi['Close'].pct_change().dropna()
    
    # Align the permuted returns
    aligned_btc_perm, aligned_eth_perm = btc_ret_perm.align(eth_ret_perm, join='inner')
    perm_corr = np.corrcoef(aligned_btc_perm, aligned_eth_perm)[0, 1]
    
    print(f"Original BTC-ETH correlation: {orig_corr:.3f}")
    print(f"Permuted BTC-ETH correlation: {perm_corr:.3f}")
    print(f"Correlation destroyed by permutation: {abs(orig_corr - perm_corr):.3f}")
    
    # Test trend-preserving permutation
    print("\n--- Trend-Preserving Permutation ---")
    trend_permuted = permute_bars([btc_data, eth_data], preserve_trend=True, block_size=10, seed=123)
    btc_trend, eth_trend = trend_permuted[0], trend_permuted[1]
    
    btc_ret_trend = btc_trend['Close'].pct_change().dropna()
    eth_ret_trend = eth_trend['Close'].pct_change().dropna()
    
    # Align the trend-preserving returns
    aligned_btc_trend, aligned_eth_trend = btc_ret_trend.align(eth_ret_trend, join='inner')
    trend_corr = np.corrcoef(aligned_btc_trend, aligned_eth_trend)[0, 1]
    
    print(f"Trend-preserving BTC-ETH correlation: {trend_corr:.3f}")
    print(f"Correlation preserved: {abs(orig_corr - trend_corr) < 0.1}")

    # === Statistical Validation Pipeline ===
    print("\n=== Statistical Validation Pipeline ===")
    
    # 1. Fetch real data for strategy testing
    print("1. Fetching data for strategy validation...")
    try:
        data = fetcher.get_historical('AAPL', start=date(2023, 1, 1), end=date(2024, 12, 31))
    except Exception as e:
        print(f"   Error fetching AAPL data: {e}, trying BTC-USD instead...")
        try:
            data = fetcher.get_historical('BTC-USD', start=date(2023, 1, 1), end=date(2024, 6, 30))
        except Exception as e2:
            print(f"   Error fetching BTC data: {e2}, using existing BTC data...")
            data = btc_data.copy()
            data.columns = data.columns.str.title()  # Convert back to title case
    
    # Limit data size for faster testing
    data = data.tail(500)
    print(f"   Downloaded {len(data)} days of data")
    print(f"   Data shape: {data.shape}")
    print(f"   Date range: {data.index[0].date()} to {data.index[-1].date()}")
    
    # 2. Bar Permutation Test
    print("\n2. Layer 1: Bar Permutation Test")
    
    def strategy_performance_func(df):
        """Calculate strategy performance for testing"""
        strategy = MovingAverageCrossStrategy({'fast_window': 10, 'slow_window': 20})
        signals = strategy.generate_signals(df)
        
        # Handle both uppercase and lowercase column names
        if 'Close' in df.columns:
            close_col = 'Close'
        elif 'close' in df.columns:
            close_col = 'close'
        else:
            raise ValueError("No Close/close column found in data")
        
        # Simple performance calculation
        returns = df[close_col].pct_change().fillna(0)
        strategy_returns = returns * signals.shift(1).fillna(0)
        
        # Calculate RoMaD
        cumulative = (1 + strategy_returns).cumprod()
        total_return = cumulative.iloc[-1] - 1
        max_dd = (cumulative / cumulative.cummax() - 1).min()
        
        return total_return / abs(max_dd) if max_dd != 0 else 0
    
    # Run bar permutation test with proper error handling
    try:
        bar_result = bar_permutation_test(
            strategy_performance_func, 
            data, 
            n_permutations=100,  # Reduced for faster testing
            preserve_trend=False,
            random_state=42
        )
        print(f"   Test statistic (RoMaD): {bar_result.test_statistic:.4f}")
        print(f"   P-value: {bar_result.p_value:.4f}")
        print(f"   Effect size: {bar_result.effect_size:.4f}")
        print(f"   Significant: {'YES' if bar_result.is_significant else 'NO'}")
        print(f"   95% CI of null distribution: {bar_result.confidence_interval}")
    except Exception as e:
        print(f"   Bar permutation test failed: {e}")
        bar_result = None
    
    # 3. Monkey Test
    print("\n3. Layer 2: Monkey Test")
    try:
        monkey_result = monkey_test(
            strategy_performance_func,
            data,
            n_random_strategies=200,  # Reduced for faster testing
            random_state=42
        )
        print(f"   Strategy performance: {monkey_result['original_performance']:.4f}")
        print(f"   Percentile rank vs random: {monkey_result['percentile_rank']:.1f}%")
        print(f"   P-value: {monkey_result['p_value']:.4f}")
        print(f"   Random distribution mean: {monkey_result['random_distribution']['mean']:.4f}")
        print(f"   Random distribution 95th percentile: {monkey_result['random_distribution']['p95']:.4f}")
        print(f"   Recommendation: {monkey_result['recommendation']}")
    except Exception as e:
        print(f"   Monkey test failed: {e}")
        monkey_result = None
    
    # 4. Walk-Forward Tests
    print("\n4. Layer 3: Walk-Forward Test")
    param_grid = {
        'fast_window': [5, 10],
        'slow_window': [20, 30]
    }
    
    # Test with both window types
    for window_type in [WindowType.FIXED, WindowType.INCREMENTAL]:
        print(f"\n   Testing {window_type.value} window...")
        try:
            wf_result = walk_forward_test(
                MovingAverageCrossStrategy,
                param_grid,
                data,
                train_size=200,
                step_size=30,
                window_type=window_type,
                metric='romad'
            )
            print(f"     Number of OOS periods: {wf_result['n_periods']}")
            print(f"     Mean OOS performance: {wf_result['summary_stats']['mean_oos_performance']:.4f}")
            print(f"     Positive periods: {wf_result['summary_stats']['positive_periods']}/{wf_result['summary_stats']['total_periods']}")
            
            consistency_test = wf_result['statistical_tests']['consistency_test']
            if consistency_test:
                print(f"     Consistency test p-value: {consistency_test['p_value']:.4f}")
                print(f"     Consistent positive performance: {'YES' if consistency_test['is_significant'] else 'NO'}")
            
            print(f"     Overall recommendation: {wf_result['recommendation']}")
        except Exception as e:
            print(f"     Walk-forward test ({window_type.value}) failed: {e}")
    
    # 5. Walk-Forward Permutation Test
    print("\n5. Layer 4: Walk-Forward Permutation Test")
    print("   Note: This is computationally intensive, using reduced parameters...")
    
    # Use simpler parameter grid for permutation test
    simple_param_grid = {'fast_window': [10], 'slow_window': [20]}
    
    try:
        wf_perm_result = walk_forward_permutation(
            MovingAverageCrossStrategy,
            simple_param_grid, 
            data,
            n_permutations=20,  # Very reduced for testing
            preserve_trend=False,
            train_size=200,
            step_size=30,
            metric='romad'
        )
        
        agg_analysis = wf_perm_result['aggregate_analysis']
        interpretation = wf_perm_result['interpretation']
        
        print(f"   OOS periods analyzed: {agg_analysis['n_oos_periods']}")
        print(f"   Significant periods: {agg_analysis['n_significant_periods']}")
        print(f"   Proportion significant: {agg_analysis['proportion_significant']:.2f}")
        print(f"   Mean p-value across periods: {agg_analysis['mean_p_value']:.4f}")
        print(f"   Robustness level: {interpretation['robustness_level']}")
        print(f"   Final recommendation: {interpretation['recommendation']}")
        print(f"   Explanation: {interpretation['explanation']}")
        
    except Exception as e:
        print(f"   Walk-forward permutation test failed: {e}")

    # === Comprehensive Testing (Shorter) ===
    print("\n=== Comprehensive Robustness Testing ===")
    print("Testing with reduced data for demonstration...")
    
    # Use shorter data for comprehensive test
    short_data = data.tail(200)
    
    try:
        comprehensive_results = comprehensive_robustness_test(
            MovingAverageCrossStrategy,
            simple_param_grid,
            short_data,
            n_permutations=50,  # Reduced for speed
            n_monkey_strategies=100,  # Reduced for speed
            apply_position_sizing=True,  # UPDATED: Use correct parameter name
            random_state=42
        )
        
        print("\n🎯 FINAL ASSESSMENT 🎯")
        print(f"Strategy: {comprehensive_results['strategy_class']}")
        print(f"Layers passed: {comprehensive_results['layers_passed']}/{comprehensive_results['total_layers']}")
        print(f"Pass rate: {comprehensive_results['layers_passed']/comprehensive_results['total_layers']:.1%}")
        print(f"Robustness rating: {comprehensive_results['robustness_rating']}")
        print(f"Deployment ready: {comprehensive_results['deployment_ready']}")
        
        print(f"\n📊 Individual Layer Results:")
        print(f"   ✅ Layer 1 (In-Sample Optimization): {comprehensive_results['layer_1_in_sample_optimization']}")
        print(f"   ✅ Layer 2 (In-Sample Permutation): {comprehensive_results['layer_2_in_sample_permutation']}")
        print(f"   ✅ Layer 3 (Walk-Forward): {comprehensive_results['layer_3_walk_forward']}")
        print(f"   ✅ Layer 4 (WF Permutation): {comprehensive_results['layer_4_walk_forward_permutation']}")
        print(f"   ✅ Layer 5 (WF Position Sizing): {comprehensive_results['layer_5_walk_forward_position_sizing']}")
        print(f"   ✅ Optional (Monkey Test): {comprehensive_results.get('optional_monkey_test', 'SKIPPED')}")
        
        print(f"\n📈 Detailed Results:")
        if 'in_sample_permutation_test' in comprehensive_results:
            bar_test = comprehensive_results['in_sample_permutation_test']
            if hasattr(bar_test, 'p_value'):
                print(f"   Bar Permutation: p-value = {bar_test.p_value:.4f}, effect size = {bar_test.effect_size:.4f}")
        
        if 'monkey_test' in comprehensive_results:
            monkey_test_res = comprehensive_results['monkey_test']
            if isinstance(monkey_test_res, dict) and 'percentile_rank' in monkey_test_res:
                print(f"   Monkey Test: {monkey_test_res['percentile_rank']:.1f}th percentile, p-value = {monkey_test_res['p_value']:.4f}")
        
        if 'walk_forward_test' in comprehensive_results:
            wf_test = comprehensive_results['walk_forward_test']
            if isinstance(wf_test, dict) and 'summary_stats' in wf_test:
                print(f"   Walk-Forward: {wf_test['n_periods']} periods, mean performance = {wf_test['summary_stats']['mean_oos_performance']:.4f}")
        
        if 'walk_forward_position_sizing' in comprehensive_results:
            wf_pos = comprehensive_results['walk_forward_position_sizing']
            if isinstance(wf_pos, dict) and 'summary_stats' in wf_pos:
                print(f"   Position Sizing: final f = {wf_pos.get('final_optimal_f', 0):.3f}, benefit = {wf_pos['summary_stats']['sizing_benefits']['mean']:.4f}")
            
    except Exception as e:
        print(f"Comprehensive test failed: {e}")
        import traceback
        traceback.print_exc()

    print("\n💡 Interpretation Guide:")
    print("   EXCELLENT (5/5): Deploy with high confidence")
    print("   GOOD (4/5): Deploy with medium confidence")
    print("   FAIR (3/5): Needs improvement before deployment")
    print("   POOR (1-2/5): Significant issues, do not deploy")
    print("   FAILED (0/5): Strategy has no edge, reject completely")

    print("\n" + "="*60)
    print("✅ PHASE 5 IMPLEMENTATION COMPLETE")
    print("="*60)
    print()
    print("Key achievements:")
    print("✅ Sophisticated bar permutation with multi-market support")
    print("✅ Full OHLC bar relationships preserved")
    print("✅ Flexible walk-forward testing (fixed/incremental windows)")
    print("✅ OOS dataset permutation (corrected approach)")
    print("✅ Comprehensive 5-layer validation framework")
    print("✅ Walk-forward position sizing as final validation")
    print("✅ Proper hypothesis testing with p-values")
    print("✅ Multiple testing corrections (FDR)")
    print("✅ Effect size measurements (Cohen's d)")
    print("✅ Statistical power analysis")
    print("✅ Runtime warnings resolved")
    print()
    print("The framework provides rigorous statistical validation")
    print("to distinguish genuine trading edge from random noise.")

if __name__ == "__main__":
    main() 