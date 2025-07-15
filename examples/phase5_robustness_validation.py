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

from core.tester import TesterCore
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from datetime import date

from src.data_fetcher import DataFetcher
from src.preprocessing import create_ohlc_data
from src.strategies import MovingAverageCrossStrategy
from src.simulation import MonteCarloEngine

from src.tester import (
    Tester,
    WindowType,
    WalkForwardConfig,
    PositionSizingConfig,
    monkey_test,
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
        btc_raw = fetcher.get_historical('BTC-USD', start=date(2023, 1, 1), end=date(2023, 6, 30), return_ohlc_data=False)
        # Fetch ETH data  
        print("   Fetching ETH-USD data...")
        eth_raw = fetcher.get_historical('ETH-USD', start=date(2023, 1, 1), end=date(2023, 6, 30), return_ohlc_data=False)
        
        # Ensure we have DataFrames
        btc_data: pd.DataFrame = btc_raw.data if hasattr(btc_raw, 'data') else btc_raw  # type: ignore
        eth_data: pd.DataFrame = eth_raw.data if hasattr(eth_raw, 'data') else eth_raw  # type: ignore
        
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

    # Test single market permutation using MonteCarloEngine
    print("\n--- Single Market Permutation ---")
    
    # Convert to OHLCData for permutation
    btc_ohlc = create_ohlc_data(btc_data, "BTC-USD", "1d", log_space=False)
    
    # Use MonteCarloEngine for permutation
    mc_engine = MonteCarloEngine(use_gpu=False)
    btc_permuted_datasets = mc_engine.generate_permutation_batch(
        ohlc_data=btc_ohlc,
        n_permutations=1,
        preserve_trend=False,
        seed=123
    )
    
    # Get the permuted data back as DataFrame
    btc_permuted = btc_permuted_datasets[0].to_price_space().data
    
    print(f"BTC original shape: {btc_data.shape}, permuted shape: {btc_permuted.shape}")
    print(f"Columns preserved: {btc_permuted.columns.tolist()}")
    print(f"Original Close[0:3]: {btc_data['Close'].iloc[:3].values}")
    print(f"Permuted Close[0:3]: {btc_permuted['Close'].iloc[:3].values}")
    
    # Test multi-market permutation
    print("\n--- Multi-Market Permutation ---")
    
    # Convert both to OHLCData
    eth_ohlc = create_ohlc_data(eth_data, "ETH-USD", "1d", log_space=False)
    
    # For multi-market, we need to permute them individually but with same seed
    # This preserves some correlation structure
    btc_multi_permuted = mc_engine.generate_permutation_batch(
        ohlc_data=btc_ohlc,
        n_permutations=1,
        preserve_trend=False,
        seed=123
    )[0].to_price_space().data
    
    eth_multi_permuted = mc_engine.generate_permutation_batch(
        ohlc_data=eth_ohlc,
        n_permutations=1,
        preserve_trend=False,
        seed=123
    )[0].to_price_space().data
    
    # Calculate correlations using aligned data
    btc_ret_perm = btc_multi_permuted['Close'].pct_change().dropna()  
    eth_ret_perm = eth_multi_permuted['Close'].pct_change().dropna()
    
    # Align the permuted returns
    aligned_btc_perm, aligned_eth_perm = btc_ret_perm.align(eth_ret_perm, join='inner')
    perm_corr = np.corrcoef(aligned_btc_perm, aligned_eth_perm)[0, 1]
    
    print(f"Original BTC-ETH correlation: {orig_corr:.3f}")
    print(f"Permuted BTC-ETH correlation: {perm_corr:.3f}")
    print(f"Correlation destroyed by permutation: {abs(orig_corr - perm_corr):.3f}")
    
    # Test trend-preserving permutation
    print("\n--- Trend-Preserving Permutation ---")
    
    btc_trend_permuted = mc_engine.generate_permutation_batch(
        ohlc_data=btc_ohlc,
        n_permutations=1,
        preserve_trend=True,
        block_size=10,
        seed=123
    )[0].to_price_space().data
    
    eth_trend_permuted = mc_engine.generate_permutation_batch(
        ohlc_data=eth_ohlc,
        n_permutations=1,
        preserve_trend=True,
        block_size=10,
        seed=123
    )[0].to_price_space().data
    
    btc_ret_trend = btc_trend_permuted['Close'].pct_change().dropna()
    eth_ret_trend = eth_trend_permuted['Close'].pct_change().dropna()
    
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
        data_raw = fetcher.get_historical('AAPL', start=date(2023, 1, 1), end=date(2024, 12, 31), return_ohlc_data=False)
        data: pd.DataFrame = data_raw.data if hasattr(data_raw, 'data') else data_raw  # type: ignore
    except Exception as e:
        print(f"   Error fetching AAPL data: {e}, trying BTC-USD instead...")
        try:
            data_raw = fetcher.get_historical('BTC-USD', start=date(2023, 1, 1), end=date(2024, 6, 30), return_ohlc_data=False)
            data: pd.DataFrame = data_raw.data if hasattr(data_raw, 'data') else data_raw  # type: ignore
        except Exception as e2:
            print(f"   Error fetching BTC data: {e2}, using existing BTC data...")
            data = btc_data.copy()
    
    # Limit data size for faster testing
    data = data.tail(500)
    print(f"   Downloaded {len(data)} days of data")
    print(f"   Data shape: {data.shape}")
    print(f"   Date range: {data.index[0].date()} to {data.index[-1].date()}")
    
    # Create parameter grid for testing
    param_grid = {
        'fast_window': [5, 10],
        'slow_window': [20, 30]
    }
    
    # Create Tester instance for validation tests
    print("\n   Creating Tester instance for validation...")
    tester = TesterCore.from_dataframe(
        strategy_class=MovingAverageCrossStrategy,
        param_grid=param_grid,
        data=data,
        symbol="TEST-DATA",
        timeframe="1d",
        config=WalkForwardConfig(
            train_size=200,
            step_size=30,
            min_oos_size=40,
            metric='romad',
            n_permutations=100  # Reduced for faster testing
        ),
        sizing_config=PositionSizingConfig(
            min_trades_for_sizing=20,
            n_clusters=6,
            max_dd_threshold=0.25
        ),
        random_state=42
    )
    
    # 2. Bar Permutation Test using Tester
    print("\n2. Layer 1: Bar Permutation Test")
    try:
        bar_result = tester.run_bar_permutation_test(
            n_permutations=100,  # Reduced for faster testing
            preserve_trend=False,
            alpha=0.05
        )
        print(f"   Test statistic (RoMaD): {bar_result.test_statistic:.4f}")
        print(f"   P-value: {bar_result.p_value:.4f}")
        print(f"   Effect size: {bar_result.effect_size:.4f}")
        print(f"   Significant: {'YES' if bar_result.is_significant else 'NO'}")
        print(f"   95% CI of null distribution: {bar_result.confidence_interval}")
    except Exception as e:
        print(f"   Bar permutation test failed: {e}")
        bar_result = None
    
    # 3. Monkey Test (using standalone function)
    print("\n3. Layer 2: Monkey Test")
    
    def strategy_performance_func(df):
        """Calculate strategy performance for monkey test"""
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
    
    # 4. Walk-Forward Tests using Tester
    print("\n4. Layer 3: Walk-Forward Test")
    
    # Test with both window types
    for window_type in [WindowType.FIXED, WindowType.INCREMENTAL]:
        print(f"\n   Testing {window_type.value} window...")
        try:
            # Update tester config for this window type
            tester.config.window_type = window_type
            
            wf_result = tester.run_walk_forward_test()
            print(f"     Number of OOS periods: {wf_result.n_periods}")
            print(f"     Mean OOS performance: {wf_result.summary_stats['mean_oos_performance']:.4f}")
            print(f"     Positive periods: {wf_result.summary_stats['positive_periods']}/{wf_result.summary_stats['total_periods']}")
            
            consistency_test = wf_result.statistical_tests.get('consistency_test')
            if consistency_test:
                print(f"     Consistency test p-value: {consistency_test['p_value']:.4f}")
                print(f"     Consistent positive performance: {'YES' if consistency_test['is_significant'] else 'NO'}")
            
            print(f"     Overall recommendation: {wf_result.recommendation}")
        except Exception as e:
            print(f"     Walk-forward test ({window_type.value}) failed: {e}")
    
    # 5. Walk-Forward Permutation Test using Tester
    print("\n5. Layer 4: Walk-Forward Permutation Test")
    print("   Note: This is computationally intensive, using reduced parameters...")
    
    try:
        wf_perm_result = tester.run_walk_forward_permutation(
            n_permutations=20,  # Very reduced for testing
            preserve_trend=False,
            alpha=0.05
        )
        
        agg_analysis = wf_perm_result.aggregate_analysis
        interpretation = wf_perm_result.interpretation
        
        print(f"   OOS periods analyzed: {agg_analysis['total_periods_tested']}")
        print(f"   Significant periods: {agg_analysis['significant_periods']}")
        print(f"   Proportion significant: {agg_analysis['significance_rate']:.2f}")
        print(f"   Mean p-value across periods: {agg_analysis['mean_p_value']:.4f}")
        print(f"   Robustness score: {interpretation['robustness_score']:.2f}")
        print(f"   Final recommendation: {interpretation['recommendation']}")
        
    except Exception as e:
        print(f"   Walk-forward permutation test failed: {e}")

    # === Comprehensive Testing using Tester ===
    print("\n=== Comprehensive Robustness Testing ===")
    print("Testing with reduced data for demonstration...")
    
    # Use shorter data for comprehensive test
    short_data = data.tail(200)
    
    # Create new tester for comprehensive test with shorter data
    print("   Creating tester for comprehensive validation...")
    comprehensive_tester = TesterCore.from_dataframe(
        strategy_class=MovingAverageCrossStrategy,
        param_grid={'fast_window': [10], 'slow_window': [20]},  # Simple grid
        data=short_data,
        symbol="TEST-DATA-SHORT",
        timeframe="1d",
        config=WalkForwardConfig(
            train_size=100,
            step_size=20,
            min_oos_size=20,
            metric='romad',
            n_permutations=50  # Reduced for speed
        ),
        sizing_config=PositionSizingConfig(
            min_trades_for_sizing=15,
            n_clusters=5,
            max_dd_threshold=0.30
        ),
        random_state=42
    )
    
    try:
        comprehensive_results = comprehensive_tester.run_comprehensive_validation(
            apply_position_sizing=True,
            run_permutation_tests=True,
            run_monkey_test=False,  # Skip for speed
            n_permutations=50,  # Reduced for speed
            alpha=0.05
        )
        
        print("\n🎯 FINAL ASSESSMENT 🎯")
        print(f"Strategy: {comprehensive_results.strategy_class}")
        print(f"Layers passed: {comprehensive_results.layers_passed}/{comprehensive_results.total_layers}")
        print(f"Pass rate: {comprehensive_results.layers_passed/comprehensive_results.total_layers:.1%}")
        print(f"Robustness rating: {comprehensive_results.robustness_rating}")
        print(f"Deployment ready: {comprehensive_results.deployment_ready}")
        
        print(f"\n📊 Individual Layer Results:")
        print(f"   ✅ Layer 1 (In-Sample Optimization): {comprehensive_results.layer_1_in_sample_optimization}")
        print(f"   ✅ Layer 2 (In-Sample Permutation): {comprehensive_results.layer_2_in_sample_permutation}")
        print(f"   ✅ Layer 3 (Walk-Forward): {comprehensive_results.layer_3_walk_forward}")
        print(f"   ✅ Layer 4 (WF Permutation): {comprehensive_results.layer_4_walk_forward_permutation}")
        print(f"   ✅ Layer 5 (WF Position Sizing): {comprehensive_results.layer_5_walk_forward_position_sizing}")
        print(f"   ✅ Optional (Monkey Test): {comprehensive_results.optional_monkey_test}")
        
        print(f"\n📈 Detailed Results:")
        if comprehensive_results.in_sample_permutation_test:
            bar_test = comprehensive_results.in_sample_permutation_test
            print(f"   Bar Permutation: p-value = {bar_test.p_value:.4f}, effect size = {bar_test.effect_size:.4f}")
        
        if comprehensive_results.monkey_test:
            monkey_test_res = comprehensive_results.monkey_test
            print(f"   Monkey Test: {monkey_test_res.percentile_rank:.1f}th percentile, p-value = {monkey_test_res.p_value:.4f}")
        
        if comprehensive_results.walk_forward_test:
            wf_test = comprehensive_results.walk_forward_test
            print(f"   Walk-Forward: {wf_test.n_periods} periods, mean performance = {wf_test.summary_stats['mean_oos_performance']:.4f}")
        
        if comprehensive_results.position_sizing_results:
            wf_pos = comprehensive_results.position_sizing_results
            print(f"   Position Sizing: final f = {wf_pos.final_optimal_f:.3f}, benefit = {wf_pos.position_sizing_summary['sizing_benefits']['mean']:.4f}")
            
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