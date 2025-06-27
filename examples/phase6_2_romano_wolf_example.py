"""
Phase 6.2: Romano-Wolf FWER Procedure and Multiple Testing Example

This example demonstrates the Romano-Wolf step-down procedure for controlling
Family-Wise Error Rate (FWER) when testing multiple trading strategies, including
Benjamini-Hochberg FDR control as an alternative and various hypothesis families.
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import Dict

# Add the src directory to the path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from simulation import (
    StrategyValidator,
    MultipleTestingController,
    HypothesisFamilies,
    BootstrapNullGenerator,
    RomanoWolfProcedure,
    BenjaminiHochbergFDR
)


def generate_strategy_returns(
    n_days: int = 252,
    strategy_configs: Dict[str, Dict] = None
) -> Dict[str, np.ndarray]:
    """
    Generate synthetic strategy returns with realistic characteristics.
    
    Args:
        n_days: Number of trading days
        strategy_configs: Configuration for each strategy
        
    Returns:
        Dictionary of strategy name -> returns array
    """
    if strategy_configs is None:
        strategy_configs = {
            'RSI_Momentum': {
                'annual_return': 0.08, 'annual_vol': 0.18, 'autocorr': 0.1
            },
            'MACD_Crossover': {
                'annual_return': 0.06, 'annual_vol': 0.15, 'autocorr': 0.05
            },
            'Bollinger_Bands': {
                'annual_return': 0.04, 'annual_vol': 0.12, 'autocorr': -0.05
            },
            'Moving_Average': {
                'annual_return': 0.05, 'annual_vol': 0.14, 'autocorr': 0.0
            },
            'Mean_Reversion': {
                'annual_return': 0.03, 'annual_vol': 0.10, 'autocorr': -0.15
            },
            'Weak_Signal': {
                'annual_return': 0.01, 'annual_vol': 0.16, 'autocorr': 0.02
            }
        }
    
    strategy_returns = {}
    
    for name, config in strategy_configs.items():
        daily_return = config['annual_return'] / 252
        daily_vol = config['annual_vol'] / np.sqrt(252)
        autocorr = config['autocorr']
        
        # Generate returns with autocorrelation
        returns = np.zeros(n_days)
        returns[0] = np.random.normal(daily_return, daily_vol)
        
        for i in range(1, n_days):
            autocorr_effect = autocorr * returns[i-1]
            returns[i] = np.random.normal(daily_return + autocorr_effect, daily_vol)
        
        strategy_returns[name] = returns
    
    return strategy_returns


def main():
    """Demonstrate Phase 6.2 Romano-Wolf FWER procedure and multiple testing."""
    print("=" * 70)
    print("Phase 6.2: Romano-Wolf FWER Procedure and Multiple Testing Demo")
    print("=" * 70)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # 1. Generate synthetic trading strategies
    print("\n1. Generating Synthetic Trading Strategy Returns")
    print("-" * 50)
    
    strategy_returns = generate_strategy_returns(n_days=300)
    
    print(f"Generated {len(strategy_returns)} trading strategies:")
    for name, returns in strategy_returns.items():
        annual_return = np.mean(returns) * 252
        annual_vol = np.std(returns) * np.sqrt(252)
        sharpe = annual_return / annual_vol if annual_vol > 0 else 0
        print(f"  {name:15s}: Return={annual_return:6.2%}, Vol={annual_vol:6.2%}, Sharpe={sharpe:5.2f}")
    
    # 2. Basic Strategy Validation with Romano-Wolf
    print("\n2. Romano-Wolf FWER Control (Family-Wise Error Rate)")
    print("-" * 50)
    
    validator_rw = StrategyValidator(
        alpha=0.05,
        method='romano_wolf',
        n_bootstrap=2000,
        random_state=42
    )
    
    result_rw = validator_rw.validate_strategy_returns(
        strategy_returns,
        hypothesis_family='returns_vs_zero',
        null_mean=0.0
    )
    
    print("Romano-Wolf Results:")
    print(f"  Method Used: {result_rw.original_result.method_used}")
    print(f"  Significance Level: {result_rw.original_result.alpha}")
    print(f"  Number of Strategies: {result_rw.summary_statistics['num_strategies']}")
    print(f"  Significant Strategies: {len(result_rw.significant_strategies)}")
    print(f"  Insignificant Strategies: {len(result_rw.insignificant_strategies)}")
    print(f"  Estimated Power: {result_rw.original_result.power_analysis.get('estimated_power', 'N/A'):.3f}")
    
    if result_rw.significant_strategies:
        print(f"  ✓ Significant: {', '.join(result_rw.significant_strategies)}")
    if result_rw.insignificant_strategies:
        print(f"  ⚠ Not Significant: {', '.join(result_rw.insignificant_strategies)}")
    
    # 3. Benjamini-Hochberg FDR Control Comparison
    print("\n3. Benjamini-Hochberg FDR Control (False Discovery Rate)")
    print("-" * 50)
    
    validator_fdr = StrategyValidator(
        alpha=0.05,
        method='fdr_bh',
        n_bootstrap=2000,
        random_state=42
    )
    
    result_fdr = validator_fdr.validate_strategy_returns(
        strategy_returns,
        hypothesis_family='returns_vs_zero',
        null_mean=0.0
    )
    
    print("Benjamini-Hochberg Results:")
    print(f"  Method Used: {result_fdr.original_result.method_used}")
    print(f"  Significance Level: {result_fdr.original_result.alpha}")
    print(f"  Significant Strategies: {len(result_fdr.significant_strategies)}")
    print(f"  Insignificant Strategies: {len(result_fdr.insignificant_strategies)}")
    print(f"  FDR Level: {result_fdr.original_result.power_analysis.get('fdr_level', 'N/A'):.3f}")
    
    if result_fdr.significant_strategies:
        print(f"  ✓ Significant: {', '.join(result_fdr.significant_strategies)}")
    if result_fdr.insignificant_strategies:
        print(f"  ⚠ Not Significant: {', '.join(result_fdr.insignificant_strategies)}")
    
    # 4. Method Comparison
    print("\n4. Romano-Wolf vs Benjamini-Hochberg Comparison")
    print("-" * 50)
    
    print(f"Romano-Wolf (FWER Control):")
    print(f"  • Controls probability of ANY false positive ≤ {result_rw.original_result.alpha}")
    print(f"  • More conservative, fewer rejections")
    print(f"  • Rejections: {len(result_rw.significant_strategies)}")
    
    print(f"Benjamini-Hochberg (FDR Control):")
    print(f"  • Controls expected proportion of false positives ≤ {result_fdr.original_result.alpha}")
    print(f"  • More liberal, potentially more rejections")
    print(f"  • Rejections: {len(result_fdr.significant_strategies)}")
    
    # 5. Pairwise Strategy Comparisons
    print("\n5. Pairwise Strategy Comparisons")
    print("-" * 50)
    
    # Select top 4 strategies for pairwise comparison (to keep output manageable)
    top_strategies = dict(sorted(
        strategy_returns.items(),
        key=lambda x: np.mean(x[1]) * 252,  # Sort by annual return
        reverse=True
    )[:4])
    
    pairwise_result = validator_rw.compare_multiple_strategies(
        top_strategies,
        comparison_type='all_pairs'
    )
    
    print(f"Pairwise Comparisons among Top 4 Strategies:")
    print(f"  Total Pairwise Tests: {len(pairwise_result.original_result.hypothesis_descriptions)}")
    print(f"  Significant Differences: {len(pairwise_result.original_result.rejected_hypotheses)}")
    
    if 'significant_pairs' in pairwise_result.summary_statistics:
        significant_pairs = pairwise_result.summary_statistics['significant_pairs']
        if significant_pairs:
            print("  Significant Pairwise Differences:")
            for pair in significant_pairs[:5]:  # Show first 5
                print(f"    • {pair}")
            if len(significant_pairs) > 5:
                print(f"    ... and {len(significant_pairs) - 5} more")
        else:
            print("  No significant pairwise differences detected")
    
    # 6. Best vs Rest Analysis
    print("\n6. Best vs Rest Analysis")
    print("-" * 50)
    
    best_vs_rest_result = validator_rw.validate_strategy_returns(
        strategy_returns,
        hypothesis_family='best_vs_rest'
    )
    
    print("Best vs Rest Results:")
    print(f"  Significant Comparisons: {len(best_vs_rest_result.original_result.rejected_hypotheses)}")
    
    # Determine best strategy
    best_strategy = None
    best_return = -np.inf
    for name, returns in strategy_returns.items():
        annual_return = np.mean(returns) * 252
        if annual_return > best_return:
            best_return = annual_return
            best_strategy = name
    
    print(f"  Best Strategy: {best_strategy} (Annual Return: {best_return:.2%})")
    
    if best_vs_rest_result.significant_strategies:
        print(f"  ✓ Significantly Outperforms: {len(best_vs_rest_result.significant_strategies)} strategies")
    
    # 7. Multiple Significance Levels Testing
    print("\n7. Multiple Significance Levels Testing")
    print("-" * 50)
    
    significance_thresholds = [0.02, 0.04, 0.06, 0.08]  # 2%, 4%, 6%, 8% annual returns
    
    threshold_result = validator_rw.validate_significance_levels(
        strategy_returns,
        significance_thresholds=significance_thresholds
    )
    
    print("Significance Level Testing:")
    print(f"  Tested Thresholds: {[f'{t:.1%}' for t in significance_thresholds]}")
    print(f"  Strategies Meeting Thresholds: {len(threshold_result.significant_strategies)}")
    
    if 'strategy_thresholds' in threshold_result.summary_statistics:
        strategy_thresholds = threshold_result.summary_statistics['strategy_thresholds']
        for strategy, thresholds in strategy_thresholds.items():
            max_threshold = max(thresholds) if thresholds else 0
            print(f"    • {strategy}: Exceeds up to {max_threshold:.1%} threshold")
    
    # 8. Automatic Method Selection
    print("\n8. Automatic Method Selection")
    print("-" * 50)
    
    validator_auto = StrategyValidator(
        alpha=0.05,
        method='auto',  # Automatically choose between Romano-Wolf and FDR
        n_bootstrap=1000,
        random_state=42
    )
    
    # Test with small number of strategies (should use Romano-Wolf)
    small_strategies = dict(list(strategy_returns.items())[:3])
    result_small = validator_auto.validate_strategy_returns(small_strategies)
    print(f"Small Dataset (3 strategies): Selected {result_small.original_result.method_used}")
    
    # Test with larger number (should use FDR)
    result_large = validator_auto.validate_strategy_returns(strategy_returns)
    print(f"Large Dataset (6 strategies): Selected {result_large.original_result.method_used}")
    
    # 9. Detailed Step-Down Analysis
    print("\n9. Detailed Romano-Wolf Step-Down Analysis")
    print("-" * 50)
    
    # Create hypothesis family
    strategy_names = list(strategy_returns.keys())
    returns_matrix = np.column_stack([strategy_returns[name] for name in strategy_names])
    
    family = HypothesisFamilies.returns_vs_zero(returns_matrix, strategy_names)
    
    # Generate bootstrap nulls
    null_generator = BootstrapNullGenerator(random_state=42)
    bootstrap_nulls = null_generator.generate_null_distribution(
        returns_matrix, family, n_bootstrap=1000, method='permutation'
    )
    
    # Apply Romano-Wolf procedure directly
    rw_procedure = RomanoWolfProcedure(alpha=0.05, random_state=42)
    rw_result = rw_procedure.stepdown_procedure(
        family.test_statistics,
        bootstrap_nulls,
        alternative='two-sided'
    )
    
    print("Step-Down Sequence (Strongest to Weakest):")
    print("  Rank | Strategy         | T-Stat | Critical | Decision")
    print("  -----|------------------|--------|----------|----------")
    
    for i, (idx, t_stat, critical, rejected) in enumerate(rw_result.step_down_sequence):
        strategy_name = strategy_names[idx]
        decision = "REJECT" if rejected else "ACCEPT"
        print(f"  {i+1:4d} | {strategy_name:16s} | {t_stat:6.3f} | {critical:8.3f} | {decision}")
    
    # 10. Recommendations Summary
    print("\n10. Summary and Recommendations")
    print("-" * 50)
    
    print("Key Findings:")
    for i, rec in enumerate(result_rw.recommendations[:5], 1):
        print(f"  {i}. {rec}")
    
    print("\nMethodological Insights:")
    print("  • Romano-Wolf provides strong FWER control but may be conservative")
    print("  • Benjamini-Hochberg offers more power but controls FDR, not FWER")
    print("  • Choose Romano-Wolf when false positives are very costly")
    print("  • Choose FDR when discovery power is more important")
    print("  • Consider sample size and effect sizes when interpreting results")
    
    print("\nNext Steps for Real Trading:")
    print("  1. Validate results with out-of-sample data")
    print("  2. Consider transaction costs and market impact")
    print("  3. Implement position sizing and risk management")
    print("  4. Monitor performance and re-validate periodically")
    print("  5. Use walk-forward analysis for robust validation")
    
    print("\n" + "=" * 70)
    print("Phase 6.2 Romano-Wolf FWER Procedure Demo Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main() 