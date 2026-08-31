"""
Phase 6.2: Romano-Wolf FWER Procedure and Multiple Testing Example

This example demonstrates the Romano-Wolf step-down procedure for controlling
Family-Wise Error Rate (FWER) when testing multiple trading strategies, including
Benjamini-Hochberg FDR control as an alternative.
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import Dict, Optional
import time
from datetime import date, timedelta

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import DataFetcher
from src.strategies import MovingAverageCrossStrategy, MeanReversionStrategy, BreakoutStrategy
from src.preprocessing import compute_log_returns
from src.backtest import Backtester
from src.optimization import StrategyOptimizer

# Import simulation components
from src.simulation import (
    RomanoWolfProcedure, BenjaminiHochbergFDR, StrategyValidator,
    HypothesisFamily, BootstrapNullGenerator
)
from src.simulation.statistical_tests import StatisticalTests


def generate_strategy_returns(
    n_days: int = 252,
    strategy_configs: Optional[Dict[str, Dict]] = None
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


def generate_bootstrap_null_distributions(
    strategy_returns: Dict[str, np.ndarray],
    n_bootstrap: int = 1000
) -> np.ndarray:
    """Generate bootstrap null distributions for Romano-Wolf procedure."""
    strategy_names = list(strategy_returns.keys())
    n_strategies = len(strategy_names)
    bootstrap_null_distributions = np.zeros((n_bootstrap, n_strategies))
    
    for b in range(n_bootstrap):
        for s, strategy_name in enumerate(strategy_names):
            returns = strategy_returns[strategy_name]
            # Bootstrap resample with replacement
            bootstrap_sample = np.random.choice(returns, size=len(returns), replace=True)
            # Center the bootstrap sample (null hypothesis: mean = 0)
            bootstrap_sample_centered = bootstrap_sample - np.mean(bootstrap_sample)
            # Calculate test statistic for bootstrap sample
            if np.std(bootstrap_sample_centered) > 0:
                bootstrap_null_distributions[b, s] = (
                    np.mean(bootstrap_sample_centered) / 
                    (np.std(bootstrap_sample_centered) / np.sqrt(len(bootstrap_sample_centered)))
                )
            else:
                bootstrap_null_distributions[b, s] = 0.0
    
    return bootstrap_null_distributions


def calculate_test_statistics_and_pvalues(
    strategy_returns: Dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate test statistics and p-values for strategies."""
    test_statistics = []
    p_values = []
    
    for strategy_name, returns in strategy_returns.items():
        # Use our statistical tests module
        t_test_result = StatisticalTests.one_sample_ttest(returns, null_mean=0.0)
        test_statistics.append(t_test_result['t_statistic'])
        p_values.append(t_test_result['p_value'])
    
    return np.array(test_statistics), np.array(p_values)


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
    
    # 2. Calculate test statistics and p-values
    print("\n2. Calculating Test Statistics")
    print("-" * 50)
    
    test_statistics, p_values = calculate_test_statistics_and_pvalues(strategy_returns)
    strategy_names = list(strategy_returns.keys())
    
    print("Strategy Test Statistics:")
    for i, name in enumerate(strategy_names):
        print(f"  {name:15s}: t-stat={test_statistics[i]:6.3f}, p-value={p_values[i]:.4f}")
    
    # 3. Romano-Wolf FWER Control
    print("\n3. Romano-Wolf FWER Control (Family-Wise Error Rate)")
    print("-" * 50)
    
    start_time = time.time()
    
    # Generate bootstrap null distributions
    print("  Generating bootstrap null distributions...")
    bootstrap_null_distributions = generate_bootstrap_null_distributions(
        strategy_returns, n_bootstrap=1000
    )
    
    # Apply Romano-Wolf procedure
    rw_procedure = RomanoWolfProcedure(alpha=0.05, random_state=42)
    rw_result = rw_procedure.stepdown_procedure(
        test_statistics, 
        bootstrap_null_distributions,
        alternative='two-sided'
    )
    
    rw_time = time.time() - start_time
    
    print("Romano-Wolf Results:")
    print(f"  Significance Level: {rw_result.alpha}")
    print(f"  Number of Strategies: {rw_result.num_hypotheses}")
    print(f"  Significant Strategies: {len(rw_result.rejected_hypotheses)}")
    # No power line. The procedure only ever sees a null, so it cannot report power
    # against an alternative of known effect size (P7b, D8); what used to print here
    # was the rejection rate of the null draws, i.e. a size. Power is measured in
    # tests/calibration/test_p7b_power.py.
    print(f"  Smallest Adjusted p-value: {rw_result.adjusted_p_values.min():.4f}")
    print(f"  Computation Time: {rw_time:.2f}s")
    
    if rw_result.rejected_hypotheses:
        significant_strategies = [strategy_names[i] for i in rw_result.rejected_hypotheses]
        print(f"  ✓ Significant: {', '.join(significant_strategies)}")
    
    insignificant_indices = [i for i in range(len(strategy_names)) if i not in rw_result.rejected_hypotheses]
    if insignificant_indices:
        insignificant_strategies = [strategy_names[i] for i in insignificant_indices]
        print(f"  ⚠ Not Significant: {', '.join(insignificant_strategies)}")
    
    # 4. Benjamini-Hochberg FDR Control Comparison
    print("\n4. Benjamini-Hochberg FDR Control (False Discovery Rate)")
    print("-" * 50)
    
    start_time = time.time()
    fdr_procedure = BenjaminiHochbergFDR(alpha=0.05)
    fdr_result = fdr_procedure.fdr_procedure(p_values)
    fdr_time = time.time() - start_time
    
    print("Benjamini-Hochberg Results:")
    print(f"  Significance Level: {fdr_result.alpha}")
    print(f"  Number of Strategies: {fdr_result.num_hypotheses}")
    print(f"  Significant Strategies: {len(fdr_result.rejected_hypotheses)}")
    print(f"  FDR Level: {fdr_result.fdr_level:.3f}")
    print(f"  Computation Time: {fdr_time:.2f}s")
    
    if fdr_result.rejected_hypotheses:
        fdr_significant_strategies = [strategy_names[i] for i in fdr_result.rejected_hypotheses]
        print(f"  ✓ Significant: {', '.join(fdr_significant_strategies)}")
    
    fdr_insignificant_indices = [i for i in range(len(strategy_names)) if i not in fdr_result.rejected_hypotheses]
    if fdr_insignificant_indices:
        fdr_insignificant_strategies = [strategy_names[i] for i in fdr_insignificant_indices]
        print(f"  ⚠ Not Significant: {', '.join(fdr_insignificant_strategies)}")
    
    # 5. Method Comparison
    print("\n5. Romano-Wolf vs Benjamini-Hochberg Comparison")
    print("-" * 50)
    
    print(f"Romano-Wolf (FWER Control):")
    print(f"  • Controls probability of ANY false positive ≤ {rw_result.alpha}")
    print(f"  • More conservative, fewer rejections")
    print(f"  • Rejections: {len(rw_result.rejected_hypotheses)}")
    print(f"  • Computation time: {rw_time:.2f}s")
    
    print(f"Benjamini-Hochberg (FDR Control):")
    print(f"  • Controls expected proportion of false positives ≤ {fdr_result.alpha}")
    print(f"  • More liberal, potentially more rejections")
    print(f"  • Rejections: {len(fdr_result.rejected_hypotheses)}")
    print(f"  • Computation time: {fdr_time:.2f}s")
    
    # 6. Detailed Step-Down Analysis
    print("\n6. Detailed Romano-Wolf Step-Down Analysis")
    print("-" * 50)
    
    print("Step-Down Sequence (Strongest to Weakest):")
    print("  Rank | Strategy         | T-Stat | Critical | Decision")
    print("  -----|------------------|--------|----------|----------")
    
    for i, (idx, t_stat, critical, rejected) in enumerate(rw_result.step_down_sequence):
        strategy_name = strategy_names[idx]
        decision = "REJECT" if rejected else "ACCEPT"
        print(f"  {i+1:4d} | {strategy_name:16s} | {t_stat:6.3f} | {critical:8.3f} | {decision}")
    
    # 7. Statistical Summary
    print("\n7. Statistical Summary")
    print("-" * 50)
    
    print("Key Performance Metrics:")
    for name, returns in strategy_returns.items():
        annual_return = np.mean(returns) * 252
        annual_vol = np.std(returns) * np.sqrt(252)
        sharpe = annual_return / annual_vol if annual_vol > 0 else 0
        
        # Check if significant in either method
        strategy_idx = strategy_names.index(name)
        rw_significant = strategy_idx in rw_result.rejected_hypotheses
        fdr_significant = strategy_idx in fdr_result.rejected_hypotheses
        
        significance_status = ""
        if rw_significant and fdr_significant:
            significance_status = " [RW+FDR]"
        elif rw_significant:
            significance_status = " [RW only]"
        elif fdr_significant:
            significance_status = " [FDR only]"
        
        print(f"  {name:15s}: Return={annual_return:6.2%}, Sharpe={sharpe:5.2f}{significance_status}")
    
    # 8. Recommendations
    print("\n8. Summary and Recommendations")
    print("-" * 50)
    
    print("Key Findings:")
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