"""
Phase 6.1: Bootstrap Engine Example

This example demonstrates the basic bootstrap functionality for statistical validation
of trading strategy returns, including automatic method selection and comprehensive
statistical analysis.
"""

import sys
import os
import numpy as np
import pandas as pd

# Add the src directory to the path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simulation import BootstrapEngine, AutocorrelationDetector
from src.simulation.statistical_tests import StatisticalTests


def generate_synthetic_returns(n_days: int = 252, annual_return: float = 0.05, 
                              annual_volatility: float = 0.15, 
                              momentum: float = 0.1) -> np.ndarray:
    """
    Generate synthetic trading returns with realistic characteristics.
    
    Args:
        n_days: Number of trading days
        annual_return: Expected annual return (5% = 0.05)
        annual_volatility: Annual volatility (15% = 0.15)  
        momentum: Momentum effect (autocorrelation)
        
    Returns:
        Array of daily returns
    """
    daily_return_mean = annual_return / 252
    daily_volatility = annual_volatility / np.sqrt(252)
    
    returns = np.zeros(n_days)
    returns[0] = np.random.normal(daily_return_mean, daily_volatility)
    
    for i in range(1, n_days):
        momentum_effect = momentum * returns[i-1]
        returns[i] = np.random.normal(daily_return_mean + momentum_effect, daily_volatility)
    
    return returns


def main():
    """Demonstrate Phase 6.1 bootstrap engine capabilities."""
    print("=" * 60)
    print("Phase 6.1: Bootstrap Engine Demonstration")
    print("=" * 60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # 1. Generate realistic trading data
    print("\n1. Generating Synthetic Trading Returns")
    print("-" * 40)
    
    # Generate three different strategies with different characteristics
    strategies = {
        'Low Vol Strategy': generate_synthetic_returns(
            n_days=252, annual_return=0.03, annual_volatility=0.08, momentum=0.05
        ),
        'Momentum Strategy': generate_synthetic_returns(
            n_days=252, annual_return=0.08, annual_volatility=0.18, momentum=0.25  
        ),
        'Mean Reversion Strategy': generate_synthetic_returns(
            n_days=252, annual_return=0.06, annual_volatility=0.12, momentum=-0.15
        )
    }
    
    for name, returns in strategies.items():
        print(f"{name}:")
        print(f"  Annual Return: {np.mean(returns) * 252:.2%}")
        print(f"  Annual Volatility: {np.std(returns) * np.sqrt(252):.2%}")
        print(f"  Sharpe Ratio: {(np.mean(returns) * 252) / (np.std(returns) * np.sqrt(252)):.3f}")
    
    # 2. Demonstrate autocorrelation detection
    print("\n2. Autocorrelation Analysis")
    print("-" * 40)
    
    detector = AutocorrelationDetector()
    
    for name, returns in strategies.items():
        autocorr = detector.detect_autocorrelation(returns).first_order_acf
        recommended_method = detector.recommend_method(returns)
        
        print(f"{name}:")
        print(f"  Autocorrelation: {autocorr:.4f}")
        print(f"  Recommended Bootstrap Method: {recommended_method}")
    
    # 3. Bootstrap Statistical Testing
    print("\n3. Bootstrap Statistical Analysis")
    print("-" * 40)
    
    engine = BootstrapEngine(
        autocorr_threshold=0.1,
        confidence_level=0.95,
        random_state=42
    )
    
    for name, returns in strategies.items():
        print(f"\n{name} Bootstrap Analysis:")
        print("-" * (len(name) + 20))
        
        # Perform bootstrap t-test
        result = engine.bootstrap_ttest(
            returns,
            null_mean=0.0,  # Test if returns significantly different from zero
            n_bootstrap=5000,
            method='auto',
            ci_method='percentile',
            desired_power=0.8
        )
        
        # Display results
        print(f"  Bootstrap Method Used: {result.method_used}")
        print(f"  Autocorrelation Detected: {result.autocorrelation:.4f}")
        print(f"  Test Statistic (t-stat): {result.statistic:.4f}")
        print(f"  P-value: {result.p_value:.6f}")
        print(f"  Effect Size (Cohen's d): {result.effect_size:.4f}")
        print(f"  Statistical Power: {result.statistical_power:.4f}")
        print(f"  95% Confidence Interval: [{result.confidence_interval[0]:.6f}, {result.confidence_interval[1]:.6f}]")
        print(f"  Sample Size Recommendation: {result.sample_size_recommendation} days")
        
        # Interpretation
        significance = "SIGNIFICANT" if result.p_value < 0.05 else "NOT SIGNIFICANT"
        print(f"  Result: Strategy returns are {significance} (α = 0.05)")
        
        if result.statistical_power < 0.8:
            print(f"  Warning: Low statistical power ({result.statistical_power:.3f})")
            print(f"           Consider collecting {result.sample_size_recommendation} samples for 80% power")
    
    # 4. Demonstrate different confidence interval methods
    print("\n4. Confidence Interval Methods Comparison")
    print("-" * 40)
    
    # Use the momentum strategy for this demonstration
    momentum_returns = strategies['Momentum Strategy']
    
    ci_methods = ['percentile', 'bc']  # Exclude 'bca' for speed in demo
    
    print("Momentum Strategy - 95% Confidence Intervals:")
    for method in ci_methods:
        try:
            ci_lower, ci_upper = engine.confidence_interval(
                np.mean, momentum_returns, 
                n_bootstrap=2000, 
                method=method
            )
            print(f"  {method.upper()}: [{ci_lower:.6f}, {ci_upper:.6f}]")
        except Exception as e:
            print(f"  {method.upper()}: Error - {e}")
    
    # 5. Method Selection Demonstration
    print("\n5. Bootstrap Method Selection")
    print("-" * 40)
    
    # Create data with different autocorrelation characteristics
    test_data = {
        'White Noise': np.random.normal(0.001, 0.02, 200),
        'AR(1) ρ=0.3': None,
        'AR(1) ρ=0.8': None
    }
    
    # Generate AR(1) processes
    ar1_03 = np.zeros(200)
    ar1_03[0] = np.random.normal(0.001, 0.02)
    for i in range(1, 200):
        ar1_03[i] = 0.3 * ar1_03[i-1] + np.random.normal(0.001, 0.02)
    test_data['AR(1) ρ=0.3'] = ar1_03
    
    ar1_08 = np.zeros(200)
    ar1_08[0] = np.random.normal(0.001, 0.02)
    for i in range(1, 200):
        ar1_08[i] = 0.8 * ar1_08[i-1] + np.random.normal(0.001, 0.02)
    test_data['AR(1) ρ=0.8'] = ar1_08
    
    for name, data in test_data.items():
        autocorr = detector.detect_autocorrelation(data).first_order_acf
        method = detector.recommend_method(data, threshold=0.1)
        
        print(f"{name}:")
        print(f"  Autocorrelation: {autocorr:.4f}")
        print(f"  Recommended Method: {method}")
        
        # Quick bootstrap test
        samples = engine.resample(data, n_bootstrap=100, method=method)
        print(f"  Bootstrap Shape: {samples.shape}")
    
    # 6. Performance vs Traditional Methods
    print("\n6. Comparison with Traditional Statistical Tests")
    print("-" * 40)
    
    test_strategy = strategies['Low Vol Strategy']
    
    # Traditional t-test
    stat_tests = StatisticalTests()
    traditional_result = stat_tests.one_sample_ttest(test_strategy, null_mean=0.0)
    traditional_t, traditional_p = traditional_result.t_statistic, traditional_result.p_value
    effect_size = stat_tests.cohens_d(test_strategy, null_mean=0.0)
    
    # Bootstrap test
    bootstrap_result = engine.bootstrap_ttest(
        test_strategy, null_mean=0.0, n_bootstrap=1000, method='auto'
    )
    
    print("Low Vol Strategy Comparison:")
    print(f"  Traditional t-test:")
    print(f"    T-statistic: {traditional_t:.4f}")
    print(f"    P-value: {traditional_p:.6f}")
    print(f"    Effect size: {effect_size:.4f}")
    
    print(f"  Bootstrap test:")
    print(f"    T-statistic: {bootstrap_result.statistic:.4f}")
    print(f"    P-value: {bootstrap_result.p_value:.6f}")
    print(f"    Effect size: {bootstrap_result.effect_size:.4f}")
    print(f"    Method used: {bootstrap_result.method_used}")
    
    print("\n" + "=" * 60)
    print("Phase 6.1 Bootstrap Engine Demonstration Complete!")
    print("=" * 60)
    
    # Summary recommendations
    print("\nKey Takeaways:")
    print("• Bootstrap methods automatically adapt to data characteristics")
    print("• Autocorrelation detection guides method selection")
    print("• Comprehensive statistical analysis includes power and effect sizes")
    print("• Multiple confidence interval methods provide robust inference")
    print("• Integration ready for Phase 6.2 (Block Bootstrap) enhancements")


if __name__ == "__main__":
    main() 