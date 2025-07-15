"""
Phase 7.2 Enhanced STATN Statistical Validation Example

Demonstrates statistical validation capabilities for regime persistence analysis.
Shows bootstrap testing, confidence intervals, and persistence pattern analysis.
"""

import pandas as pd
import numpy as np
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_fetcher import DataFetcher
from src.preprocessing import create_ohlc_data
from analysis import EnhancedSTATN, RegimeValidator, PersistenceAnalyzer


def create_synthetic_data_with_regimes(n_bars=500):
    """Create synthetic data with known regime patterns for testing"""
    dates = pd.date_range('2022-01-01', periods=n_bars, freq='D')
    np.random.seed(42)
    
    # Create price series with clear regime changes
    base_price = 100
    prices = [base_price]
    
    # Define regime patterns
    volatility_regime = 'low'  # Start with low volatility
    trend_regime = 'neutral'   # Start neutral
    
    for i in range(1, n_bars):
        # Occasional regime switches
        if i % 100 == 0:  # Change regime every 100 bars
            volatility_regime = 'high' if volatility_regime == 'low' else 'low'
        if i % 150 == 0:  # Different frequency for trend
            trend_regime = 'up' if trend_regime != 'up' else 'down'
        
        # Generate returns based on current regime
        vol_factor = 0.005 if volatility_regime == 'low' else 0.025
        trend_factor = 0.001 if trend_regime == 'up' else -0.001 if trend_regime == 'down' else 0
        
        daily_return = trend_factor + np.random.randn() * vol_factor
        prices.append(prices[-1] * (1 + daily_return))
    
    # Create OHLC data
    close_prices = np.array(prices)
    data_df = pd.DataFrame({
        'Open': close_prices * (1 + np.random.randn(n_bars) * 0.001),
        'High': close_prices * (1 + np.abs(np.random.randn(n_bars)) * 0.003),
        'Low': close_prices * (1 - np.abs(np.random.randn(n_bars)) * 0.003),
        'Close': close_prices,
        'Volume': np.random.randint(1000, 10000, n_bars)
    }, index=dates)
    
    return create_ohlc_data(data_df, "SYNTHETIC", "1d", log_space=False)


def demonstrate_basic_statistical_validation():
    """Demonstrate basic statistical validation features"""
    print("=== Phase 7.2: Statistical Validation Demo ===\n")
    
    # Create data with known regime patterns
    print("Creating synthetic data with regime patterns...")
    data = create_synthetic_data_with_regimes(500)
    print(f"Data created: {len(data)} bars from {data.index[0].date()} to {data.index[-1].date()}\n")
    
    print("1. Basic STATN Analysis (Phase 7.1)")
    print("-" * 50)
    
    # Basic analysis without statistical validation
    basic_statn = EnhancedSTATN(
        indicators=['trend', 'volatility', 'momentum'],
        quantile=0.5,
        rolling_window=100
    )
    basic_result = basic_statn.analyze_regimes(data)
    
    print(f"Asset: {basic_result.asset_symbol}")
    print(f"Analysis period: {basic_result.analysis_period[0]} to {basic_result.analysis_period[1]}")
    print(f"Current regime states: {basic_result.current_regime_states}")
    print(f"Current durations: {basic_result.current_durations}")
    
    # Show basic regime change counts
    for indicator, changes in basic_result.regime_changes.items():
        print(f"{indicator.upper()}: {len(changes)} regime changes detected")
    
    print("\n2. Enhanced STATN with Statistical Validation (Phase 7.2)")
    print("-" * 50)
    
    # Enhanced analysis with statistical validation
    enhanced_statn = EnhancedSTATN(
        indicators=['trend', 'volatility', 'momentum'],
        quantile=0.5,
        rolling_window=100,
        enable_statistical_validation=True,
        enable_persistence_analysis=True,
        bootstrap_samples=2000,  # Reduced for demo speed
        statistical_alpha=0.05
    )
    
    enhanced_result = enhanced_statn.analyze_regimes(data)
    
    print(f"Statistical validation enabled: {enhanced_result.statistical_validation is not None}")
    print(f"Persistence analysis enabled: {enhanced_result.persistence_analysis is not None}")
    
    return enhanced_result


def analyze_statistical_validation_results(result):
    """Analyze and display statistical validation results"""
    print("\n3. Statistical Validation Results")
    print("-" * 50)
    
    if result.statistical_validation is None:
        print("❌ No statistical validation results available")
        return
    
    validation = result.statistical_validation
    print(f"Overall risk level: {validation.risk_level}")
    print(f"Significant indicators: {validation.significant_indicators}")
    print(f"Risk factors: {validation.risk_factors}")
    
    # Show persistence test results
    print("\nPersistence Test Results:")
    for indicator, state_tests in validation.persistence_tests.items():
        print(f"\n{indicator.upper()} Indicator:")
        for state, test_result in state_tests.items():
            print(f"  {state} state:")
            print(f"    Current duration: {test_result.current_duration} bars")
            print(f"    P-value: {test_result.p_value:.4f}")
            print(f"    Significant: {'YES' if test_result.is_significant else 'NO'}")
            print(f"    Percentile rank: {test_result.percentile_rank:.1f}%")
            print(f"    Effect size: {test_result.effect_size:.3f}")
    
    # Show confidence intervals
    print("\nConfidence Intervals for Normal Durations:")
    for indicator, state_cis in validation.confidence_intervals.items():
        print(f"\n{indicator.upper()} Indicator:")
        for state, ci in state_cis.items():
            print(f"  {state} state:")
            print(f"    Median duration: {ci.median_duration:.1f} bars")
            print(f"    95% CI: [{ci.lower_bound:.1f}, {ci.upper_bound:.1f}] bars")
            print(f"    Historical count: {ci.historical_count}")


def analyze_persistence_patterns(result):
    """Analyze and display persistence pattern results"""
    print("\n4. Persistence Pattern Analysis")
    print("-" * 50)
    
    if result.persistence_analysis is None:
        print("❌ No persistence analysis results available")
        return
    
    persistence = result.persistence_analysis
    
    # Show anomalous patterns
    if persistence.anomalous_patterns:
        print("🚨 Anomalous Patterns Detected:")
        for anomaly in persistence.anomalous_patterns:
            print(f"  - {anomaly}")
    else:
        print("✅ No anomalous patterns detected")
    
    # Show duration statistics per indicator/state
    print("\nDuration Pattern Analysis:")
    for indicator, state_patterns in persistence.persistence_patterns.items():
        print(f"\n{indicator.upper()} Indicator:")
        for state, pattern in state_patterns.items():
            print(f"  {state} state:")
            print(f"    Mean duration: {pattern.mean_duration:.1f} bars")
            print(f"    Median duration: {pattern.median_duration:.1f} bars")
            print(f"    Standard deviation: {pattern.std_duration:.1f} bars")
            print(f"    Range: {pattern.min_duration} - {pattern.max_duration} bars")
            print(f"    Regime count: {pattern.regime_count}")
            
            # Show temporal trend if detected
            if pattern.duration_trend is not None:
                trend_direction = "increasing" if pattern.duration_trend > 0 else "decreasing"
                print(f"    Duration trend: {trend_direction} ({pattern.duration_trend:.4f})")
            
            # Show recent vs historical comparison
            recent_data = pattern.recent_vs_historical
            if 'change_in_mean' in recent_data:
                change = recent_data['change_in_mean']
                direction = "increase" if change > 0 else "decrease"
                print(f"    Recent change: {abs(change):.1f}% {direction} in mean duration")
    
    # Show cross-indicator correlations if available
    if persistence.correlation_matrix is not None:
        print("\nCross-Indicator Duration Correlations:")
        print(persistence.correlation_matrix.round(3).to_string())


def demonstrate_standalone_components():
    """Demonstrate standalone usage of statistical validation components"""
    print("\n5. Standalone Component Usage")
    print("-" * 50)
    
    # Create sample regime duration data
    np.random.seed(42)
    
    # Simulate historical regime durations (typical pattern)
    historical_durations = []
    for i in range(50):
        # Most regimes are short (5-20 bars) with occasional longer ones
        if np.random.random() < 0.8:
            duration = np.random.randint(5, 21)
        else:
            duration = np.random.randint(30, 81)
        historical_durations.append(duration)
    
    # Current regime is unusually long
    current_duration = 95
    
    print("Standalone RegimeValidator Test:")
    print(f"Historical durations: {len(historical_durations)} observations")
    print(f"Historical mean: {np.mean(historical_durations):.1f} bars")
    print(f"Current duration: {current_duration} bars")
    
    # Test with standalone RegimeValidator
    try:
        validator = RegimeValidator(n_bootstrap=1000, alpha=0.05)
        test_result = validator.test_current_persistence(
            current_duration, historical_durations, "trend_high"
        )
        
        print(f"\nBootstrap Test Results:")
        print(f"P-value: {test_result.p_value:.4f}")
        print(f"Statistically significant: {'YES' if test_result.is_significant else 'NO'}")
        print(f"Percentile rank: {test_result.percentile_rank:.1f}%")
        print(f"Effect size: {test_result.effect_size:.3f}")
        
    except Exception as e:
        print(f"❌ Error in standalone validation: {e}")


def run_comprehensive_demo():
    """Run the comprehensive Phase 7.2 demonstration"""
    try:
        # Main demonstration
        result = demonstrate_basic_statistical_validation()
        analyze_statistical_validation_results(result)
        analyze_persistence_patterns(result)
        demonstrate_standalone_components()
        
        print("\n" + "="*60)
        print("✅ Phase 7.2 Statistical Validation demonstration completed!")
        print("\nKey Features Demonstrated:")
        print("- Bootstrap testing for regime persistence significance")
        print("- Confidence intervals for normal regime durations")
        print("- Multiple testing correction across indicators")
        print("- Persistence pattern analysis and anomaly detection")
        print("- Duration trend analysis and recent vs historical comparison")
        print("- Cross-indicator correlation analysis")
        print("- Integration with Phase 6 simulation framework")
        
        print("\n🎯 Phase 7.2 provides statistical rigor to regime detection!")
        print("Next: Phase 7.3 (Seasonality Analysis)")
        
    except Exception as e:
        print(f"❌ Error during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_comprehensive_demo() 