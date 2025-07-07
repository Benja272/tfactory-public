#!/usr/bin/env python3
"""
Phase 7.3 Simple Test - Seasonality Analysis

Tests the seasonality analysis and cross-timeframe features.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add parent directory to path for imports
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_fetcher import DataFetcher
from src.analysis import (
    EnhancedSTATN,
    SeasonalityAnalyzer,
    CrossTimeframeAnalyzer,
    STATNConfig
)


def test_seasonality_analysis():
    """Test seasonality pattern detection"""
    print("\n" + "="*50)
    print("Testing Seasonality Analysis")
    print("="*50)
    
    # Create sample regime data with weekly patterns
    dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')
    
    # Create synthetic regime data with weekly seasonality
    regime_data = pd.DataFrame(index=dates)
    
    # Simulate regime changes more frequent on Mondays
    np.random.seed(42)
    regime_changes = []
    for date in dates:
        # Higher probability of regime change on Monday (0) and Friday (4)
        if date.dayofweek == 0:
            prob = 0.3
        elif date.dayofweek == 4:
            prob = 0.25
        else:
            prob = 0.1
        
        regime_changes.append(np.random.random() < prob)
    
    regime_data['regime_change'] = regime_changes
    
    # Simulate persistence durations with weekly patterns
    durations = []
    for date in dates:
        # Longer durations on Tuesday-Thursday
        if date.dayofweek in [1, 2, 3]:
            duration = np.random.randint(10, 30)
        else:
            duration = np.random.randint(5, 15)
        durations.append(duration)
    
    regime_data['duration'] = durations
    
    # Test seasonality analyzer
    analyzer = SeasonalityAnalyzer(min_observations_per_season=20)
    
    # Analyze weekly patterns
    weekly_patterns = analyzer.analyze_weekly_patterns(regime_data)
    
    print("\nWeekly Patterns Detected:")
    for pattern_type, pattern in weekly_patterns.items():
        print(f"\n{pattern_type}:")
        print(f"  Pattern strength: {pattern.pattern_strength:.3f}")
        print(f"  Is significant: {pattern.is_significant}")
        print(f"  P-value: {pattern.p_value:.4f}")
        
        if pattern.seasonal_values:
            print("  Values by day of week:")
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            for day_num, value in sorted(pattern.seasonal_values.items()):
                if isinstance(day_num, int) and day_num < len(days):
                    print(f"    {days[day_num]}: {value:.3f}")
    
    # Test seasonality significance
    test_result = analyzer.test_seasonality_significance(regime_data, 'weekly')
    
    print("\nSeasonality Test Result:")
    print(f"  H-statistic: {test_result.h_statistic:.3f}")
    print(f"  P-value: {test_result.p_value:.4f}")
    print(f"  Is seasonal: {test_result.is_seasonal}")
    print(f"  Effect size (eta²): {test_result.effect_size:.3f}")
    
    return True


def test_cross_timeframe_analysis():
    """Test multi-timeframe regime comparison"""
    print("\n" + "="*50)
    print("Testing Cross-Timeframe Analysis")
    print("="*50)
    
    # Fetch real market data
    fetcher = DataFetcher()
    
    try:
        # Get 2 years of daily data
        end_date = datetime.now()
        start_date = end_date - timedelta(days=730)
        
        data = fetcher.get_historical(
            "AAPL",
            start_date.date(),
            end_date.date()
        )
        
        if data is None or len(data) < 100:
            print("Failed to fetch sufficient data")
            return False
            
        print(f"Fetched {len(data)} days of AAPL data")
        
        # Initialize cross-timeframe analyzer
        config = STATNConfig(
            indicators=['trend', 'volatility'],
            quantile=0.5,
            rolling_window=None  # Static quantiles for simplicity
        )
        
        analyzer = CrossTimeframeAnalyzer(
            statn_config=config,
            alignment_threshold=0.7
        )
        
        # Analyze multiple timeframes
        result = analyzer.analyze_multiple_timeframes(
            data,
            timeframes=['daily', 'weekly', 'monthly']
        )
        
        print(f"\nAnalyzed timeframes: {result.timeframes_analyzed}")
        print(f"Overall consistency: {result.overall_consistency:.3f}")
        
        # Show dominant regimes
        print("\nDominant regimes across timeframes:")
        for indicator, state in result.dominant_regime.items():
            print(f"  {indicator}: {state}")
        
        # Show alignments
        print("\nTimeframe alignments:")
        for (tf1, tf2), alignment in result.alignments.items():
            print(f"  {tf1} vs {tf2}:")
            print(f"    Alignment score: {alignment.alignment_score:.3f}")
            print(f"    Directional consistency: {alignment.directional_consistency:.3f}")
        
        # Show divergences
        if result.timeframe_divergences:
            print("\nTimeframe divergences detected:")
            for divergence in result.timeframe_divergences:
                print(f"  - {divergence}")
        else:
            print("\nNo significant timeframe divergences detected")
        
        # Compare persistence across timeframes
        persistence_comparison = analyzer.compare_timeframe_persistence(
            result.regime_results
        )
        
        print("\nNormalized persistence comparison:")
        for indicator, timeframe_durations in persistence_comparison.items():
            print(f"\n{indicator}:")
            for timeframe, duration in timeframe_durations.items():
                print(f"  {timeframe}: {duration:.1f} days (normalized)")
        
        return True
        
    except Exception as e:
        print(f"Error in cross-timeframe analysis: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_seasonal_quantiles():
    """Test seasonal quantile adjustments"""
    print("\n" + "="*50)
    print("Testing Seasonal Quantile Adjustments")
    print("="*50)
    
    # Create synthetic indicator data with seasonal patterns
    dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')
    
    # Create indicators with different seasonal patterns
    indicator_data = pd.DataFrame(index=dates)
    
    # Trend indicator - higher on Mondays
    trend_values = []
    for date in dates:
        base_value = np.random.normal(0, 1)
        if date.dayofweek == 0:  # Monday
            base_value += 0.5
        elif date.dayofweek == 4:  # Friday
            base_value -= 0.3
        trend_values.append(base_value)
    
    indicator_data['trend'] = trend_values
    
    # Volatility indicator - higher mid-week
    vol_values = []
    for date in dates:
        base_value = np.random.gamma(2, 0.5)
        if date.dayofweek in [2, 3]:  # Wed/Thu
            base_value *= 1.3
        vol_values.append(base_value)
    
    indicator_data['volatility'] = vol_values
    
    # Calculate seasonal quantiles
    analyzer = SeasonalityAnalyzer()
    seasonal_quantiles = analyzer.calculate_seasonal_quantiles(
        indicator_data,
        seasons=['weekly'],
        base_quantile=0.5
    )
    
    print("\nSeasonal Quantile Adjustments:")
    for indicator, quantiles in seasonal_quantiles.items():
        print(f"\n{indicator}:")
        print(f"  Base quantile: {quantiles.base_quantile}")
        print(f"  Adjustment strength: {quantiles.adjustment_strength:.3f}")
        
        if 'weekly' in quantiles.seasonal_adjustments:
            print("  Weekly adjustments:")
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            for day_num, quantile_val in sorted(quantiles.seasonal_adjustments['weekly'].items()):
                if isinstance(day_num, int) and day_num < len(days):
                    print(f"    {days[day_num]}: {quantile_val:.3f}")
    
    return True


def run_all_tests():
    """Run all Phase 7.3 tests"""
    print("\nPhase 7.3: Seasonality Analysis Tests")
    print("=====================================")
    
    tests = [
        ("Seasonality Analysis", test_seasonality_analysis),
        ("Cross-Timeframe Analysis", test_cross_timeframe_analysis),
        ("Seasonal Quantiles", test_seasonal_quantiles)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"\nError in {test_name}: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("Test Summary")
    print("="*50)
    
    total_tests = len(results)
    passed_tests = sum(1 for _, success in results if success)
    
    for test_name, success in results:
        status = "PASSED" if success else "FAILED"
        print(f"{test_name}: {status}")
    
    print(f"\nTotal: {passed_tests}/{total_tests} tests passed")
    
    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1) 