#!/usr/bin/env python3
"""
Phase 7.3 Comprehensive Example - Advanced Seasonality Analysis

Demonstrates the full capabilities of Phase 7.3 seasonality and cross-timeframe analysis.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for imports
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data_fetcher import DataFetcher
from src.analysis import (
    EnhancedSTATN,
    SeasonalityAnalyzer,
    CrossTimeframeAnalyzer,
    STATNConfig,
    IndicatorCalculator
)


def demonstrate_integrated_seasonality():
    """Demonstrate integrated seasonality analysis with regime detection"""
    print("\n" + "="*70)
    print("INTEGRATED SEASONALITY WITH REGIME DETECTION")
    print("="*70)
    
    # Fetch data
    fetcher = DataFetcher()
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730)  # 2 years
    
    data = fetcher.get_historical(
        "SPY",
        start_date.date(),
        end_date.date()
    )
    
    if data is None or len(data) < 252:
        print("Failed to fetch sufficient data")
        return
    
    print(f"Analyzing SPY data from {start_date.date()} to {end_date.date()}")
    
    # Step 1: Enhanced STATN with seasonal adjustment
    print("\n1. Running Enhanced STATN with Seasonal Adjustment...")
    
    statn = EnhancedSTATN(
        indicators=['trend', 'volatility', 'momentum'],
        quantile=0.5,
        rolling_window=252,  # 1-year rolling window
        seasonal_adjustment=True,  # Enable seasonal adjustments
        enable_statistical_validation=True,
        enable_persistence_analysis=True
    )
    
    # Analyze regimes
    regime_result = statn.analyze_regimes(data)
    
    # Get regime summary
    summary = statn.get_regime_summary(regime_result)
    
    print("\nRegime Analysis Summary:")
    for indicator, stats in summary.items():
        print(f"\n{indicator.upper()}:")
        print(f"  Total regime changes: {stats['total_regime_changes']}")
        print(f"  Average persistence: {stats['average_persistence']:.1f} days")
        print(f"  Current state: {stats['current_state']}")
        print(f"  Current duration: {stats['current_duration']} days")
        
        # Show statistical validation if available
        if 'statistical_tests' in stats and stats['statistical_tests']:
            print("  Statistical Validation:")
            for state, test in stats['statistical_tests'].items():
                if test['is_significant']:
                    print(f"    {state}: SIGNIFICANT (p={test['p_value']:.4f}, percentile={test['percentile_rank']:.1f})")
    
    # Step 2: Analyze seasonality in regime patterns
    print("\n2. Analyzing Seasonality in Regime Patterns...")
    
    # Prepare regime data for seasonality analysis
    regime_data = pd.DataFrame(index=data.index)
    
    # Extract regime change information
    for indicator, changes in regime_result.regime_changes.items():
        # Create regime change series
        change_dates = [change.timestamp for change in changes]
        regime_data[f'{indicator}_regime_change'] = 0
        regime_data.loc[change_dates, f'{indicator}_regime_change'] = 1
        
        # Add durations
        durations = [change.duration_bars for change in changes]
        if durations:
            avg_duration = np.mean(durations)
            regime_data[f'{indicator}_duration'] = avg_duration
    
    # Analyze seasonality
    seasonal_analyzer = SeasonalityAnalyzer(
        min_observations_per_season=20,
        significance_level=0.05
    )
    
    # Test for weekly seasonality in volatility regimes
    if 'volatility_duration' in regime_data.columns:
        vol_regime_data = regime_data[['volatility_duration']].rename(
            columns={'volatility_duration': 'duration'}
        ).dropna()
        
        if len(vol_regime_data) > 0:
            seasonality_test = seasonal_analyzer.test_seasonality_significance(
                vol_regime_data, 'weekly'
            )
            
            print("\nVolatility Regime Seasonality Test:")
            print(f"  Weekly seasonality detected: {seasonality_test.is_seasonal}")
            print(f"  P-value: {seasonality_test.p_value:.4f}")
            print(f"  Effect size: {seasonality_test.effect_size:.3f}")
    
    # Step 3: Calculate seasonal quantiles
    print("\n3. Calculating Seasonal Quantile Adjustments...")
    
    # Calculate indicators for seasonal quantile analysis
    indicator_calc = IndicatorCalculator()
    indicators_df = indicator_calc.calculate_all_indicators(data)
    
    seasonal_quantiles = seasonal_analyzer.calculate_seasonal_quantiles(
        indicators_df,
        seasons=['weekly', 'monthly'],
        base_quantile=0.5
    )
    
    for indicator, sq in seasonal_quantiles.items():
        print(f"\n{indicator.upper()} Seasonal Quantiles:")
        print(f"  Adjustment strength: {sq.adjustment_strength:.3f}")
        
        if 'weekly' in sq.seasonal_adjustments and sq.adjustment_strength > 0.01:
            print("  Significant weekly variations detected")
            # Find most extreme days
            weekly_adj = sq.seasonal_adjustments['weekly']
            if weekly_adj:
                max_day = max(weekly_adj.items(), key=lambda x: x[1])
                min_day = min(weekly_adj.items(), key=lambda x: x[1])
                days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                if isinstance(max_day[0], int) and max_day[0] < len(days):
                    print(f"    Highest on {days[max_day[0]]}: {max_day[1]:.3f}")
                if isinstance(min_day[0], int) and min_day[0] < len(days):
                    print(f"    Lowest on {days[min_day[0]]}: {min_day[1]:.3f}")
    
    # Step 4: Cross-timeframe analysis
    print("\n4. Cross-Timeframe Regime Analysis...")
    
    cross_analyzer = CrossTimeframeAnalyzer(
        statn_config=STATNConfig(
            indicators=['trend', 'volatility'],
            quantile=0.5,
            rolling_window=None  # Static for simplicity
        ),
        alignment_threshold=0.7
    )
    
    try:
        cross_result = cross_analyzer.analyze_multiple_timeframes(
            data,
            timeframes=['daily', 'weekly'],
            base_timeframe='daily'
        )
        
        print(f"\nTimeframe Consistency: {cross_result.overall_consistency:.2f}")
        
        # Show any divergences
        if cross_result.timeframe_divergences:
            print("\nTimeframe Divergences Detected:")
            for divergence in cross_result.timeframe_divergences[:3]:  # Show top 3
                print(f"  - {divergence}")
        else:
            print("\nNo significant timeframe divergences")
            
        # Compare persistence across timeframes
        persistence_comp = cross_analyzer.compare_timeframe_persistence(
            cross_result.regime_results
        )
        
        print("\nPersistence Comparison (normalized to days):")
        for indicator, tf_durations in persistence_comp.items():
            if tf_durations:
                print(f"  {indicator}: " + 
                      ", ".join([f"{tf}={dur:.0f}" for tf, dur in tf_durations.items()]))
                
    except Exception as e:
        print(f"Cross-timeframe analysis error: {e}")
    
    # Step 5: Risk assessment based on seasonality
    print("\n5. Seasonality-Based Risk Assessment...")
    
    current_day = data.index[-1].dayofweek
    current_month = data.index[-1].month
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    print(f"\nCurrent Analysis Date: {data.index[-1].date()} ({days[current_day]})")
    
    # Check if current day/month has seasonal patterns
    risk_factors = []
    
    # Check regime validation risk
    if regime_result.statistical_validation:
        if regime_result.statistical_validation.risk_level == 'HIGH':
            risk_factors.append("High regime persistence risk detected")
        
    # Check seasonal risk
    for indicator, sq in seasonal_quantiles.items():
        if 'weekly' in sq.seasonal_adjustments and sq.adjustment_strength > 0.05:
            weekly_adj = sq.seasonal_adjustments['weekly']
            if current_day in weekly_adj:
                current_quantile = weekly_adj[current_day]
                if abs(current_quantile - sq.base_quantile) > 0.15:
                    risk_factors.append(f"{indicator} shows strong {days[current_day]} seasonal effect")
    
    if risk_factors:
        print("\nRISK FACTORS IDENTIFIED:")
        for i, factor in enumerate(risk_factors, 1):
            print(f"  {i}. {factor}")
    else:
        print("\nNo significant seasonal risk factors identified")
    
    print("\n" + "="*70)
    

def create_seasonality_visualization():
    """Create visualization of seasonal patterns"""
    print("\n" + "="*70)
    print("CREATING SEASONALITY VISUALIZATION")
    print("="*70)
    
    # Generate synthetic data with known seasonal patterns
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')
    
    # Create data with weekly seasonality
    data = pd.DataFrame(index=dates)
    
    # Trend with Monday effect
    trend = np.cumsum(np.random.randn(len(dates)) * 0.1)
    for i, date in enumerate(dates):
        if date.dayofweek == 0:  # Monday
            trend[i] += np.random.randn() * 0.5
    
    data['trend'] = trend
    
    # Volatility with mid-week peak
    volatility = np.abs(np.random.randn(len(dates)))
    for i, date in enumerate(dates):
        if date.dayofweek in [2, 3]:  # Wed/Thu
            volatility[i] *= 1.5
    
    data['volatility'] = volatility
    
    # Analyze seasonality
    analyzer = SeasonalityAnalyzer()
    seasonal_quantiles = analyzer.calculate_seasonal_quantiles(
        data[['trend', 'volatility']],
        seasons=['weekly'],
        base_quantile=0.5
    )
    
    # Create visualization
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Seasonality Analysis Visualization', fontsize=16)
        
        # Plot 1: Trend seasonal quantiles
        ax1 = axes[0, 0]
        if 'trend' in seasonal_quantiles:
            sq = seasonal_quantiles['trend']
            if 'weekly' in sq.seasonal_adjustments:
                days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                values = [sq.seasonal_adjustments['weekly'].get(i, sq.base_quantile) 
                         for i in range(7)]
                ax1.bar(days, values, color='steelblue', alpha=0.7)
                ax1.axhline(y=sq.base_quantile, color='red', linestyle='--', 
                           label=f'Base ({sq.base_quantile:.2f})')
                ax1.set_title('Trend: Weekly Seasonal Quantiles')
                ax1.set_ylabel('Quantile Value')
                ax1.legend()
        
        # Plot 2: Volatility seasonal quantiles
        ax2 = axes[0, 1]
        if 'volatility' in seasonal_quantiles:
            sq = seasonal_quantiles['volatility']
            if 'weekly' in sq.seasonal_adjustments:
                days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                values = [sq.seasonal_adjustments['weekly'].get(i, sq.base_quantile) 
                         for i in range(7)]
                ax2.bar(days, values, color='coral', alpha=0.7)
                ax2.axhline(y=sq.base_quantile, color='red', linestyle='--',
                           label=f'Base ({sq.base_quantile:.2f})')
                ax2.set_title('Volatility: Weekly Seasonal Quantiles')
                ax2.set_ylabel('Quantile Value')
                ax2.legend()
        
        # Plot 3: Average values by day of week
        ax3 = axes[1, 0]
        daily_avg = data.groupby(data.index.dayofweek).mean()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        ax3.plot(days, daily_avg['trend'], 'o-', label='Trend', linewidth=2)
        ax3.set_title('Average Trend by Day of Week')
        ax3.set_ylabel('Average Value')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Volatility by day of week
        ax4 = axes[1, 1]
        ax4.plot(days, daily_avg['volatility'], 'o-', color='coral', linewidth=2)
        ax4.set_title('Average Volatility by Day of Week')
        ax4.set_ylabel('Average Value')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the plot
        output_path = Path(__file__).parent / 'phase7_3_seasonality_plot.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: {output_path}")
        
        plt.close()
        
    except Exception as e:
        print(f"Visualization error (matplotlib may not be installed): {e}")
    
    print("\nSeasonality analysis complete!")


def main():
    """Run comprehensive Phase 7.3 demonstration"""
    print("\nPhase 7.3: Comprehensive Seasonality Analysis")
    print("=" * 70)
    
    # Run integrated analysis
    demonstrate_integrated_seasonality()
    
    # Create visualization
    create_seasonality_visualization()
    
    print("\n" + "="*70)
    print("Phase 7.3 demonstration complete!")
    print("="*70)


if __name__ == "__main__":
    main() 