"""
Cross-Timeframe Regime Analysis Example

Demonstrates how to analyze regime relationships across different timeframes
using the CrossTimeframeAnalyzer module.

This example shows:
1. Data preparation for multiple timeframes
2. Regime detection on each timeframe
3. Cross-timeframe alignment analysis
4. Lead/lag relationship detection
5. Transition timing analysis
"""

import sys
import numpy as np
import pandas as pd
from datetime import datetime

# Trading factory imports
from src.data_fetcher import DataFetcher
from src.preprocessing import create_ohlc_data
from src.analysis import (
    RegimeDetector, 
    FeatureConfig, 
    RegimeConfig,
    CrossTimeframeAnalyzer,
    quick_alignment_analysis,
    quick_lead_lag_analysis
)


def resample_to_weekly(daily_data: pd.DataFrame) -> pd.DataFrame:
    """Resample daily data to weekly"""
    return daily_data.resample('W').agg({
        'Open': 'first',
        'High': 'max', 
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()


def resample_to_monthly(daily_data: pd.DataFrame) -> pd.DataFrame:
    """Resample daily data to monthly"""
    return daily_data.resample('ME').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min', 
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()


def main():
    """Main execution function"""
    
    print("🚀 Cross-Timeframe Regime Analysis Example")
    print("=" * 50)
    
    # Configuration
    symbol = "BTC-USD"
    start_date = datetime(2018, 1, 1).date()  # Extended to get more monthly bars
    end_date = datetime(2024, 1, 1).date()
    
    print(f"Analyzing {symbol} from {start_date} to {end_date}")
    
    # Step 1: Fetch daily data
    print("\n📊 Step 1: Fetching daily data...")
    data_fetcher = DataFetcher()
    
    try:
        daily_df = data_fetcher.get_historical(symbol, start_date, end_date, return_ohlc_data=False)
        print(f"   Fetched {len(daily_df)} daily bars")
        
        # Ensure we have a DataFrame for resampling
        if not isinstance(daily_df, pd.DataFrame):
            raise ValueError("Expected DataFrame from data fetcher")
        
    except Exception as e:
        print(f"   Error fetching data: {e}")
        return
    
    # Step 2: Create resampled data
    print("\n📈 Step 2: Creating resampled timeframes...")
    
    weekly_df = resample_to_weekly(daily_df)
    monthly_df = resample_to_monthly(daily_df)
    
    print(f"   Daily bars: {len(daily_df)}")
    print(f"   Weekly bars: {len(weekly_df)}")
    print(f"   Monthly bars: {len(monthly_df)}")
    
    # Step 3: Convert to OHLCData objects
    print("\n🔄 Step 3: Converting to OHLCData objects...")
    
    daily_ohlc = create_ohlc_data(daily_df, symbol=symbol, timeframe="daily")
    weekly_ohlc = create_ohlc_data(weekly_df, symbol=symbol, timeframe="weekly")
    monthly_ohlc = create_ohlc_data(monthly_df, symbol=symbol, timeframe="monthly")
    
    # Step 4: Configure regime detection
    print("\n⚙️ Step 4: Configuring regime detection...")
    
    # Use faster configuration for demonstration
    feature_config = FeatureConfig(
        volatility_window=20,
        momentum_window=10,
        volume_smooth_window=5,
        spread_smooth_window=3
    )
    
    regime_config = RegimeConfig(
        n_states_range=(2, 3),  # Test 2-3 states for speed
        n_iter=100  # Fewer iterations for speed
    )
    
    detector = RegimeDetector(feature_config, regime_config)
    
    # Step 5: Detect regimes for each timeframe
    print("\n🔮 Step 5: Detecting regimes...")
    
    print("   Analyzing daily regimes...")
    daily_result = detector.detect_regimes(daily_ohlc)
    print(f"   Daily: {daily_result.selected_n_states} states detected")
    
    print("   Analyzing weekly regimes...")
    weekly_result = detector.detect_regimes(weekly_ohlc)
    print(f"   Weekly: {weekly_result.selected_n_states} states detected")
    
    print("   Analyzing monthly regimes...")
    try:
        monthly_result = detector.detect_regimes(monthly_ohlc)
        print(f"   Monthly: {monthly_result.selected_n_states} states detected")
        include_monthly = True
    except ValueError as e:
        if "Insufficient data" in str(e):
            print(f"   Monthly: Skipped - {e}")
            monthly_result = None
            include_monthly = False
        else:
            raise
    
    # Step 6: Cross-timeframe analysis
    print("\n🔍 Step 6: Cross-timeframe analysis...")
    
    # Initialize analyzer
    analyzer = CrossTimeframeAnalyzer(max_lag=20)
    
    # Add timeframes
    analyzer.add_timeframe("daily", daily_result, daily_ohlc)
    analyzer.add_timeframe("weekly", weekly_result, weekly_ohlc)
    if include_monthly and monthly_result is not None:
        analyzer.add_timeframe("monthly", monthly_result, monthly_ohlc)
    
    # Step 7: Alignment analysis
    print("\n📊 Step 7: Analyzing regime alignment...")
    
    try:
        alignment = analyzer.analyze_alignment()
        
        print(f"   Overall alignment score: {alignment.alignment_score:.1%}")
        print(f"   Divergence periods: {len(alignment.divergence_periods)}")
        
        print("\n   Pairwise Agreement Matrix:")
        print(alignment.agreement_matrix)
        
        if alignment.dominant_combinations:
            print("\n   Top Regime Combinations:")
            for combo, freq in list(alignment.dominant_combinations.items())[:3]:
                print(f"      {combo}: {freq:.1%}")
        
    except Exception as e:
        print(f"   Alignment analysis error: {e}")
    
    # Step 8: Lead/lag analysis
    print("\n🔄 Step 8: Analyzing lead/lag relationships...")
    
    try:
        lead_lag = analyzer.analyze_lead_lag_relationships()
        
        print(lead_lag.lead_lag_summary)
        
        if lead_lag.optimal_lags:
            print("\n   Detailed Lead/Lag Results:")
            for pair, lag in lead_lag.optimal_lags.items():
                if pair in lead_lag.predictive_power:
                    correlation = lead_lag.predictive_power[pair]
                    significant = lead_lag.significance.get(pair, False)
                    print(f"      {pair}: lag={lag}, r={correlation:.3f}, significant={significant}")
        
    except Exception as e:
        print(f"   Lead/lag analysis error: {e}")
    
    # Step 9: Transition timing analysis
    print("\n⏱️ Step 9: Analyzing transition timing...")
    
    try:
        transitions = analyzer.analyze_transition_timing()
        
        print(f"   Transition patterns detected: {len(transitions.cascade_patterns)}")
        
        if len(transitions.transition_delays) > 0:
            print("\n   Transition Delays:")
            for pair, delays in transitions.transition_delays.items():
                if len(delays) > 0:
                    avg_delay = delays.mean()
                    print(f"      {pair}: {avg_delay:.1f} days average")
        
        if len(transitions.transition_success_rate) > 0:
            print("\n   Transition Success Rates:")
            for pair, rate in transitions.transition_success_rate.items():
                print(f"      {pair}: {rate:.1%}")
        
    except Exception as e:
        print(f"   Transition timing analysis error: {e}")
    
    # Step 10: Quick analysis functions
    print("\n⚡ Step 10: Quick analysis examples...")
    
    try:
        # Quick alignment analysis
        if include_monthly and monthly_result is not None:
            quick_alignment = quick_alignment_analysis(
                daily_result, daily_ohlc,
                weekly_result, weekly_ohlc,
                monthly_result, monthly_ohlc
            )
        else:
            quick_alignment = quick_alignment_analysis(
                daily_result, daily_ohlc,
                weekly_result, weekly_ohlc
            )
        print(f"   Quick alignment score: {quick_alignment.alignment_score:.1%}")
        
        # Quick lead/lag analysis
        quick_leadlag = quick_lead_lag_analysis(
            daily_result, daily_ohlc,
            weekly_result, weekly_ohlc,
            max_lag=10
        )
        print(f"   Quick lead/lag relationships: {len(quick_leadlag.optimal_lags)} pairs analyzed")
        
    except Exception as e:
        print(f"   Quick analysis error: {e}")
    
    # Step 11: Summary
    print("\n📝 Step 11: Overall summary...")
    
    try:
        summary = analyzer.get_analysis_summary()
        print(summary)
    except Exception as e:
        print(f"   Summary generation error: {e}")
    
    print("\n✅ Cross-timeframe analysis complete!")


if __name__ == "__main__":
    main() 