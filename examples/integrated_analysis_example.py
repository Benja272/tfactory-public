"""
Integrated Analysis Example - Complete HMM Regime Detection Workflow

Demonstrates the fully integrated analysis module with:
1. HMM regime detection
2. Transition analysis and persistence testing  
3. Seasonality analysis with statistical significance
4. Cross-timeframe analysis
5. Statistical validation with bootstrap testing
6. Convenience functions for comprehensive analysis

This example shows the complete end-to-end workflow from raw data to actionable insights.
"""

import sys
import numpy as np
import pandas as pd
from datetime import datetime

# Trading factory imports
from src.data_fetcher import DataFetcher
from src.preprocessing import create_ohlc_data

# Analysis module - complete integrated import
from src.analysis import (
    # Core regime detection
    RegimeDetector, 
    FeatureConfig, 
    RegimeConfig,
    
    # Individual analysis components
    SeasonalityAnalyzer,
    RegimeValidator,
    TransitionAnalyzer,
    CrossTimeframeAnalyzer,
    
    # Convenience functions
    analyze_regime_comprehensive,
    quick_regime_analysis,
    
    # Quick cross-timeframe functions
    quick_alignment_analysis,
    quick_lead_lag_analysis
)


def main():
    """Main execution function demonstrating integrated analysis"""
    
    print("🚀 Integrated HMM Regime Analysis - Complete Workflow")
    print("=" * 60)
    
    # Configuration
    symbol = "BTC-USD"
    start_date = datetime(2020, 1, 1).date()
    end_date = datetime(2024, 1, 1).date()
    
    print(f"Analyzing {symbol} from {start_date} to {end_date}")
    
    # Step 1: Data preparation
    print("\n📊 Step 1: Data preparation...")
    data_fetcher = DataFetcher()
    
    try:
        # Get data as DataFrame (not OHLCData)
        daily_df = data_fetcher.get_historical(symbol, start_date, end_date, return_ohlc_data=False)
        
        # Ensure we have a proper DataFrame for processing
        if not isinstance(daily_df, pd.DataFrame):
            raise ValueError(f"Expected DataFrame, got {type(daily_df)}")
        
        daily_ohlc = create_ohlc_data(daily_df, symbol=symbol, timeframe="daily")
        print(f"   Loaded {len(daily_df)} daily bars")
    except Exception as e:
        print(f"   Error: {e}")
        return
    
    # Step 2: HMM regime detection
    print("\n🔮 Step 2: HMM regime detection...")
    
    # Configure detection
    feature_config = FeatureConfig(
        volatility_window=20,
        momentum_window=10,
        volume_smooth_window=5
    )
    
    regime_config = RegimeConfig(
        n_states_range=(2, 4),
        n_iter=150
    )
    
    detector = RegimeDetector(feature_config, regime_config)
    regime_result = detector.detect_regimes(daily_ohlc)
    
    print(f"   Detected {regime_result.selected_n_states} regime states")
    print(f"   Current regime: {regime_result.current_state_label}")
    
    # Step 3: Comprehensive analysis using convenience function
    print("\n🎯 Step 3: Comprehensive integrated analysis...")
    
    comprehensive_analysis = analyze_regime_comprehensive(
        regime_result, 
        daily_ohlc,
        include_seasonality=True,
        include_validation=True,
        include_transitions=True,
        significance_level=0.05
    )
    
    print("   ✅ Completed transition analysis")
    print("   ✅ Completed seasonality analysis")  
    print("   ✅ Completed statistical validation")
    
    # Step 4: Quick summary
    print("\n📝 Step 4: Quick analysis summary...")
    
    summary = quick_regime_analysis(regime_result, daily_ohlc)
    print(summary)
    
    # Step 5: Detailed component analysis
    print("\n🔍 Step 5: Detailed component analysis...")
    
    # 5a. Transition analysis details
    if 'transition_analysis' in comprehensive_analysis:
        trans = comprehensive_analysis['transition_analysis']
        print(f"\n   📊 Transition Matrix Analysis:")
        print(f"      Expected sojourn times: {trans.expected_sojourn_times}")
        print(f"      Current persistence: {trans.current_duration} vs expected {trans.expected_duration:.1f}")
        
        if trans.persistence_is_unusual:
            print(f"      ⚠️ Unusual persistence detected (p={trans.persistence_p_value:.3f})")
        else:
            print(f"      ✅ Normal persistence (p={trans.persistence_p_value:.3f})")
    
    # 5b. Seasonality analysis details
    if 'seasonality_analysis' in comprehensive_analysis:
        seasonal = comprehensive_analysis['seasonality_analysis']
        significance = comprehensive_analysis['seasonality_significance']
        
        print(f"\n   📅 Seasonality Analysis Details:")
        
        for timeframe, patterns in seasonal.items():
            sig_result = significance.get(timeframe)
            if sig_result:
                print(f"      {timeframe.title()} patterns: {len(patterns)} detected")
                print(f"         Significant: {sig_result.is_seasonal} (p={sig_result.p_value:.3f})")
                print(f"         Effect size: {sig_result.effect_size:.3f}")
                
                if sig_result.seasonal_patterns:
                    strongest_pattern = max(sig_result.seasonal_patterns.items(), key=lambda x: x[1])
                    weakest_pattern = min(sig_result.seasonal_patterns.items(), key=lambda x: x[1])
                    print(f"         Strongest: Period {strongest_pattern[0]} ({strongest_pattern[1]:.2f})")
                    print(f"         Weakest: Period {weakest_pattern[0]} ({weakest_pattern[1]:.2f})")
    
    # 5c. Statistical validation details
    if 'statistical_validation' in comprehensive_analysis:
        validation = comprehensive_analysis['statistical_validation']
        
        print(f"\n   🎯 Statistical Validation Details:")
        print(f"      Risk Level: {validation.risk_level}")
        print(f"      Significant indicators: {validation.significant_indicators}")
        
        if validation.persistence_tests:
            print(f"      Persistence tests conducted: {sum(len(states) for states in validation.persistence_tests.values())}")
            
            # Show details for current state
            regime_tests = validation.persistence_tests.get('regime', {})
            current_label = regime_result.current_state_label
            
            if current_label in regime_tests:
                test = regime_tests[current_label]
                print(f"      Current state ({current_label}) test:")
                print(f"         P-value: {test.p_value:.3f}")
                print(f"         Effect size: {test.effect_size:.3f}")
                print(f"         Statistical power: {test.statistical_power:.3f}")
                print(f"         Method: {test.method_used}")
        
        if validation.risk_factors:
            print(f"      Risk factors identified:")
            for factor in validation.risk_factors[:3]:
                print(f"         • {factor}")
    
    # Step 6: Cross-timeframe analysis (if we have enough data)
    print("\n⏰ Step 6: Cross-timeframe analysis...")
    
    try:
        # Create weekly data from the original DataFrame
        weekly_df = daily_df.resample('W').agg({
            'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'
        }).dropna()
        
        if len(weekly_df) > 60:  # Need sufficient data
            weekly_ohlc = create_ohlc_data(weekly_df, symbol=symbol, timeframe="weekly")
            weekly_result = detector.detect_regimes(weekly_ohlc)
            
            # Quick alignment analysis
            alignment = quick_alignment_analysis(regime_result, daily_ohlc, weekly_result, weekly_ohlc)
            
            print(f"   Daily vs Weekly alignment: {alignment.alignment_score:.1%}")
            print(f"   Divergence periods: {len(alignment.divergence_periods)}")
            
            # Quick lead/lag analysis
            lead_lag = quick_lead_lag_analysis(regime_result, daily_ohlc, weekly_result, weekly_ohlc)
            
            if lead_lag.optimal_lags:
                print(f"   Lead/lag relationships found: {len(lead_lag.optimal_lags)}")
                for pair, lag in list(lead_lag.optimal_lags.items())[:2]:
                    correlation = lead_lag.predictive_power.get(pair, 0)
                    print(f"      {pair}: {lag} days lag, r={correlation:.3f}")
        else:
            print("   Insufficient weekly data for cross-timeframe analysis")
            
    except Exception as e:
        print(f"   Cross-timeframe analysis error: {e}")
    
    # Step 7: Actionable insights
    print("\n💡 Step 7: Actionable insights and recommendations...")
    
    insights = []
    
    # Regime-based insights
    current_state = regime_result.current_state
    current_label = regime_result.current_state_label
    
    insights.append(f"📈 Current Market Regime: {current_label} (State {current_state})")
    
    # Transition-based insights
    if 'transition_analysis' in comprehensive_analysis:
        trans = comprehensive_analysis['transition_analysis']
        expected_duration = trans.expected_duration
        current_duration = trans.current_duration
        
        if current_duration > expected_duration * 1.5:
            insights.append(f"⏰ Current regime is persisting longer than expected - consider regime change preparation")
        elif current_duration < expected_duration * 0.5:
            insights.append(f"⚡ Current regime is relatively new - expect continued persistence")
        
        if trans.persistence_is_unusual:
            insights.append(f"⚠️ Unusual persistence detected - monitor for regime change signals")
    
    # Seasonality-based insights
    if 'seasonality_significance' in comprehensive_analysis:
        significance = comprehensive_analysis['seasonality_significance']
        
        if significance['weekly'].is_seasonal:
            insights.append(f"📅 Significant weekly patterns detected - consider day-of-week effects in strategy timing")
        
        if significance['monthly'].is_seasonal:
            insights.append(f"📅 Significant monthly patterns detected - consider month-of-year effects in position sizing")
    
    # Risk-based insights
    if 'statistical_validation' in comprehensive_analysis:
        validation = comprehensive_analysis['statistical_validation']
        
        if validation.risk_level == 'HIGH':
            insights.append(f"🚨 High risk environment detected - consider reducing position sizes")
        elif validation.risk_level == 'LOW':
            insights.append(f"✅ Low risk environment - normal position sizing appropriate")
    
    # Display insights
    for insight in insights:
        print(f"   {insight}")
    
    print("\n" + "=" * 60)
    print("✅ Integrated analysis complete!")
    print("\n📚 Available for further analysis:")
    print("   • comprehensive_analysis: Full analysis results")
    print("   • regime_result: Core HMM detection results")
    print("   • Use individual analyzers for specific deep-dives")


if __name__ == "__main__":
    main() 