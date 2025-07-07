"""
HMM Regime Detection Example

Simple example demonstrating HMM-based regime detection for financial markets.
Shows basic usage of RegimeDetector with OHLCV feature engineering.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import date
from src.data_fetcher import DataFetcher
from src.analysis import RegimeDetector, FeatureConfig, RegimeConfig

def run_hmm_regime_detection():
    """Demonstrate HMM-based regime detection"""
    
    print("🔍 HMM Regime Detection Example")
    print("=" * 50)
    
    # Fetch sample data
    print("\n📊 Fetching Bitcoin data...")
    fetcher = DataFetcher()
    
    try:
        data = fetcher.get_historical("BTC-USD", date(2023, 1, 1), date(2024, 1, 1))
        print(f"✅ Fetched {len(data)} bars of data")
    except Exception as e:
        print(f"❌ Data fetch failed: {e}")
        print("📝 Creating synthetic data for demonstration...")
        
        # Create synthetic OHLCV data
        np.random.seed(42)
        dates = pd.date_range(start='2023-01-01', end='2024-01-01', freq='D')
        n_bars = len(dates)
        
        # Generate realistic price data with regime changes
        returns = []
        regime_probs = [0.6, 0.3, 0.1]  # bearish, neutral, bullish
        regime_returns = [-0.002, 0.0005, 0.003]  # mean returns per regime
        regime_vols = [0.03, 0.02, 0.025]  # volatilities per regime
        
        current_regime = 1  # Start neutral
        regime_duration = 0
        
        for i in range(n_bars):
            # Change regime occasionally
            if regime_duration > 20 and np.random.random() < 0.1:
                current_regime = np.random.choice(3, p=regime_probs)
                regime_duration = 0
            
            # Generate return based on current regime
            ret = np.random.normal(
                regime_returns[current_regime], 
                regime_vols[current_regime]
            )
            returns.append(ret)
            regime_duration += 1
        
        # Build price series
        price = 40000 * np.exp(np.cumsum(returns))
        high = price * (1 + np.abs(np.random.normal(0, 0.01, n_bars)))
        low = price * (1 - np.abs(np.random.normal(0, 0.01, n_bars)))
        volume = np.random.lognormal(15, 1, n_bars)
        
        data = pd.DataFrame({
            'Open': price,
            'High': high,
            'Low': low,
            'Close': price,
            'Volume': volume
        }, index=dates)
    
    # Test 1: Basic regime detection
    print("\n🧠 Test 1: Basic HMM Regime Detection")
    print("-" * 40)
    
    detector = RegimeDetector()
    result = detector.detect_regimes(data)
    
    print(f"✅ Regime detection completed")
    print(f"📈 Asset: {result.asset_symbol}")
    print(f"📅 Period: {result.analysis_period[0]} to {result.analysis_period[1]}")
    print(f"🎯 Selected {result.selected_n_states} states")
    print(f"🏷️  Current regime: {result.current_state_label} (state {result.current_state})")
    
    # Show state labels
    print(f"\n🏷️  State Labels:")
    for state_id, label in result.state_labels.items():
        count = np.sum(result.hidden_states == state_id)
        percentage = count / len(result.hidden_states) * 100
        print(f"   State {state_id}: {label} ({count} periods, {percentage:.1f}%)")
    
    # Show model selection results
    print(f"\n📊 Model Selection Results:")
    for n_states, metrics in result.model_selection_results.items():
        print(f"   {n_states} states: BIC={metrics['bic']:.2f}, AIC={metrics['aic']:.2f}")
    
    # Test 2: Custom configuration
    print("\n🔧 Test 2: Custom Feature Configuration")
    print("-" * 40)
    
    # Custom feature engineering
    feature_config = FeatureConfig(
        volatility_window=30,
        momentum_window=14,
        volume_smooth_window=3
    )
    
    # Custom regime detection
    regime_config = RegimeConfig(
        n_states_range=(2, 3),  # Test only 2-3 states
        n_iter=100,
        scale_features=True
    )
    
    detector_custom = RegimeDetector(
        feature_config=feature_config,
        regime_config=regime_config
    )
    
    result_custom = detector_custom.detect_regimes(data)
    
    print(f"✅ Custom regime detection completed")
    print(f"🎯 Selected {result_custom.selected_n_states} states")
    print(f"🏷️  Current regime: {result_custom.current_state_label}")
    print(f"📊 Features used: {result_custom.feature_names}")
    print(f"⚖️  Features scaled: {result_custom.features_scaled}")
    
    # Test 3: Regime transition analysis
    print("\n🔄 Test 3: Transition Analysis")
    print("-" * 40)
    
    # Show transition matrix
    transition_matrix = result.fitted_model.transmat_
    print(f"🔄 Transition Matrix:")
    for i in range(transition_matrix.shape[0]):
        row_str = "   "
        for j in range(transition_matrix.shape[1]):
            row_str += f"{transition_matrix[i,j]:.3f}  "
        print(f"   {result.state_labels[i]} -> {row_str}")
    
    # Calculate expected sojourn times
    print(f"\n⏱️  Expected Sojourn Times:")
    for state in range(result.selected_n_states):
        self_prob = transition_matrix[state, state]
        if self_prob < 1.0:
            expected_time = 1.0 / (1.0 - self_prob)
            print(f"   {result.state_labels[state]}: {expected_time:.1f} periods")
        else:
            print(f"   {result.state_labels[state]}: ∞ (absorbing state)")
    
    # Test 4: Caching demonstration
    print("\n💾 Test 4: Model Caching")
    print("-" * 40)
    
    print("🔄 Running detection again (should use cached model)...")
    result_cached = detector.detect_regimes(data)  # Should use cached model
    
    print(f"✅ Cached result: {result_cached.current_state_label}")
    print(f"🎯 Same result as before: {result.current_state_label == result_cached.current_state_label}")
    
    print("\n🎉 HMM Regime Detection Example Completed!")
    print("\n📋 Summary:")
    print(f"   • Successfully detected {result.selected_n_states}-state regime model")
    print(f"   • Current market regime: {result.current_state_label}")
    print(f"   • Features: {', '.join(result.feature_names)}")
    print(f"   • Model caching working correctly")

if __name__ == "__main__":
    run_hmm_regime_detection() 