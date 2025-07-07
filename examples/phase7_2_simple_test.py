"""
HMM Regime Detection with Transition Analysis

Demonstrates HMM-based regime detection with detailed transition analysis
and persistence testing using the simplified TransitionAnalyzer.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import date
from src.data_fetcher import DataFetcher
from src.analysis import RegimeDetector, FeatureConfig, RegimeConfig
from src.analysis.persistence_analysis import TransitionAnalyzer

def create_regime_switching_data(n_periods: int = 400) -> pd.DataFrame:
    """Create synthetic data with clear regime-switching behavior"""
    np.random.seed(42)
    
    dates = pd.date_range(start='2022-01-01', periods=n_periods, freq='D')
    
    # Define three distinct regimes
    regimes = {
        0: {'return': -0.002, 'vol': 0.030, 'name': 'bear'},    # Bear market
        1: {'return': 0.0005, 'vol': 0.015, 'name': 'neutral'}, # Neutral
        2: {'return': 0.0025, 'vol': 0.020, 'name': 'bull'}     # Bull market
    }
    
    # Transition matrix (persistent regimes)
    transition_probs = np.array([
        [0.85, 0.10, 0.05],  # Bear -> Bear, Neutral, Bull
        [0.20, 0.60, 0.20],  # Neutral -> Bear, Neutral, Bull  
        [0.05, 0.15, 0.80]   # Bull -> Bear, Neutral, Bull
    ])
    
    # Generate regime sequence
    regime_sequence = []
    current_regime = 1  # Start in neutral
    
    for i in range(n_periods):
        regime_sequence.append(current_regime)
        
        # Transition to next regime based on probabilities
        next_regime = np.random.choice(3, p=transition_probs[current_regime])
        current_regime = next_regime
    
    # Generate returns based on regime sequence
    returns = []
    for regime in regime_sequence:
        ret = np.random.normal(
            regimes[regime]['return'],
            regimes[regime]['vol']
        )
        returns.append(ret)
    
    # Build price series
    price = 100.0 * np.exp(np.cumsum(returns))
    
    # Add realistic OHLC structure
    high = price * (1 + np.abs(np.random.normal(0, 0.003, n_periods)))
    low = price * (1 - np.abs(np.random.normal(0, 0.003, n_periods)))
    volume = np.random.lognormal(10, 0.5, n_periods)
    
    data = pd.DataFrame({
        'Open': price,
        'High': high,
        'Low': low,
        'Close': price,
        'Volume': volume,
        'True_Regime': regime_sequence  # Ground truth for validation
    }, index=dates)
    
    return data

def test_hmm_regime_detection():
    """Test HMM regime detection with transition analysis"""
    
    print("🧠 HMM Regime Detection with Transition Analysis")
    print("=" * 60)
    
    # Create test data with known regime structure
    print("\n📊 Creating regime-switching test data...")
    data = create_regime_switching_data(400)
    
    # Show true regime distribution
    true_regimes = data['True_Regime']
    regime_counts = true_regimes.value_counts().sort_index()
    print(f"✅ Created {len(data)} periods with true regimes:")
    regime_names = ['Bear', 'Neutral', 'Bull']
    for regime, count in regime_counts.items():
        pct = count / len(data) * 100
        print(f"   {regime_names[regime]}: {count} periods ({pct:.1f}%)")
    
    # Test 1: Basic HMM Detection
    print(f"\n🎯 Test 1: Basic HMM Regime Detection")
    print("-" * 40)
    
    detector = RegimeDetector(
        regime_config=RegimeConfig(
            n_states_range=(2, 4),
            n_iter=200,
            scale_features=True
        )
    )
    
    # Remove true regime column for detection
    ohlcv_data = data.drop(columns=['True_Regime'])
    result = detector.detect_regimes(ohlcv_data)
    
    print(f"✅ HMM detected {result.selected_n_states} regimes")
    print(f"🏷️  Current regime: {result.current_state_label}")
    
    # Show detected regime distribution
    detected_regimes = result.hidden_states
    for state_id, label in result.state_labels.items():
        count = np.sum(detected_regimes == state_id)
        pct = count / len(detected_regimes) * 100
        print(f"   {label}: {count} periods ({pct:.1f}%)")
    
    # Test 2: Detailed Transition Analysis
    print(f"\n🔄 Test 2: Transition Matrix Analysis")
    print("-" * 40)
    
    analyzer = TransitionAnalyzer()
    transition_result = analyzer.analyze_transitions(
        result.fitted_model,
        result.hidden_states,
        result.state_labels,
        "TEST_ASSET"
    )
    
    print(f"📊 Transition Matrix:")
    trans_matrix = transition_result.transition_matrix
    n_states = trans_matrix.shape[0]
    
    # Print matrix with labels
    labels = [result.state_labels[i] for i in range(n_states)]
    print(f"     -> " + "  ".join(f"{label:8s}" for label in labels))
    
    for i in range(n_states):
        row_label = f"{labels[i]:8s}"
        row_values = "  ".join(f"{trans_matrix[i,j]:8.3f}" for j in range(n_states))
        print(f"{row_label} -> {row_values}")
    
    # Expected sojourn times
    print(f"\n⏱️  Expected Sojourn Times:")
    for state_id, expected_time in transition_result.expected_sojourn_times.items():
        label = result.state_labels[state_id]
        if np.isfinite(expected_time):
            print(f"   {label}: {expected_time:.1f} periods")
        else:
            print(f"   {label}: ∞ (absorbing state)")
    
    # Stationary distribution
    print(f"\n📈 Stationary Distribution (long-run probabilities):")
    for state_id, prob in enumerate(transition_result.stationary_distribution):
        label = result.state_labels[state_id]
        print(f"   {label}: {prob:.3f} ({prob*100:.1f}%)")
    
    # Test 3: Current Regime Persistence Analysis
    print(f"\n🔬 Test 3: Current Regime Persistence Testing")
    print("-" * 40)
    
    print(f"📍 Current Regime Analysis:")
    print(f"   State: {transition_result.current_state_label}")
    print(f"   Duration: {transition_result.current_duration} periods")
    print(f"   Expected duration: {transition_result.expected_duration:.1f} periods")
    print(f"   Percentile: {transition_result.persistence_percentile:.1f}%")
    
    if transition_result.persistence_is_unusual:
        print(f"   ⚠️  UNUSUAL: Current persistence is statistically significant!")
        print(f"   📊 P-value: {transition_result.persistence_p_value:.4f}")
    else:
        print(f"   ✅ Normal: Current persistence is within expected range")
        print(f"   📊 P-value: {transition_result.persistence_p_value:.4f}")
    
    # Test 4: Model Validation Against Ground Truth
    print(f"\n🎯 Test 4: Validation Against Ground Truth")
    print("-" * 40)
    
    # Calculate regime alignment accuracy
    true_regimes = data['True_Regime'].values
    detected_regimes = result.hidden_states
    
    # For validation, we need to map detected states to true regimes
    # Use overlap to find best mapping
    best_accuracy = 0
    best_mapping = {}
    
    from itertools import permutations
    
    n_detected = len(result.state_labels)
    n_true = len(np.unique(np.array(true_regimes)))
    
    if n_detected == n_true:
        # Try all possible mappings
        for perm in permutations(range(n_true)):
            mapped_detected = np.array([perm[state] for state in detected_regimes])
            accuracy = np.mean(mapped_detected == true_regimes)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_mapping = {detected: true for detected, true in enumerate(perm)}
    
    if best_mapping:
        print(f"✅ Best regime mapping accuracy: {best_accuracy:.3f} ({best_accuracy*100:.1f}%)")
        print(f"📊 State mapping:")
        for detected_id, true_id in best_mapping.items():
            detected_label = result.state_labels[detected_id]
            true_label = regime_names[true_id]
            print(f"   {detected_label} -> {true_label}")
    else:
        print(f"⚠️  Different number of states detected vs. true ({n_detected} vs {n_true})")
    
    # Test 5: Regime Change Detection
    print(f"\n🚨 Test 5: Recent Regime Changes")
    print("-" * 40)
    
    # Find recent regime changes
    regime_changes = []
    for i in range(1, len(detected_regimes)):
        if detected_regimes[i] != detected_regimes[i-1]:
            regime_changes.append({
                'index': i,
                'date': data.index[i],
                'from': result.state_labels[detected_regimes[i-1]],
                'to': result.state_labels[detected_regimes[i]]
            })
    
    print(f"📈 Found {len(regime_changes)} regime changes")
    
    # Show last 3 regime changes
    if regime_changes:
        print(f"🕐 Recent regime changes:")
        for change in regime_changes[-3:]:
            print(f"   {change['date'].strftime('%Y-%m-%d')}: {change['from']} -> {change['to']}")
    
    print(f"\n🎉 HMM Transition Analysis Complete!")
    print(f"\n📋 Summary:")
    print(f"   • Detected {result.selected_n_states}-state regime model")
    print(f"   • Current regime: {transition_result.current_state_label}")
    print(f"   • Persistence status: {'UNUSUAL' if transition_result.persistence_is_unusual else 'NORMAL'}")
    print(f"   • Model validation: {best_accuracy*100:.1f}% accuracy vs ground truth" if best_mapping else "")

if __name__ == "__main__":
    test_hmm_regime_detection() 