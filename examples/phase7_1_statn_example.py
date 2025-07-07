"""
HMM Regime Detection - Multi-Asset Example

Demonstrates HMM-based regime detection across different asset classes
and shows how to use different configurations for various trading scenarios.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import date
from src.data_fetcher import DataFetcher
from src.analysis import RegimeDetector, FeatureConfig, RegimeConfig

def create_synthetic_market_data(asset_name: str, n_days: int = 300) -> pd.DataFrame:
    """Create synthetic market data with different regime characteristics"""
    np.random.seed(hash(asset_name) % 1000)  # Different seed per asset
    
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='D')
    
    if "equity" in asset_name.lower():
        # Equity-like: bull/bear cycles
        regime_probs = [0.3, 0.1, 0.6]  # bearish, neutral, bullish
        regime_returns = [-0.001, 0.0003, 0.0015]
        regime_vols = [0.025, 0.015, 0.020]
        
    elif "bond" in asset_name.lower():
        # Bond-like: low volatility, interest rate sensitive
        regime_probs = [0.2, 0.6, 0.2]  # bearish, neutral, bullish
        regime_returns = [-0.0005, 0.0001, 0.0008]
        regime_vols = [0.008, 0.005, 0.012]
        
    elif "commodity" in asset_name.lower():
        # Commodity-like: high volatility, supply/demand shocks
        regime_probs = [0.4, 0.2, 0.4]  # bearish, neutral, bullish  
        regime_returns = [-0.002, 0.0, 0.003]
        regime_vols = [0.035, 0.020, 0.040]
        
    else:  # Crypto-like default
        regime_probs = [0.35, 0.25, 0.4]  # bearish, neutral, bullish
        regime_returns = [-0.003, 0.001, 0.005]
        regime_vols = [0.045, 0.025, 0.050]
    
    # Generate regime-switching data
    returns = []
    current_regime = 1  # Start neutral
    regime_duration = 0
    
    for i in range(n_days):
        # Change regime occasionally
        if regime_duration > 15 and np.random.random() < 0.08:
            current_regime = np.random.choice(3, p=regime_probs)
            regime_duration = 0
        
        # Generate return based on current regime
        ret = np.random.normal(
            regime_returns[current_regime], 
            regime_vols[current_regime]
        )
        returns.append(ret)
        regime_duration += 1
    
    # Build OHLCV data
    base_price = 100.0
    prices = base_price * np.exp(np.cumsum(returns))
    
    high_factor = 1 + np.abs(np.random.normal(0, 0.005, n_days))
    low_factor = 1 - np.abs(np.random.normal(0, 0.005, n_days))
    
    volume_base = 10000 if "equity" in asset_name.lower() else 5000
    volume = np.random.lognormal(np.log(volume_base), 0.5, n_days)
    
    return pd.DataFrame({
        'Open': prices,
        'High': prices * high_factor,
        'Low': prices * low_factor,
        'Close': prices,
        'Volume': volume
    }, index=dates)

def analyze_asset_regimes(asset_name: str, data: pd.DataFrame) -> dict:
    """Analyze regimes for a specific asset"""
    
    print(f"\n📊 Analyzing {asset_name}")
    print("-" * 40)
    
    # Choose appropriate configuration based on asset type
    if "equity" in asset_name.lower():
        # Equity: longer volatility window, shorter momentum
        feature_config = FeatureConfig(
            volatility_window=30,
            momentum_window=10,
            volume_smooth_window=5
        )
        regime_config = RegimeConfig(
            n_states_range=(2, 4),
            scale_features=True
        )
        
    elif "bond" in asset_name.lower():
        # Bonds: longer windows due to smoother price action
        feature_config = FeatureConfig(
            volatility_window=40,
            momentum_window=20,
            volume_smooth_window=10
        )
        regime_config = RegimeConfig(
            n_states_range=(2, 3),  # Simpler regime structure
            scale_features=True
        )
        
    elif "commodity" in asset_name.lower():
        # Commodities: shorter windows for supply/demand shocks
        feature_config = FeatureConfig(
            volatility_window=15,
            momentum_window=5,
            volume_smooth_window=3
        )
        regime_config = RegimeConfig(
            n_states_range=(3, 4),  # More complex regimes
            scale_features=True
        )
        
    else:  # Crypto default
        # Crypto: medium windows for high-frequency regime changes
        feature_config = FeatureConfig(
            volatility_window=20,
            momentum_window=10,
            volume_smooth_window=5
        )
        regime_config = RegimeConfig(
            n_states_range=(2, 4),
            scale_features=True
        )
    
    # Detect regimes
    detector = RegimeDetector(
        feature_config=feature_config,
        regime_config=regime_config
    )
    
    result = detector.detect_regimes(data)
    
    print(f"✅ Regime detection completed")
    print(f"🎯 Selected {result.selected_n_states} states")
    print(f"🏷️  Current regime: {result.current_state_label}")
    
    # Calculate regime statistics
    regime_stats = {}
    for state_id, label in result.state_labels.items():
        count = np.sum(result.hidden_states == state_id)
        percentage = count / len(result.hidden_states) * 100
        regime_stats[label] = {
            'count': count,
            'percentage': percentage
        }
        print(f"   {label}: {count} periods ({percentage:.1f}%)")
    
    # Show best model selection
    best_bic = min(result.model_selection_results.values(), key=lambda x: x['bic'])
    print(f"📈 Best model: BIC={best_bic['bic']:.2f}")
    
    return {
        'asset_name': asset_name,
        'result': result,
        'regime_stats': regime_stats,
        'detector': detector
    }

def compare_regime_persistence(analyses: list):
    """Compare regime persistence across different assets"""
    
    print(f"\n🔄 Regime Persistence Comparison")
    print("=" * 50)
    
    for analysis in analyses:
        asset_name = analysis['asset_name']
        result = analysis['result']
        
        # Calculate expected sojourn times
        transition_matrix = result.fitted_model.transmat_
        
        print(f"\n{asset_name}:")
        
        for state in range(result.selected_n_states):
            self_prob = transition_matrix[state, state]
            if self_prob < 1.0:
                expected_time = 1.0 / (1.0 - self_prob)
                state_label = result.state_labels[state]
                print(f"   {state_label}: {expected_time:.1f} periods avg")

def run_multi_asset_regime_analysis():
    """Run comprehensive multi-asset regime analysis"""
    
    print("🌍 Multi-Asset HMM Regime Detection")
    print("=" * 60)
    
    # Define test assets
    assets = [
        ("Bitcoin_Crypto", None),  # Will try to fetch real data
        ("SP500_Equity", None),    # Will try to fetch real data  
        ("Treasury_Bond", "synthetic"),
        ("Gold_Commodity", "synthetic")
    ]
    
    fetcher = DataFetcher()
    analyses = []
    
    for asset_name, data_type in assets:
        
        if data_type == "synthetic":
            # Use synthetic data
            data = create_synthetic_market_data(asset_name, 250)
            print(f"📝 Created synthetic data for {asset_name}")
            
        else:
            # Try to fetch real data
            try:
                if "bitcoin" in asset_name.lower():
                    symbol = "BTC-USD"
                elif "sp500" in asset_name.lower():
                    symbol = "^GSPC"
                else:
                    symbol = "GLD"  # Gold ETF as proxy
                
                data = fetcher.get_historical(symbol, date(2023, 1, 1), date(2024, 1, 1))
                print(f"✅ Fetched real data for {asset_name} ({symbol})")
                
            except Exception as e:
                print(f"⚠️  Failed to fetch {asset_name}: {e}")
                print(f"📝 Using synthetic data instead")
                data = create_synthetic_market_data(asset_name, 250)
        
        # Analyze regimes for this asset
        analysis = analyze_asset_regimes(asset_name, data)
        analyses.append(analysis)
    
    # Compare results across assets
    compare_regime_persistence(analyses)
    
    # Test regime change detection
    print(f"\n🚨 Current Regime Status")
    print("=" * 30)
    
    for analysis in analyses:
        asset_name = analysis['asset_name']
        result = analysis['result']
        current_regime = result.current_state_label
        
        # Simple risk assessment based on regime
        if current_regime in ['bearish', 'state_0']:
            risk_level = "🔴 HIGH"
        elif current_regime in ['neutral', 'state_1']:
            risk_level = "🟡 MEDIUM"
        else:
            risk_level = "🟢 LOW"
            
        print(f"{asset_name}: {current_regime} ({risk_level})")
    
    # Test transition analysis
    print(f"\n🔬 Transition Analysis Example")
    print("=" * 40)
    
    # Pick first analysis for detailed transition analysis
    if analyses:
        from src.analysis.persistence_analysis import TransitionAnalyzer
        
        first_analysis = analyses[0]
        result = first_analysis['result']
        asset_name = first_analysis['asset_name']
        
        analyzer = TransitionAnalyzer()
        transition_result = analyzer.analyze_transitions(
            result.fitted_model,
            result.hidden_states,
            result.state_labels,
            asset_name.split('_')[0]
        )
        
        print(f"📊 {asset_name} Transition Analysis:")
        print(f"   Current state: {transition_result.current_state_label}")
        print(f"   Duration: {transition_result.current_duration} periods")
        print(f"   Expected duration: {transition_result.expected_duration:.1f} periods")
        print(f"   Persistence unusual: {transition_result.persistence_is_unusual}")
        
        if transition_result.persistence_is_unusual:
            print(f"   ⚠️  Current persistence is statistically unusual (p={transition_result.persistence_p_value:.3f})")
    
    print(f"\n🎉 Multi-Asset Regime Analysis Complete!")
    print(f"\n📋 Summary:")
    print(f"   • Analyzed {len(analyses)} different asset classes")
    print(f"   • Each asset used appropriate feature configuration")
    print(f"   • Detected regime persistence patterns")
    print(f"   • Identified current market risk levels")

if __name__ == "__main__":
    run_multi_asset_regime_analysis() 