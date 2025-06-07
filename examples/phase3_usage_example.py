"""
Phase 3 Enhanced Position Sizing Example

Demonstrates the new unified empirical distribution-based position sizing 
using K-means clustering and HPR^P_i weighting approach.
"""

import sys
import os
from datetime import date, timedelta
import pandas as pd
import numpy as np

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_fetcher import DataFetcher
from src.preprocessing import compute_log_returns
from src.position_sizing import find_optimal_f
from src.metrics import compute_portfolio_lsm_metrics


def generate_mock_trading_systems(n_trades: int = 1000) -> np.ndarray:
    """
    Generate mock P&L data for multiple trading systems
    
    Returns:
        2D array where columns = systems, rows = trades
    """
    np.random.seed(42)  # For reproducible results
    
    # System 1: Mean-reverting strategy
    system1_returns = np.random.normal(0.002, 0.02, n_trades)  # Slightly positive mean
    # Convert to P&L directly without using diff (which reduces array size)
    system1_pl = system1_returns * 1000 + np.random.normal(0, 50, n_trades)
    
    # System 2: Trend-following strategy  
    trend_signal = np.sin(np.linspace(0, 20 * np.pi, n_trades)) + np.random.normal(0, 0.5, n_trades)
    system2_returns = trend_signal * 0.01 + np.random.normal(0.001, 0.025, n_trades)
    system2_pl = system2_returns * 1000  # Scale to dollar amounts
    
    # System 3: Momentum strategy
    momentum = np.random.normal(0.0005, 0.015, n_trades)
    # Add occasional large losses (fat tails)
    large_loss_mask = np.random.random(n_trades) < 0.05
    momentum[large_loss_mask] = np.random.normal(-0.05, 0.01, np.sum(large_loss_mask))
    system3_pl = momentum * 1000
    
    # Combine systems into matrix - all should have same length now
    pl_matrix = np.column_stack([system1_pl, system2_pl, system3_pl])
    
    return pl_matrix


def demonstrate_single_system_optimization():
    """Demonstrate unified function with single system"""
    
    print("=== Single System Optimization ===\n")
    
    # Generate single system P&L
    pl_matrix = generate_mock_trading_systems(500)
    single_system_pl = pl_matrix[:, 0].reshape(-1, 1)  # First system only
    
    print(f"Single system P&L stats:")
    print(f"  Total trades: {len(single_system_pl)}")
    print(f"  Mean P&L: ${np.mean(single_system_pl):.2f}")
    print(f"  Std P&L: ${np.std(single_system_pl):.2f}")
    print(f"  Min P&L: ${np.min(single_system_pl):.2f}")
    print(f"  Max P&L: ${np.max(single_system_pl):.2f}")
    
    try:
        # Run optimization with empirical distribution approach
        result = find_optimal_f(
            pl_matrix=single_system_pl,
            n_clusters=8,                    # K-means clusters
            max_dd_threshold=0.15,           # 15% max drawdown
            f_bounds=(0.01, 0.4),           # Position size bounds
            use_car=False,                   # Use traditional MaxDD
            optimization_method='scipy'      # Use scipy for single system
        )
        
        if result['success']:
            print(f"\n✅ Optimization successful!")
            print(f"  Optimal f: {result['optimal_f_vector'][0]:.3f}")
            print(f"  Empirical GHPR: {result['optimal_ghpr']:.4f}")
            print(f"  Total scenarios: {result['n_scenarios_total']}")
            print(f"  Risk constraint satisfied: {result['constraint_satisfied']}")
            print(f"  {result['constraint_type']}: {result['constraint_value']:.4f}")
            print(f"  Expected total return: {result['total_return']:.2%}")
            
            # Show empirical distribution details
            dist = result['empirical_distributions'][0]
            active_clusters = np.nonzero(dist['probabilities'])[0]
            print(f"\n📊 Empirical Distribution (K-means):")
            print(f"  Active clusters: {len(active_clusters)}")
            for i in active_clusters[:5]:  # Show top 5
                print(f"    Cluster {i}: centroid=${dist['centroids'][i]:.2f}, P_i={dist['probabilities'][i]:.3f}")
        else:
            print(f"❌ Optimization failed: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"❌ Error in single system optimization: {e}")


def demonstrate_multi_system_optimization():
    """Demonstrate unified function with multiple systems"""
    
    print("\n\n=== Multi-System Portfolio Optimization ===\n")
    
    # Generate multi-system P&L matrix
    pl_matrix = generate_mock_trading_systems(800)
    
    print(f"Multi-system P&L matrix:")
    print(f"  Shape: {pl_matrix.shape} (trades × systems)")
    for i in range(pl_matrix.shape[1]):
        print(f"  System {i+1}: μ=${np.mean(pl_matrix[:, i]):.2f}, σ=${np.std(pl_matrix[:, i]):.2f}")
    
    try:
        # Run portfolio optimization with empirical distributions
        result = find_optimal_f(
            pl_matrix=pl_matrix,
            n_clusters=10,                   # K-means clusters per system
            max_dd_threshold=0.20,           # 20% max drawdown threshold
            f_bounds=(0.01, 0.3),           # Individual position bounds
            use_car=True,                    # Use Vince's CAR constraint
            car_confidence=0.95,             # 95% confidence level
            optimization_method='genetic'    # Genetic algorithm for multi-asset
        )
        
        if result['success']:
            print(f"\n✅ Portfolio optimization successful!")
            print(f"  Optimal f vector: {[f'{f:.3f}' for f in result['optimal_f_vector']]}")
            print(f"  Portfolio f sum: {result['f_sum']:.3f}")
            print(f"  Empirical GHPR: {result['optimal_ghpr']:.4f}")
            print(f"  Total scenario combinations: {result['n_scenarios_total']}")
            print(f"  {result['constraint_type']}: {result['constraint_value']:.4f} ≤ {result['constraint_threshold']:.2f}")
            print(f"  Expected portfolio return: {result['total_return']:.2%}")
            print(f"  Optimization method: {result['optimization_method']}")
            
            # Show empirical distributions per system
            print(f"\n📊 Empirical Distributions per System:")
            for i, dist in enumerate(result['empirical_distributions']):
                active_clusters = len(np.nonzero(dist['probabilities'])[0])
                top_prob = np.max(dist['probabilities'])
                print(f"  System {i+1}: {active_clusters} active clusters, max P_i = {top_prob:.3f}")
            
            # Calculate joint probability statistics
            total_joint_prob = sum(combo['joint_probability'] 
                                 for combo in result.get('scenario_combinations', []))
            print(f"  Total joint probabilities: {total_joint_prob:.6f} (should ≈ 1.0)")
            
            # Demonstrate portfolio-level metrics
            print(f"\n📈 Portfolio-Level LSM Metrics:")
            portfolio_metrics = compute_portfolio_lsm_metrics(
                pl_matrix=pl_matrix,
                f_vector=result['optimal_f_vector'],
                n_clusters=10,
                use_car=True
            )
            print(f"  Weighted GHPR: {portfolio_metrics['weighted_ghpr']:.4f}")
            print(f"  Portfolio RoMaD: {portfolio_metrics['romad']:.4f}")
            print(f"  Vince RRR: {portfolio_metrics['vince_rrr']:.4f}")
            print(f"  Portfolio MaxDD: {portfolio_metrics['max_drawdown']:.4f}")
            
        else:
            print(f"❌ Portfolio optimization failed: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"❌ Error in multi-system optimization: {e}")


def demonstrate_empirical_vs_traditional():
    """Compare new empirical approach vs traditional equal-weighting"""
    
    print("\n\n=== Empirical Distribution vs Traditional Approach ===\n")
    
    # Use same data for fair comparison
    pl_matrix = generate_mock_trading_systems(600)
    
    print("📊 Comparison of approaches for same P&L data:")
    
    try:
        # 1. New empirical distribution approach
        print("\n1️⃣ Enhanced LSM (Empirical Distribution + K-means)")
        empirical_result = find_optimal_f(
            pl_matrix=pl_matrix,
            n_clusters=8,
            max_dd_threshold=0.18,
            optimization_method='genetic' if pl_matrix.shape[1] > 1 else 'scipy'
        )
        
        if empirical_result['success']:
            print(f"   Optimal f vector: {[f'{f:.3f}' for f in empirical_result['optimal_f_vector']]}")
            print(f"   Empirical GHPR: {empirical_result['optimal_ghpr']:.4f}")
            print(f"   Total return: {empirical_result['total_return']:.2%}")
            print(f"   Scenario combinations: {empirical_result['n_scenarios_total']}")
        
        # 2. Show the mathematical framework
        print(f"\n🧮 Mathematical Framework:")
        print(f"   Traditional: GHPR = [∏ᵢ HPRᵢ]^(1/n) (equal weighting)")
        print(f"   Enhanced:    GHPR = ∏ₖ HPRₖ^probₖ   (empirical weighting)")
        print(f"   Where probₖ = ∏ᵢ P_i (joint probability from K-means)")
        print(f"   P_i = (trades in cluster i) / (total trades)")
        
        # 3. Benefits of empirical approach
        print(f"\n✨ Benefits of Empirical Distribution Approach:")
        print(f"   ✓ Realistic P&L modeling via K-means clustering")
        print(f"   ✓ Each HPR weighted by empirical probability of occurrence")
        print(f"   ✓ Joint scenario analysis across multiple systems")
        print(f"   ✓ Better risk assessment using actual distribution patterns")
        print(f"   ✓ Scalable to any number of trading systems")
        
    except Exception as e:
        print(f"❌ Error in comparison: {e}")


def main():
    """Run comprehensive Phase 3 example"""
    
    print("=== Enhanced LSM Position Sizing with Empirical Distributions ===")
    print("🎯 Demonstrates K-means clustering + HPR^P_i weighting approach\n")
    
    # Check dependencies
    try:
        from sklearn.cluster import KMeans
        print("✅ scikit-learn available for K-means clustering")
    except ImportError:
        print("❌ scikit-learn not available. Install with: pip install scikit-learn")
        return
    
    try:
        import pygad
        print("✅ PyGAD available for genetic algorithm optimization")
    except ImportError:
        print("⚠️  PyGAD not available. Will use scipy fallback.")
    
    try:
        from scipy.optimize import minimize
        print("✅ SciPy available for optimization")
    except ImportError:
        print("❌ SciPy not available. Install with: pip install scipy")
        return
    
    # Run demonstrations
    demonstrate_single_system_optimization()
    demonstrate_multi_system_optimization()
    demonstrate_empirical_vs_traditional()
    
    print("\n" + "="*60)
    print("🎉 Phase 3 Enhanced Position Sizing Example Complete!")
    print("📖 Key Innovation: HPR^P_i weighting with empirical probabilities")
    print("🔬 Each scenario contributes proportionally to its frequency")
    print("⚖️  More realistic portfolio optimization and risk assessment")
    print("="*60)


if __name__ == "__main__":
    main() 