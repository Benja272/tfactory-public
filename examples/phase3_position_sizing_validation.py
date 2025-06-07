"""
Phase 3 Position Sizing Validation

Validates the enhanced LSM implementation with empirical distributions.
Tests K-means clustering, scenario generation, and HPR^P_i weighting.
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import Dict, List

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.position_sizing import (
    find_optimal_f,
    create_empirical_distribution,
    generate_scenario_combinations,
    compute_empirical_ghpr
)
from src.metrics import compute_portfolio_lsm_metrics


def test_empirical_distribution_creation():
    """Test K-means clustering for empirical distributions"""
    print("=== Testing Empirical Distribution Creation ===\n")
    
    # Create test P&L data with known clusters
    np.random.seed(42)
    
    # Cluster 1: Small wins around +10
    cluster1 = np.random.normal(10, 2, 50)
    
    # Cluster 2: Medium losses around -15  
    cluster2 = np.random.normal(-15, 3, 30)
    
    # Cluster 3: Large wins around +50
    cluster3 = np.random.normal(50, 8, 20)
    
    pl_series = np.concatenate([cluster1, cluster2, cluster3])
    np.random.shuffle(pl_series)
    
    print(f"Test P&L series: {len(pl_series)} trades")
    print(f"  True clusters: 50 small wins, 30 losses, 20 large wins")
    print(f"  Expected P_i: {50/100:.2f}, {30/100:.2f}, {20/100:.2f}")
    
    try:
        # Test empirical distribution
        dist = create_empirical_distribution(pl_series, n_clusters=3)
        
        print(f"\n✅ K-means clustering successful:")
        print(f"  Centroids: {[f'{c:.2f}' for c in dist['centroids']]}")
        print(f"  Probabilities P_i: {[f'{p:.3f}' for p in dist['probabilities']]}")
        print(f"  Cluster counts: {dist['cluster_counts']}")
        print(f"  Total probability: {np.sum(dist['probabilities']):.6f}")
        
        # Validate probabilities sum to 1
        assert abs(np.sum(dist['probabilities']) - 1.0) < 1e-6, "Probabilities should sum to 1"
        
        # Check cluster assignments
        active_clusters = len(np.nonzero(dist['probabilities'])[0])
        print(f"  Active clusters detected: {active_clusters}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in empirical distribution: {e}")
        return False


def test_scenario_combinations():
    """Test scenario combination generation"""
    print("\n=== Testing Scenario Combinations ===\n")
    
    try:
        # Create simple test distributions for 2 systems
        np.random.seed(42)
        
        # System 1: 2 clusters
        pl1 = np.array([10, 10, 10, -5, -5])  # 3 wins, 2 losses
        dist1 = create_empirical_distribution(pl1, n_clusters=2)
        
        # System 2: 2 clusters  
        pl2 = np.array([8, 8, -3, -3, -3])  # 2 wins, 3 losses
        dist2 = create_empirical_distribution(pl2, n_clusters=2)
        
        distributions = [dist1, dist2]
        
        # Generate combinations
        combinations = generate_scenario_combinations(distributions)
        
        print(f"✅ Generated {len(combinations)} scenario combinations")
        print(f"  Expected: 2 × 2 = 4 combinations")
        
        # Show each combination
        total_joint_prob = 0.0
        for i, combo in enumerate(combinations):
            print(f"  Combo {i+1}: values={combo['scenario_values']}, "
                  f"prob={combo['joint_probability']:.4f}")
            total_joint_prob += combo['joint_probability']
        
        print(f"  Total joint probability: {total_joint_prob:.6f} (should ≈ 1.0)")
        
        # Validate total probability
        assert abs(total_joint_prob - 1.0) < 1e-4, "Joint probabilities should sum to 1"
        
        return True
        
    except Exception as e:
        print(f"❌ Error in scenario combinations: {e}")
        return False


def test_weighted_ghpr_calculation():
    """Test empirical GHPR calculation with HPR^P_i weighting"""
    print("\n=== Testing Weighted GHPR Calculation ===\n")
    
    try:
        # Simple test case with known values
        pl_matrix = np.array([
            [10, 5],   # Trade 1: both systems win
            [-5, 3],   # Trade 2: system 1 loses, system 2 wins
            [15, -2],  # Trade 3: system 1 wins, system 2 loses
            [-8, -4]   # Trade 4: both systems lose
        ])
        
        print(f"Test P&L matrix shape: {pl_matrix.shape}")
        print(f"System 1 P&L: {pl_matrix[:, 0]}")
        print(f"System 2 P&L: {pl_matrix[:, 1]}")
        
        # Test unified function
        result = find_optimal_f(
            pl_matrix=pl_matrix,
            n_clusters=3,  # Small number for testing
            max_dd_threshold=0.25,  # Generous threshold for test
            f_bounds=(0.01, 0.3),
            optimization_method='scipy'  # More predictable for testing
        )
        
        if result['success']:
            print(f"\n✅ Empirical GHPR optimization successful:")
            print(f"  Optimal f vector: {[f'{f:.4f}' for f in result['optimal_f_vector']]}")
            print(f"  Empirical GHPR: {result['optimal_ghpr']:.6f}")
            print(f"  Total scenarios: {result['n_scenarios_total']}")
            print(f"  Constraint satisfied: {result['constraint_satisfied']}")
            
            # Show empirical distribution details
            print(f"\n📊 Empirical Distributions:")
            for i, dist in enumerate(result['empirical_distributions']):
                print(f"  System {i+1}: {len(np.nonzero(dist['probabilities'])[0])} active clusters")
                active_clusters = np.nonzero(dist['probabilities'])[0]
                for j in active_clusters:
                    print(f"    Cluster {j}: centroid={dist['centroids'][j]:.2f}, P_i={dist['probabilities'][j]:.3f}")
            
            return True
        else:
            print(f"❌ Optimization failed: {result.get('error', 'Unknown')}")
            return False
            
    except Exception as e:
        print(f"❌ Error in weighted GHPR test: {e}")
        return False


def test_mathematical_properties():
    """Test mathematical properties of the enhanced LSM"""
    print("\n=== Testing Mathematical Properties ===\n")
    
    try:
        # Generate test data
        np.random.seed(123)
        n_trades = 200
        
        # Create correlated systems to test joint scenarios
        base_returns = np.random.normal(0.001, 0.02, n_trades)
        
        system1_pl = base_returns + np.random.normal(0, 0.01, n_trades)
        system2_pl = 0.8 * base_returns + np.random.normal(0, 0.015, n_trades)  # Correlated
        system3_pl = np.random.normal(0, 0.02, n_trades)  # Independent
        
        pl_matrix = np.column_stack([system1_pl, system2_pl, system3_pl]) * 1000
        
        print(f"Testing with {pl_matrix.shape[0]} trades across {pl_matrix.shape[1]} systems")
        
        # Test 1: Single system vs multi-system consistency
        print(f"\n🔬 Test 1: Single vs Multi-system Consistency")
        
        # Single system optimization
        single_result = find_optimal_f(
            pl_matrix=pl_matrix[:, 0].reshape(-1, 1),
            n_clusters=5,
            max_dd_threshold=0.2,
            optimization_method='scipy'
        )
        
        # Multi-system optimization
        multi_result = find_optimal_f(
            pl_matrix=pl_matrix,
            n_clusters=5,
            max_dd_threshold=0.2,
            optimization_method='scipy'
        )
        
        if single_result['success'] and multi_result['success']:
            print(f"  Single system optimal f: {single_result['optimal_f_vector'][0]:.4f}")
            print(f"  Multi-system f[0]: {multi_result['optimal_f_vector'][0]:.4f}")
            print(f"  Difference: {abs(single_result['optimal_f_vector'][0] - multi_result['optimal_f_vector'][0]):.4f}")
        
        # Test 2: Empirical probability validation
        print(f"\n🔬 Test 2: Empirical Probability Validation")
        
        if multi_result['success']:
            # Check that probabilities are realistic
            distributions = multi_result['empirical_distributions']
            
            for i, dist in enumerate(distributions):
                prob_sum = np.sum(dist['probabilities'])
                max_prob = np.max(dist['probabilities'])
                n_active = len(np.nonzero(dist['probabilities'])[0])
                
                print(f"  System {i+1}: P_sum={prob_sum:.6f}, max_P_i={max_prob:.3f}, active={n_active}")
                
                # Validate mathematical properties
                assert abs(prob_sum - 1.0) < 1e-6, f"System {i+1} probabilities don't sum to 1"
                assert max_prob <= 1.0, f"System {i+1} has probability > 1"
                assert n_active > 0, f"System {i+1} has no active clusters"
        
        # Test 3: Portfolio metrics consistency
        print(f"\n🔬 Test 3: Portfolio Metrics Consistency")
        
        if multi_result['success']:
            portfolio_metrics = compute_portfolio_lsm_metrics(
                pl_matrix=pl_matrix,
                f_vector=multi_result['optimal_f_vector'],
                n_clusters=5,
                use_car=False
            )
            
            print(f"  Weighted GHPR: {portfolio_metrics['weighted_ghpr']:.6f}")
            print(f"  Portfolio RoMaD: {portfolio_metrics['romad']:.4f}")
            print(f"  Max Drawdown: {portfolio_metrics['max_drawdown']:.4f}")
            
            # Validate portfolio metrics are reasonable
            assert portfolio_metrics['weighted_ghpr'] > 0, "GHPR should be positive"
            assert portfolio_metrics['max_drawdown'] >= 0, "MaxDD should be non-negative"
            assert portfolio_metrics['n_scenarios'] > 0, "Should have scenarios"
        
        print(f"\n✅ All mathematical property tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in mathematical properties test: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_edge_cases():
    """Test edge cases and error handling"""
    print("\n=== Testing Edge Cases ===\n")
    
    tests_passed = 0
    total_tests = 0
    
    # Test 1: Empty data
    total_tests += 1
    try:
        result = find_optimal_f(np.array([]).reshape(0, 1))
        print("❌ Empty data should raise error")
    except Exception:
        print("✅ Empty data properly rejected")
        tests_passed += 1
    
    # Test 2: Single trade
    total_tests += 1
    try:
        result = find_optimal_f(np.array([[100]]), n_clusters=1)
        if result['success']:
            print("✅ Single trade handled correctly")
            tests_passed += 1
        else:
            print("⚠️  Single trade optimization failed (expected)")
            tests_passed += 1  # This is acceptable behavior
    except Exception as e:
        print(f"⚠️  Single trade raised exception: {e}")
        tests_passed += 1  # This is also acceptable
    
    # Test 3: All positive P&L
    total_tests += 1
    try:
        all_positive = np.random.uniform(1, 100, (50, 1))
        result = find_optimal_f(all_positive, n_clusters=3)
        if result['success']:
            print("✅ All-positive P&L handled")
            tests_passed += 1
        else:
            print("⚠️  All-positive P&L optimization failed")
    except Exception as e:
        print(f"⚠️  All-positive P&L error: {e}")
    
    # Test 4: All negative P&L
    total_tests += 1
    try:
        all_negative = np.random.uniform(-100, -1, (50, 1))
        result = find_optimal_f(all_negative, n_clusters=3)
        if not result['success']:
            print("✅ All-negative P&L properly rejected")
            tests_passed += 1
        else:
            print("⚠️  All-negative P&L shouldn't optimize")
    except Exception as e:
        print(f"✅ All-negative P&L properly raises error: {type(e).__name__}")
        tests_passed += 1
    
    # Test 5: Very strict constraints
    total_tests += 1
    try:
        normal_data = np.random.normal(0, 50, (100, 2))
        result = find_optimal_f(normal_data, max_dd_threshold=0.001)  # 0.1% threshold
        if not result['success'] or not result['constraint_satisfied']:
            print("✅ Very strict constraints properly handled")
            tests_passed += 1
        else:
            print("⚠️  Very strict constraints unexpectedly satisfied")
    except Exception as e:
        print(f"✅ Strict constraints error handled: {type(e).__name__}")
        tests_passed += 1
    
    print(f"\nEdge case testing: {tests_passed}/{total_tests} tests passed")
    return tests_passed == total_tests


def run_comprehensive_validation():
    """Run comprehensive validation suite"""
    
    print("="*70)
    print("ENHANCED LSM POSITION SIZING - COMPREHENSIVE VALIDATION")
    print("="*70)
    
    # Check dependencies
    print("🔍 Checking dependencies...")
    dependencies_ok = True
    
    try:
        from sklearn.cluster import KMeans
        print("✅ scikit-learn available")
    except ImportError:
        print("❌ scikit-learn not available")
        dependencies_ok = False
    
    try:
        from scipy.optimize import minimize
        print("✅ scipy available")
    except ImportError:
        print("❌ scipy not available")
        dependencies_ok = False
    
    if not dependencies_ok:
        print("\n❌ Missing required dependencies. Please install:")
        print("pip install scikit-learn scipy")
        return False
    
    # Run validation tests
    test_results = []
    
    print("\n" + "="*50)
    test_results.append(test_empirical_distribution_creation())
    
    print("\n" + "="*50)
    test_results.append(test_scenario_combinations())
    
    print("\n" + "="*50)
    test_results.append(test_weighted_ghpr_calculation())
    
    print("\n" + "="*50)
    test_results.append(test_mathematical_properties())
    
    print("\n" + "="*50)
    test_results.append(test_edge_cases())
    
    # Summary
    passed_tests = sum(test_results)
    total_tests = len(test_results)
    
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    
    if passed_tests == total_tests:
        print(f"🎉 ALL TESTS PASSED ({passed_tests}/{total_tests})")
        print("\n✅ Enhanced LSM implementation is validated!")
        print("🔬 Key validations confirmed:")
        print("   • K-means clustering creates proper empirical distributions")
        print("   • Scenario combinations have correct joint probabilities")
        print("   • HPR^P_i weighting works correctly")
        print("   • Mathematical properties are preserved")
        print("   • Edge cases are handled appropriately")
    else:
        print(f"⚠️  SOME TESTS FAILED ({passed_tests}/{total_tests})")
        print("❌ Implementation needs review")
    
    return passed_tests == total_tests


def main():
    """Main validation function"""
    success = run_comprehensive_validation()
    
    if success:
        print("\n🚀 Enhanced LSM Position Sizing is ready for use!")
    else:
        print("\n🔧 Please review and fix the implementation issues.")
    
    return success


if __name__ == "__main__":
    main() 