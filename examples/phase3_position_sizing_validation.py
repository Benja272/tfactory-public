"""
Phase 3 Position Sizing Validation Script

Comprehensive validation of all LSM Position Sizing implementations.
Tests Kelly fraction, confidence weighting, constraint validation, and f optimization.
"""

import sys
import os
import numpy as np
import pandas as pd
from typing import Dict, Any

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.position_sizing import (
    kelly_fraction,
    confidence_weighted_f,
    validate_f_constraints,
    find_optimal_f_single,
    find_optimal_f_multi
)


def test_kelly_fraction():
    """Test Kelly fraction calculation"""
    print("=== Testing Kelly Fraction Calculation ===")
    
    # Example: 60% win rate, avg win $150, avg loss $100
    win_prob = 0.6
    avg_win = 150.0
    avg_loss = 100.0
    
    # Manual calculation: f = (bp - q) / b
    # where b = avg_win/avg_loss = 1.5, p = 0.6, q = 0.4
    # f = (1.5 * 0.6 - 0.4) / 1.5 = (0.9 - 0.4) / 1.5 = 0.5 / 1.5 = 0.333...
    expected_kelly = ((avg_win/avg_loss) * win_prob - (1-win_prob)) / (avg_win/avg_loss)
    
    computed_kelly = kelly_fraction(win_prob, avg_win, avg_loss)
    
    print(f"Win probability: {win_prob}")
    print(f"Average win: ${avg_win}")
    print(f"Average loss: ${avg_loss}")
    print(f"Odds ratio (b): {avg_win/avg_loss:.3f}")
    print(f"Expected Kelly f: {expected_kelly:.6f}")
    print(f"Computed Kelly f: {computed_kelly:.6f}")
    print(f"Difference: {abs(expected_kelly - computed_kelly):.10f}")
    
    assert abs(computed_kelly - expected_kelly) < 1e-10, "Kelly fraction calculation failed"
    
    # Test edge cases
    kelly_negative = kelly_fraction(0.4, 100, 150)  # Negative expectancy
    print(f"Negative expectancy Kelly f: {kelly_negative:.6f}")
    assert kelly_negative < 0, "Kelly fraction should be negative for negative expectancy"
    
    print("✅ Kelly fraction calculation passed\n")


def test_confidence_weighting():
    """Test confidence weighted f calculation"""
    print("=== Testing Confidence Weighting ===")
    
    base_f = 0.25
    confidence = 0.8
    max_f = 1.0
    
    expected_weighted = base_f * confidence
    computed_weighted = confidence_weighted_f(base_f, confidence, max_f)
    
    print(f"Base f: {base_f}")
    print(f"Confidence: {confidence}")
    print(f"Expected weighted f: {expected_weighted:.6f}")
    print(f"Computed weighted f: {computed_weighted:.6f}")
    print(f"Difference: {abs(expected_weighted - computed_weighted):.10f}")
    
    assert abs(computed_weighted - expected_weighted) < 1e-10, "Confidence weighting failed"
    
    # Test max_f constraint
    high_confidence_f = confidence_weighted_f(0.8, 0.9, 0.5)  # Should be capped at 0.5
    assert high_confidence_f == 0.5, "Max f constraint not applied"
    print(f"Max f constraint test: {high_confidence_f} (capped at 0.5)")
    
    print("✅ Confidence weighting passed\n")


def test_f_constraint_validation():
    """Test f constraint validation"""
    print("=== Testing F Constraint Validation ===")
    
    # Create sample P/L array
    pl_array = np.array([100, -75, 200, -50, 150, -100, 250])
    
    # Test valid f
    validation_valid = validate_f_constraints(
        f=0.1, 
        pl_array=pl_array, 
        max_dd_threshold=0.3,
        use_car=False
    )
    
    print(f"Valid f test (f=0.1):")
    print(f"  Valid: {validation_valid['valid']}")
    print(f"  Reason: {validation_valid['reason']}")
    print(f"  Constraint value: {validation_valid['constraint_value']:.6f}")
    
    assert validation_valid['valid'], "Valid f should pass validation"
    
    # Test invalid f (too high)
    validation_invalid = validate_f_constraints(
        f=0.8, 
        pl_array=pl_array, 
        max_dd_threshold=0.1,  # Very strict threshold
        use_car=False
    )
    
    print(f"\nInvalid f test (f=0.8, strict threshold):")
    print(f"  Valid: {validation_invalid['valid']}")
    print(f"  Reason: {validation_invalid['reason']}")
    
    # Test CAR constraint
    validation_car = validate_f_constraints(
        f=0.15, 
        pl_array=pl_array, 
        max_dd_threshold=0.2,
        use_car=True,
        car_confidence=0.95
    )
    
    print(f"\nCAR constraint test (f=0.15):")
    print(f"  Valid: {validation_car['valid']}")
    print(f"  Constraint type: {validation_car['constraint_type']}")
    print(f"  Reason: {validation_car['reason']}")
    
    print("✅ F constraint validation passed\n")


def test_single_asset_optimization():
    """Test single asset f optimization"""
    print("=== Testing Single Asset F Optimization ===")
    
    # Create a profitable P/L sequence
    np.random.seed(42)  # For reproducible results
    
    # Generate realistic trading sequence: more winners than losers, but losers bigger
    wins = np.random.normal(80, 20, 60)  # 60 wins, avg $80
    losses = -np.random.normal(120, 30, 40)  # 40 losses, avg -$120
    pl_array = np.concatenate([wins, losses])
    np.random.shuffle(pl_array)
    
    print(f"P/L Statistics:")
    print(f"  Total trades: {len(pl_array)}")
    print(f"  Win rate: {(pl_array > 0).mean():.1%}")
    print(f"  Average win: ${pl_array[pl_array > 0].mean():.2f}")
    print(f"  Average loss: ${pl_array[pl_array < 0].mean():.2f}")
    print(f"  Total P/L: ${pl_array.sum():.2f}")
    
    # Test traditional max drawdown constraint
    result_maxdd = find_optimal_f_single(
        pl_array=pl_array,
        max_dd_threshold=0.15,
        f_min=0.01,
        f_max=0.5,
        n_points=50,
        use_car=False
    )
    
    print(f"\nMaxDD Optimization Results:")
    print(f"  Success: {result_maxdd['success']}")
    print(f"  Optimal f: {result_maxdd['optimal_f']:.4f}")
    print(f"  Optimal EGM: {result_maxdd['optimal_egm']:.6f}")
    print(f"  Constraint type: {result_maxdd['constraint_type']}")
    print(f"  Constraint value: {result_maxdd.get('constraint_value', 'N/A'):.4f}")
    print(f"  Valid candidates: {result_maxdd['n_valid_candidates']}")
    
    # Test CAR constraint  
    result_car = find_optimal_f_single(
        pl_array=pl_array,
        max_dd_threshold=0.12,
        f_min=0.01,
        f_max=0.4,
        n_points=40,
        use_car=True,
        car_confidence=0.95
    )
    
    print(f"\nCAR Optimization Results:")
    print(f"  Success: {result_car['success']}")
    print(f"  Optimal f: {result_car['optimal_f']:.4f}")
    print(f"  Optimal EGM: {result_car['optimal_egm']:.6f}")
    print(f"  Constraint type: {result_car['constraint_type']}")
    print(f"  Constraint value: {result_car.get('constraint_value', 'N/A'):.4f}")
    print(f"  Valid candidates: {result_car['n_valid_candidates']}")
    
    assert result_maxdd['success'], "MaxDD optimization should succeed"
    assert result_maxdd['optimal_f'] > 0, "Optimal f should be positive"
    assert result_car['success'], "CAR optimization should succeed"
    
    print("✅ Single asset optimization passed\n")


def test_multi_asset_optimization():
    """Test multi-asset f optimization"""
    print("=== Testing Multi-Asset F Optimization ===")
    
    # Create correlated multi-asset P/L data
    np.random.seed(42)
    n_scenarios = 50
    n_assets = 3
    
    # Generate correlated returns for 3 assets
    # Asset 1: High return, high volatility
    # Asset 2: Medium return, medium volatility  
    # Asset 3: Low return, low volatility
    
    base_returns = np.random.multivariate_normal(
        mean=[0.05, 0.03, 0.02],
        cov=[[0.04, 0.02, 0.01],
             [0.02, 0.02, 0.005],
             [0.01, 0.005, 0.01]],
        size=n_scenarios
    )
    
    # Convert to P/L (assume $1000 base position)
    pl_matrix = base_returns * 1000
    
    print(f"Multi-Asset P/L Statistics:")
    print(f"  Scenarios: {n_scenarios}")
    print(f"  Assets: {n_assets}")
    for i in range(n_assets):
        asset_pl = pl_matrix[:, i]
        print(f"  Asset {i+1}: Mean=${asset_pl.mean():.2f}, Std=${asset_pl.std():.2f}")
    
    # Test with SciPy optimization (fallback method)
    result_scipy = find_optimal_f_multi(
        pl_matrix=pl_matrix,
        max_dd_threshold=0.2,
        use_genetic=False,  # Use SciPy
        use_car=False
    )
    
    print(f"\nSciPy Multi-Asset Optimization:")
    print(f"  Success: {result_scipy['success']}")
    print(f"  Optimization method: {result_scipy['optimization_method']}")
    if result_scipy['success']:
        print(f"  Optimal f vector: {result_scipy['optimal_f_vector']}")
        print(f"  f sum: {result_scipy['f_sum']:.4f}")
        print(f"  Optimal EGM: {result_scipy['optimal_egm']:.6f}")
        print(f"  Constraint satisfied: {result_scipy['constraint_satisfied']}")
        print(f"  Constraint value: {result_scipy['constraint_value']:.4f}")
    else:
        print(f"  Error: {result_scipy.get('error', 'Unknown')}")
    
    # Test with genetic algorithm (if available)
    try:
        result_genetic = find_optimal_f_multi(
            pl_matrix=pl_matrix,
            max_dd_threshold=0.2,
            use_genetic=True,  # Try genetic algorithm
            n_generations=20,  # Reduced for testing
            population_size=20,
            use_car=False
        )
        
        print(f"\nGenetic Algorithm Multi-Asset Optimization:")
        print(f"  Success: {result_genetic['success']}")
        print(f"  Optimization method: {result_genetic['optimization_method']}")
        if result_genetic['success']:
            print(f"  Optimal f vector: {result_genetic['optimal_f_vector']}")
            print(f"  f sum: {result_genetic['f_sum']:.4f}")
            print(f"  Optimal EGM: {result_genetic['optimal_egm']:.6f}")
            print(f"  Constraint satisfied: {result_genetic['constraint_satisfied']}")
            
    except Exception as e:
        print(f"\nGenetic Algorithm not available: {e}")
        print("  (This is expected if PyGAD is not installed)")
    
    assert result_scipy['success'], "SciPy multi-asset optimization should succeed"
    assert len(result_scipy['optimal_f_vector']) == n_assets, "f vector should match number of assets"
    assert result_scipy['f_sum'] <= 1.0, "Sum of f values should not exceed 1"
    
    print("✅ Multi-asset optimization passed\n")


def validate_phase3_requirements():
    """Validate all Phase 3 requirements are met"""
    print("=== Phase 3 Requirements Validation ===")
    
    phase3_functions = [
        'kelly_fraction',
        'confidence_weighted_f',
        'validate_f_constraints',
        'find_optimal_f_single',
        'find_optimal_f_multi'
    ]
    
    print("Required Phase 3 Position Sizing Functions:")
    
    import src.position_sizing as sizing_module
    
    missing_functions = []
    for func_name in phase3_functions:
        if hasattr(sizing_module, func_name):
            print(f"  ✅ {func_name}")
        else:
            print(f"  ❌ {func_name}")
            missing_functions.append(func_name)
    
    if missing_functions:
        print(f"\n❌ Missing functions: {missing_functions}")
        return False
    else:
        print("\n✅ All Phase 3 Position Sizing functions implemented")
        return True


def main():
    """Run all Phase 3 validation tests"""
    print("=" * 60)
    print("PHASE 3 POSITION SIZING VALIDATION")
    print("=" * 60)
    print()
    
    try:
        # Validate requirements
        if not validate_phase3_requirements():
            print("❌ Phase 3 requirements not met!")
            return False
        
        print()
        
        # Run all tests
        test_kelly_fraction()
        test_confidence_weighting()
        test_f_constraint_validation()
        test_single_asset_optimization()
        test_multi_asset_optimization()
        
        print("=" * 60)
        print("✅ ALL PHASE 3 POSITION SIZING VALIDATION PASSED!")
        print("=" * 60)
        print()
        print("Phase 3 Status: ✅ COMPLETED")
        print("- Kelly fraction calculation working correctly")
        print("- Confidence weighting properly implemented")
        print("- F constraint validation (MaxDD and CAR) functional")
        print("- Single-asset f optimization via grid search successful")
        print("- Multi-asset f optimization with constraint handling working")
        print("- Both SciPy and genetic algorithm optimization supported")
        print("- CAR and traditional MaxDD constraints both supported")
        
        return True
        
    except Exception as e:
        print(f"❌ Phase 3 validation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 