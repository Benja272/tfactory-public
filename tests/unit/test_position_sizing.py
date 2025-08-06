"""
Unit Tests for Position Sizing Module

Contains validation implementations moved from the main module for testing.
"""

import pytest
import numpy as np
import pandas as pd
from typing import Optional
from scipy.stats import norm

from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult


def _vince_drawdown_risk_sequential(
    log_returns_array: np.ndarray,
    confidence: float = 0.95,
    error: float = 0.01,
    periods_per_year: int = 365,
    initial_capital: float = 10000.0,
    returns: bool = True,
    ruin_threshold: float = 0.5,
    random_state: Optional[int] = None
) -> VinceDrawdownRiskResult:
    """
    Original sequential implementation moved from main module for validation.
    
    Unified Vince drawdown engine with ruin risk.

    Given a P/L series, this function:
      1) Estimates required Monte Carlo runs for ±error at confidence.
      2) Generates permuted equity curves and tracks each sim's min equity.
      3) Computes drawdown metrics on the stacked series.
      4) Calculates ruin risk: fraction of simulations below threshold.

    Args:
        log_returns_array: np.ndarray of per-period log returns.
        confidence: quantile for CAR (same as percentile constraint).
        error: ±error margin for CAR estimate.
        periods_per_year: bars per year (e.g., 365).
        initial_capital: starting equity per simulation.
        returns: if True, treat pl_series as returns; else as absolute P/L.
        ruin_threshold: fraction of initial equity defining ruin (e.g., 0.5).

    Returns:
        VinceDrawdownRiskResult with comprehensive drawdown analysis
    """
    # 1) Determine number of simulations
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = 0.5
    n_sims = int((z / error) ** 2 * p * (1 - p))
    print(f"Number of simulations needed: {n_sims}")

    # 2) Generate equity curves and record minima
    if random_state is not None:
        np.random.seed(random_state)
    
    all_equity = []
    ruin_count = 0
    for _ in range(n_sims):
        perm = np.random.permutation(log_returns_array)
        if returns:
            eq = initial_capital * np.cumprod(1 + perm)
        else:
            # For log returns, convert to equity curve properly
            eq = initial_capital * np.cumprod(np.exp(perm))
        
        # Include starting capital for proper drawdown calculation
        eq_with_start = np.concatenate([[initial_capital], eq])
        all_equity.append(eq_with_start)
        if np.min(eq) < initial_capital * ruin_threshold:
            ruin_count += 1

    # 3) Stack for drawdown calculation
    big_equity = np.concatenate(all_equity)
    equity = pd.Series(big_equity)

    # 4) Compute drawdowns
    peaks = np.asarray(equity.cummax().values)
    equity_values = np.asarray(equity.values)
    dd = (peaks - equity_values) / peaks
    max_dd = float(dd.max())

    # 5) CAR quantile
    car = float(np.quantile(dd, confidence))

    # 6) CAGR
    num_periods = len(equity)
    years = num_periods / periods_per_year
    start_val, end_val = equity.iloc[0], equity.iloc[-1]
    cagr = (end_val / start_val) ** (1 / years) - 1

    # 7) RRR
    rrr = float(cagr / car) if car > 0 else np.nan

    # 8) Ruin risk
    ruin_risk = ruin_count / n_sims

    return VinceDrawdownRiskResult(
        peaks=peaks,
        drawdowns=dd,
        max_dd=max_dd,
        car=car,
        rrr=rrr,
        ruin_risk=ruin_risk,
        confidence_level=confidence,
        n_simulations=n_sims,
        initial_capital=initial_capital,
        ruin_threshold=ruin_threshold,
        returns_mode=returns
    )


class TestPositionSizingVectorization:
    """Test vectorized implementations against sequential versions."""
    
    def test_vince_drawdown_risk_single_array(self):
        """Test single array case maintains compatibility."""
        # Generate test data
        np.random.seed(42)
        trade_returns = np.random.normal(0.001, 0.02, 100)
        
        # Test original implementation
        sequential_result = _vince_drawdown_risk_sequential(
            trade_returns, 
            confidence=0.95, 
            random_state=42
        )
        
        # Import the new vectorized implementation
        from src.core.position_sizing import vince_drawdown_risk
        
        # Test vectorized implementation with single array and same random state
        vectorized_result = vince_drawdown_risk([trade_returns], confidence=0.95, random_state=42)[0]
        
        # Validate results are statistically similar (Monte Carlo has inherent variance)
        # Use more realistic tolerance for Monte Carlo simulations
        tolerance = 0.05  # 5% tolerance for Monte Carlo results
        assert abs(sequential_result.max_dd - vectorized_result.max_dd) / max(sequential_result.max_dd, 1e-10) < tolerance
        assert abs(sequential_result.car - vectorized_result.car) / max(sequential_result.car, 1e-10) < tolerance
        assert abs(sequential_result.ruin_risk - vectorized_result.ruin_risk) < 0.01  # 1% tolerance for ruin risk
        
        # Check that basic structure is maintained
        assert vectorized_result.confidence_level == sequential_result.confidence_level
        assert vectorized_result.initial_capital == sequential_result.initial_capital
        assert vectorized_result.returns_mode == sequential_result.returns_mode
    
    def test_vince_drawdown_risk_batch_accuracy(self):
        """Test batch processing maintains accuracy."""
        # Generate test data
        np.random.seed(42)
        arrays = [
            np.random.normal(0.001, 0.02, 50),
            np.random.normal(0.002, 0.015, 75),
            np.random.normal(-0.001, 0.025, 60)
        ]
        
        # Test each array individually with sequential implementation
        sequential_results = []
        for i, array in enumerate(arrays):
            result = _vince_drawdown_risk_sequential(
                array, 
                confidence=0.95, 
                random_state=42 + i
            )
            sequential_results.append(result)
        
        # Import the new vectorized implementation
        from src.core.position_sizing import vince_drawdown_risk
        
        # Test batch processing with same random states
        batch_results = vince_drawdown_risk(arrays, confidence=0.95, random_state=42)
        
        # Validate each result matches within statistical tolerance
        assert len(batch_results) == len(sequential_results)
        
        tolerance = 0.1  # 10% tolerance for Monte Carlo batch processing
        for i, (seq_result, batch_result) in enumerate(zip(sequential_results, batch_results)):
            # Check relative differences for statistical metrics
            max_dd_diff = abs(seq_result.max_dd - batch_result.max_dd) / max(seq_result.max_dd, 1e-10)
            car_diff = abs(seq_result.car - batch_result.car) / max(seq_result.car, 1e-10)
            
            assert max_dd_diff < tolerance, f"MaxDD relative difference {max_dd_diff:.3f} > {tolerance} for array {i}"
            assert car_diff < tolerance, f"CAR relative difference {car_diff:.3f} > {tolerance} for array {i}"
            assert abs(seq_result.ruin_risk - batch_result.ruin_risk) < 0.05, f"Ruin risk difference for array {i}"
            
            # Check structure consistency
            assert batch_result.confidence_level == seq_result.confidence_level
            assert batch_result.initial_capital == seq_result.initial_capital