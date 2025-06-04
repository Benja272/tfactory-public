"""
Position Sizing Module - Leverage Space Model (LSM)

Implementation of Ralph Vince's Leverage Space Model for optimal position sizing.
Includes single-asset grid search optimization and multi-asset genetic algorithm optimization.
"""

from typing import Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
from .metrics import compute_hpr, max_drawdown, simulate_equity_curve


def find_optimal_f_single(
    pl_array: np.ndarray, 
    max_dd_threshold: float = 0.2,
    f_min: float = 0.01,
    f_max: float = 1.0,
    f_steps: int = 100
) -> Tuple[float, float]:
    """
    Find optimal f fraction for single asset using grid search
    
    Args:
        pl_array: Array of trade P/L values (signed)
        max_dd_threshold: Maximum allowed drawdown (e.g., 0.2 for 20%)
        f_min: Minimum f value to search
        f_max: Maximum f value to search  
        f_steps: Number of steps in grid search
        
    Returns:
        Tuple of (optimal_f, egm_value)
        
    Formula:
        f_opt = argmax_f EGM(f) subject to MaxDD(f) <= threshold
    """
    if len(pl_array) == 0:
        return 0.0, 0.0
    
    # Calculate BL (largest single loss magnitude)
    BL = float(-np.min(pl_array)) if np.min(pl_array) < 0 else 1.0
    
    # Grid search over f values
    f_grid = np.linspace(f_min, f_max, f_steps)
    best_f = 0.0
    best_egm = -np.inf
    
    for f in f_grid:
        try:
            # Calculate HPR for this f
            hpr = compute_hpr(pl_array, f, BL)
            
            # Calculate geometric mean (EGM)
            egm = np.prod(hpr) ** (1.0 / len(hpr))
            
            # Simulate equity curve and calculate max drawdown
            equity_curve = simulate_equity_curve(pl_array, f, BL)
            max_dd = max_drawdown(equity_curve)
            
            # Check constraint and update best if better
            if max_dd <= max_dd_threshold and egm > best_egm:
                best_f = f
                best_egm = egm
                
        except ValueError:
            # Skip invalid f values (would cause negative HPR)
            continue
    
    return best_f, float(best_egm)


def egm_objective(pl_array: np.ndarray, f: float, BL: float) -> float:
    """
    Calculate EGM objective function for optimization
    
    Args:
        pl_array: Array of trade P/L values
        f: Fraction of capital risked
        BL: Largest single-trade loss magnitude
        
    Returns:
        EGM value or penalty for invalid f
    """
    try:
        hpr = compute_hpr(pl_array, f, BL)
        return float(np.prod(hpr) ** (1.0 / len(hpr)))
    except ValueError:
        return -1e6  # Large penalty for invalid f


def calculate_BL_array(joint_pl: np.ndarray) -> np.ndarray:
    """
    Calculate BL (worst loss magnitude) for each asset
    
    Args:
        joint_pl: (q x N) array where q=scenarios, N=assets
        
    Returns:
        Array of BL values for each asset
    """
    return np.abs(np.min(joint_pl, axis=0))


def multi_asset_egm(f_vec: np.ndarray, joint_pl: np.ndarray, BL_vec: np.ndarray) -> float:
    """
    Calculate multi-asset EGM for genetic algorithm fitness
    
    Args:
        f_vec: Array of f fractions for each asset
        joint_pl: (q x N) array of joint P/L scenarios
        BL_vec: Array of BL values for each asset
        
    Returns:
        Multi-asset EGM value
    """
    # Normalize f_vec to ensure sum <= 1
    if np.sum(f_vec) > 1.0:
        f_vec = f_vec / np.sum(f_vec)
    
    # Calculate joint HPR for each scenario
    try:
        # HPR_j = 1 + sum_k(f_k * PL_{k,j} / BL_k)
        hpr_scenarios = 1.0 + np.dot(joint_pl / BL_vec, f_vec)
        
        if np.any(hpr_scenarios <= 0):
            return -1e6  # Invalid scenario
        
        # GHPR across all scenarios
        return float(np.prod(hpr_scenarios) ** (1.0 / len(hpr_scenarios)))
        
    except (ValueError, ZeroDivisionError):
        return -1e6


def multi_asset_max_dd(f_vec: np.ndarray, joint_pl: np.ndarray, BL_vec: np.ndarray, initial_capital: float = 10000) -> float:
    """
    Calculate maximum drawdown for multi-asset portfolio
    
    Args:
        f_vec: Array of f fractions for each asset
        joint_pl: (q x N) array of joint P/L scenarios
        BL_vec: Array of BL values for each asset
        initial_capital: Starting capital
        
    Returns:
        Maximum drawdown value
    """
    # Normalize f_vec to ensure sum <= 1
    if np.sum(f_vec) > 1.0:
        f_vec = f_vec / np.sum(f_vec)
    
    try:
        # Calculate joint HPR for each scenario
        hpr_scenarios = 1.0 + np.dot(joint_pl / BL_vec, f_vec)
        
        if np.any(hpr_scenarios <= 0):
            return 1.0  # Return max possible drawdown for invalid scenarios
        
        # Simulate equity curve
        equity_curve = initial_capital * np.cumprod(hpr_scenarios)
        equity_curve = np.concatenate([[initial_capital], equity_curve])
        
        return max_drawdown(equity_curve)
        
    except (ValueError, ZeroDivisionError):
        return 1.0


# Placeholder for genetic algorithm implementation
def find_optimal_f_multi(
    joint_pl: np.ndarray,
    max_dd_threshold: float = 0.2,
    n_generations: int = 100,
    population_size: int = 50
) -> Tuple[np.ndarray, float]:
    """
    Find optimal f fractions for multi-asset portfolio using genetic algorithm
    
    Args:
        joint_pl: (q x N) array where q=scenarios, N=assets
        max_dd_threshold: Maximum allowed drawdown
        n_generations: Number of GA generations
        population_size: Size of GA population
        
    Returns:
        Tuple of (optimal_f_vector, egm_value)
        
    Note:
        This is a placeholder implementation. Full implementation requires PyGAD or DEAP.
        For now, returns equal-weight allocation as fallback.
    """
    n_assets = joint_pl.shape[1]
    BL_vec = calculate_BL_array(joint_pl)
    
    # Fallback: equal weight allocation that respects drawdown constraint
    equal_weight = np.ones(n_assets) / n_assets
    
    # Check if equal weight satisfies constraint
    max_dd = multi_asset_max_dd(equal_weight, joint_pl, BL_vec)
    
    if max_dd <= max_dd_threshold:
        egm = multi_asset_egm(equal_weight, joint_pl, BL_vec)
        return equal_weight, egm
    else:
        # Scale down if constraint violated
        scale_factor = 0.5
        scaled_weights = equal_weight * scale_factor
        egm = multi_asset_egm(scaled_weights, joint_pl, BL_vec)
        return scaled_weights, egm


def kelly_fraction(win_prob: float, win_amount: float, loss_amount: float) -> float:
    """
    Calculate Kelly fraction for simple binary outcome
    
    Args:
        win_prob: Probability of winning (0 to 1)
        win_amount: Amount gained on win (positive)
        loss_amount: Amount lost on loss (positive)
        
    Returns:
        Kelly fraction
        
    Formula:
        f = (bp - q) / b where b = win_amount/loss_amount, p = win_prob, q = 1-p
    """
    if win_prob <= 0 or win_prob >= 1:
        return 0.0
    
    if win_amount <= 0 or loss_amount <= 0:
        return 0.0
    
    b = win_amount / loss_amount  # Odds ratio
    p = win_prob
    q = 1 - win_prob
    
    kelly_f = (b * p - q) / b
    
    # Ensure non-negative and reasonable bounds
    return max(0.0, min(kelly_f, 0.25))  # Cap at 25% for safety


def confidence_weighted_f(base_f: float, confidence: float) -> float:
    """
    Adjust f fraction based on prediction confidence
    
    Args:
        base_f: Base optimal f fraction
        confidence: Confidence level (0 to 1)
        
    Returns:
        Confidence-adjusted f fraction
        
    Formula:
        f_adjusted = base_f * confidence
    """
    if confidence < 0 or confidence > 1:
        raise ValueError("Confidence must be between 0 and 1")
    
    return base_f * confidence


def validate_f_constraints(f_values: np.ndarray, max_total: float = 1.0) -> bool:
    """
    Validate that f values meet LSM constraints
    
    Args:
        f_values: Array of f fractions
        max_total: Maximum sum of all fractions
        
    Returns:
        True if constraints satisfied, False otherwise
    """
    # Check individual bounds
    if np.any(f_values < 0) or np.any(f_values >= 1):
        return False
    
    # Check total allocation
    if np.sum(f_values) > max_total:
        return False
    
    return True 