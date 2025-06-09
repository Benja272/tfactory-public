"""
LSM Metrics Module

Financial performance metrics following Ralph Vince's Leverage Space Model (LSM) framework.
All metrics are based on geometric means and drawdown-adjusted returns.
"""

from typing import Union, Optional, Any, List, Dict
import pandas as pd
import numpy as np
from numpy.typing import ArrayLike


def compute_hpr(pl_array: np.ndarray, f: float, BL: float) -> np.ndarray:
    """
    Compute Holding Period Return (HPR) for each trade
    
    Args:
        pl_array: Array of trade P/L values (signed)
        f: Fraction of capital risked (0 < f < 1)
        BL: Largest single-trade loss magnitude (positive value)
        
    Returns:
        Array of HPR values
        
    Formula:
        HPR_i(f) = 1 + f * (PL_i / BL)
    """
    if BL <= 0:
        raise ValueError("BL must be positive")
    if f <= 0 or f >= 1:
        raise ValueError("f must be between 0 and 1")
    
    hpr = 1.0 + f * (pl_array / BL)
    
    # Check for negative HPR values (capital goes to zero or negative)
    if np.any(hpr <= 0):
        raise ValueError("HPR values must be positive. Reduce f or check P/L data.")
    
    return hpr


def geometric_mean(returns: Union[pd.Series, ArrayLike]) -> float:
    """
    Calculate geometric mean return (EGM - Expected Geometric Mean)
    
    Args:
        returns: Series or array of returns
        
    Returns:
        Geometric mean of returns
        
    Formula:
        EGM(f) = [∏(i=1 to n) HPR_i(f)]^(1/n)
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)
    
    if len(returns_array) == 0:
        return 0.0
    
    # Handle negative values
    if np.any(returns_array <= 0):
        # Convert to HPR format if these are simple returns
        hpr_values = 1.0 + returns_array
        if np.any(hpr_values <= 0):
            return -np.inf  # Invalid geometric mean
        return float(np.prod(hpr_values) ** (1.0 / len(hpr_values)) - 1.0)
    
    # If these are already HPR values
    return float(np.prod(returns_array) ** (1.0 / len(returns_array)))


def compute_ghpr(pl_array: np.ndarray, f: float, BL: float) -> float:
    """
    Compute traditional Geometric Holding Period Return (GHPR)
    
    Args:
        pl_array: Array of trade P/L values
        f: Fraction of capital risked
        BL: Largest single-trade loss magnitude
        
    Returns:
        GHPR value (equal weighting)
        
    Formula:
        GHPR(f) = [∏(i=1 to n) HPR_i(f)]^(1/n)
    """
    hpr_array = compute_hpr(pl_array, f, BL)
    return float(np.prod(hpr_array) ** (1.0 / len(hpr_array)))


def compute_weighted_ghpr(
    scenario_combinations: List[Dict],
    f_vector: np.ndarray,
    bl_vector: np.ndarray
) -> float:
    """
    Enhanced GHPR using empirical probabilities:
    GHPR(f₁, .., fₙ) = ∏ₖ₌₁ⁿ HPR(f₁, .., fₙ)ₖ^probₖ
    
    Args:
        scenario_combinations: List of scenario dictionaries with joint probabilities
        f_vector: Position size fractions for each system
        bl_vector: Largest loss magnitudes for each system
        
    Returns:
        Weighted GHPR value
        
    Where:
    - Each HPR is raised to the power of its empirical probability P_i
    - probₖ = ∏ᵢ P_i (joint probability from K-means clustering)
    - P_i = (trades in cluster i) / (total trades)
    
    This replaces equal weighting with realistic empirical weighting
    """
    ghpr = 1.0
    
    for combo in scenario_combinations:
        # Calculate HPR for this joint scenario
        hpr = 1.0 + np.sum(f_vector * (combo['scenario_values'] / bl_vector))
        
        # Each HPR raised to the power of its empirical probability
        if hpr > 0:
            ghpr *= (hpr ** combo['joint_probability'])
        else:
            return 0.0  # Ruin scenario
    
    return ghpr


def time_weighted_return(pl_array: np.ndarray, f: float, BL: float) -> float:
    """
    Compute Time-Weighted Return (TWR)
    
    Args:
        pl_array: Array of trade P/L values
        f: Fraction of capital risked
        BL: Largest single-trade loss magnitude
        
    Returns:
        TWR value
        
    Formula:
        TWR(f) = ∏(i=1 to n) HPR_i(f)
    """
    hpr_array = compute_hpr(pl_array, f, BL)
    return float(np.prod(hpr_array))


def max_drawdown(equity_curve: Union[pd.Series, ArrayLike]) -> float:
    """
    Calculate maximum drawdown from equity curve
    
    Args:
        equity_curve: Series or array of equity values over time
        
    Returns:
        Maximum drawdown as a fraction (0 to 1)
        
    Formula:
        MaxDD = max_t[1 - Equity(t) / max(s≤t) Equity(s)]
    """
    curve_array = np.asarray(equity_curve.values if isinstance(equity_curve, pd.Series) else equity_curve)
    
    if len(curve_array) == 0:
        return 0.0
    
    # Calculate running maximum
    running_max = np.maximum.accumulate(curve_array)
    
    # Calculate drawdown at each point
    drawdown = (running_max - curve_array) / running_max
    
    return float(np.max(drawdown))


def vince_drawdown_risk(equity: pd.Series, confidence: float = 0.95, periods_per_year: int = 365) -> dict:
    """
    Implements Vince's drawdown engine. Given an equity curve (Pandas Series of portfolio value),
    it computes:
      - historical peak‐to‐trough drawdowns for each period
      - probability that future drawdown exceeds a percentage threshold
      - CAR (Current Account Risk) and RRR (Risk‐Return Ratio) per Vince's formulas

    Args:
        equity (pd.Series): Time series of portfolio equity (cumulative value).
        confidence (float): Confidence level for drawdown (e.g., 0.95).
        periods_per_year (int): Number of periods per year (365 for crypto, 252 for stocks, etc.).

    Returns:
        {
            'peaks': np.ndarray,        # Running maximum of equity
            'drawdowns': np.ndarray,    # Drawdown at each timestamp
            'max_dd': float,            # Maximum historical drawdown
            'car': float,               # Current Account Risk at given confidence
            'rrr': float                # Risk‐Return Ratio (CAGR / CAR)
        }

    Notes:
      - CAR is the quantile (1 ‒ confidence) of historical drawdown distribution.
      - RRR = CAGR(equity) / CAR, matching Vince's "CAR vs. Compound Return" analysis.
      - periods_per_year: 365 for crypto (24/7), 252 for stocks, 365*24 for hourly, etc.
    """
    # 1) compute running peak and drawdown array
    peaks = np.asarray(equity.cummax().values)
    equity_values = np.asarray(equity.values)
    dd = (peaks - equity_values) / peaks

    # 2) historical max drawdown
    max_dd = float(dd.max())

    # 3) estimate CAR = historical drawdown quantile at (1 ‒ confidence)
    #    e.g., CAR_95 = np.quantile(dd, 0.95)
    car = float(np.quantile(dd, confidence))

    # 4) compute CAGR from equity: CAGR = (final/initial)^(1/years) ‒ 1
    num_periods = len(equity)
    years = num_periods / periods_per_year  # flexible periods per year
    start_val, end_val = equity.iloc[0], equity.iloc[-1]
    cagr = (end_val / start_val) ** (1 / years) - 1

    # 5) Risk‐Return Ratio (RRR) = CAGR / CAR (if CAR > 0)
    rrr = float(cagr / car) if car > 0 else np.nan

    return {
        'peaks': peaks,
        'drawdowns': dd,
        'max_dd': max_dd,
        'car': car,
        'rrr': rrr
    }


def romad(egm_value: float, max_dd_value: float) -> float:
    """
    Calculate Return over Maximum Drawdown (RoMaD)
    
    Args:
        egm_value: Expected Geometric Mean return
        max_dd_value: Maximum drawdown value
        
    Returns:
        RoMaD ratio (finite value for statistical compatibility)
        
    Formula:
        RoMaD(f) = EGM(f) / MaxDD(f)
    """
    # Handle edge cases with finite values for statistical compatibility
    if not np.isfinite(egm_value):
        return 0.0
    
    if max_dd_value == 0:
        if egm_value > 0:
            return 10000.0  # Large finite value instead of infinity
        elif egm_value < 0:
            return -10000.0  # Large negative finite value  
        else:
            return 0.0  # No return, no drawdown
    
    # Handle very small drawdowns (less than 0.0001 or 0.01%)
    if abs(max_dd_value) < 1e-4:
        if egm_value > 0:
            return 10000.0  # Cap at a large but finite value
        else:
            return egm_value / 1e-4  # Use minimum threshold
    
    result = egm_value / max_dd_value
    
    # Ensure finite result for statistical functions
    if not np.isfinite(result):
        return 0.0
    
    # Cap extreme values to prevent statistical issues
    return float(np.clip(result, -10000.0, 10000.0))


def profit_factor(pl_array: np.ndarray) -> float:
    """
    Calculate Profit Factor
    
    Args:
        pl_array: Array of trade P/L values
        
    Returns:
        Profit factor
        
    Formula:
        ProfitFactor = sum(winning trades) / sum(|losing trades|)
    """
    winning_trades = pl_array[pl_array > 0]
    losing_trades = pl_array[pl_array < 0]
    
    if len(losing_trades) == 0:
        return np.inf if len(winning_trades) > 0 else 1.0
    
    total_wins = float(np.sum(winning_trades))
    total_losses = float(np.sum(np.abs(losing_trades)))
    
    return total_wins / total_losses if total_losses > 0 else np.inf


def sharpe_ratio(returns: Union[pd.Series, ArrayLike], risk_free_rate: float = 0.0) -> float:
    """
    Calculate Sharpe ratio
    
    Args:
        returns: Series or array of returns
        risk_free_rate: Risk-free rate (annual)
        
    Returns:
        Sharpe ratio
        
    Formula:
        Sharpe = (mean_return - risk_free_rate) / std_return
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)
    
    if len(returns_array) == 0:
        return 0.0
    
    # Need at least 2 data points to calculate standard deviation with ddof=1
    if len(returns_array) < 2:
        return 0.0
    
    mean_return = float(np.mean(returns_array))
    std_return = float(np.std(returns_array, ddof=1))
    
    if std_return == 0:
        return 0.0
    
    return (mean_return - risk_free_rate) / std_return


def compute_lsm_metrics(
    pl_array: np.ndarray,
    equity_curve: Union[pd.Series, ArrayLike],
    f: float,
    BL: Optional[float] = None
) -> dict:
    """
    Compute comprehensive LSM metrics for a trading strategy
    
    Args:
        pl_array: Array of trade P/L values
        equity_curve: Equity curve over time
        f: Fraction of capital risked
        BL: Largest single-trade loss magnitude (calculated if not provided)
        
    Returns:
        Dictionary containing all LSM metrics
    """
    if BL is None:
        BL = float(-np.min(pl_array)) if np.min(pl_array) < 0 else 1.0
    
    # Ensure equity_curve is numpy array
    curve_array = np.asarray(equity_curve.values if isinstance(equity_curve, pd.Series) else equity_curve)
    
    # Compute LSM metrics
    hpr_array = compute_hpr(pl_array, f, BL)
    ghpr_value = compute_ghpr(pl_array, f, BL)
    twr_value = time_weighted_return(pl_array, f, BL)
    egm_value = geometric_mean(hpr_array)
    max_dd_value = max_drawdown(curve_array)
    romad_value = romad(egm_value, max_dd_value)
    pf_value = profit_factor(pl_array)
    sharpe_value = sharpe_ratio(pl_array)
    
    return {
        'f_fraction': f,
        'BL': BL,
        'n_trades': len(pl_array),
        'hpr_mean': float(np.mean(hpr_array)),
        'ghpr': ghpr_value,
        'twr': twr_value,
        'egm': egm_value,
        'max_drawdown': max_dd_value,
        'romad': romad_value,
        'profit_factor': pf_value,
        'sharpe_ratio': sharpe_value,
        'total_return': float((curve_array[-1] / curve_array[0]) - 1) if len(curve_array) > 0 else 0.0
    }


def compute_portfolio_lsm_metrics(
    pl_matrix: np.ndarray,
    f_vector: np.ndarray,
    n_clusters: int = 10,
    use_car: bool = False
) -> dict:
    """
    LSM analysis for portfolio of trading systems using empirical distributions
    
    Args:
        pl_matrix: 2D array where columns = systems, rows = trades
        f_vector: Position size fractions for each system
        n_clusters: Number of K-means clusters per system
        use_car: Whether to use CAR instead of MaxDD
        
    Returns:
        Dictionary with portfolio-level LSM metrics
        
    Process:
    1. Create K-means clusters for each system → empirical probabilities P_i
    2. Generate all scenario combinations → joint probabilities probₖ = ∏ᵢ P_i
    3. Calculate weighted GHPR: ∏ₖ HPRₖ^probₖ (each HPR raised to empirical probability)
    4. Compute portfolio-level risk metrics using aggregate equity curve
    """
    # Import here to avoid circular imports
    from .position_sizing import (
        create_empirical_distribution, 
        generate_scenario_combinations,
        simulate_aggregate_equity
    )
    
    # Ensure 2D matrix
    if pl_matrix.ndim == 1:
        pl_matrix = pl_matrix.reshape(-1, 1)
    
    n_trades, n_systems = pl_matrix.shape
    
    # Calculate BL vector
    bl_vector = np.array([
        float(-np.min(pl_matrix[:, k])) if np.min(pl_matrix[:, k]) < 0 else 1.0
        for k in range(n_systems)
    ])
    
    # Create empirical distributions
    distributions = []
    for k in range(n_systems):
        dist = create_empirical_distribution(pl_matrix[:, k], n_clusters)
        distributions.append(dist)
    
    # Generate scenario combinations
    scenario_combinations = generate_scenario_combinations(distributions)
    
    # Calculate weighted GHPR
    weighted_ghpr = compute_weighted_ghpr(scenario_combinations, f_vector, bl_vector)
    
    # Simulate portfolio equity curve
    equity_curve = simulate_aggregate_equity(f_vector, scenario_combinations, bl_vector)
    
    # Calculate portfolio metrics
    max_dd_value = max_drawdown(equity_curve)
    
    if use_car:
        equity_series = pd.Series(equity_curve)
        vince_result = vince_drawdown_risk(equity_series, confidence=0.95)
        risk_metric = vince_result['car']
        risk_metric_name = 'car'
        vince_rrr = vince_result['rrr']
    else:
        risk_metric = max_dd_value
        risk_metric_name = 'max_dd'
        vince_rrr = np.nan
    
    # RoMaD calculation
    romad_value = romad(weighted_ghpr - 1.0, risk_metric)
    
    return {
        'weighted_ghpr': weighted_ghpr,
        'max_drawdown': max_dd_value,
        'romad': romad_value,
        'n_scenarios': len(scenario_combinations),
        'n_systems': n_systems,
        'f_vector': f_vector,
        'bl_vector': bl_vector,
        'total_return': (equity_curve[-1] / equity_curve[0]) - 1 if len(equity_curve) > 0 else 0.0,
        'vince_rrr': vince_rrr,
        f'{risk_metric_name}': risk_metric
    }


def simulate_equity_curve(pl_array: np.ndarray, f: float, BL: float, initial_capital: float = 10000) -> np.ndarray:
    """
    Simulate equity curve from P/L array using LSM
    
    Args:
        pl_array: Array of trade P/L values
        f: Fraction of capital risked
        BL: Largest single-trade loss magnitude
        initial_capital: Starting capital
        
    Returns:
        Array of equity values over time
    """
    hpr_array = compute_hpr(pl_array, f, BL)
    equity_curve = initial_capital * np.cumprod(hpr_array)
    
    # Prepend initial capital
    return np.concatenate([[initial_capital], equity_curve]) 