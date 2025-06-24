"""
Metrics and Performance Calculation Module

This module contains functions for calculating various performance metrics
used in algorithmic trading and backtesting.
"""

import pandas as pd
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm
from typing import Union, Optional, List, Dict

# Note: position_sizing imports moved inside functions to avoid circular imports

def compute_hpr(log_returns_array: np.ndarray, f: float, largest_log_loss: float) -> np.ndarray:
    """
    Compute Holding Period Return (HPR) for each trade using log returns
    
    Args:
        log_returns_array: Array of trade log returns (e.g., 0.02 for 2% return)
        f: Fraction of capital risked (0 < f ≤ 1, where f=1 means 100% capital)
        largest_log_loss: Largest single-trade log loss magnitude (positive value)
        
    Returns:
        Array of HPR values
        
    Formula:
        HPR_i(f) = 1 + f * (log_return_i / largest_log_loss)
        
    Example:
        - log_return_i = 0.02 (2% gain)
        - largest_log_loss = 0.05 (5% largest loss)
        - f = 0.25 (25% of capital)
        - HPR_i = 1 + 0.25 * (0.02 / 0.05) = 1 + 0.25 * 0.4 = 1.1
    """
    if largest_log_loss <= 0:
        raise ValueError("largest_log_loss must be positive")
    if f <= 0 or f > 1:
        raise ValueError("f must be between 0 and 1 (where f=1 means 100% capital)")
    
    hpr = 1.0 + f * (log_returns_array / largest_log_loss)
    
    # Check for negative HPR values (capital goes to zero or negative)
    if np.any(hpr <= 0):
        raise ValueError("HPR values must be positive. Reduce f or check log returns data.")
    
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


def compute_ghpr(log_returns_array: np.ndarray, f: float, largest_log_loss: float) -> float:
    """
    Compute traditional Geometric Holding Period Return (GHPR) using log returns
    
    Args:
        log_returns_array: Array of trade log returns
        f: Fraction of capital risked (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade log loss magnitude
        
    Returns:
        GHPR value (equal weighting)
        
    Formula:
        GHPR(f) = [∏(i=1 to n) HPR_i(f)]^(1/n)
    """
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
    return float(np.prod(hpr_array) ** (1.0 / len(hpr_array)))


def compute_weighted_ghpr(
    scenario_combinations: List[Dict],
    f_vector: np.ndarray,
    largest_log_loss_vector: np.ndarray
) -> float:
    """
    Enhanced GHPR using empirical probabilities with log returns:
    GHPR(f₁, .., fₙ) = ∏ₖ₌₁ⁿ HPR(f₁, .., fₙ)ₖ^probₖ
    
    Args:
        scenario_combinations: List of scenario dictionaries with joint probabilities
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        largest_log_loss_vector: Largest log loss magnitudes for each system
        
    Returns:
        Weighted GHPR value
        
    Where:
    - Each HPR is raised to the power of its empirical probability P_i
    - probₖ = ∏ᵢ P_i (joint probability from K-means clustering)
    - P_i = (trades in cluster i) / (total trades)
    - scenario_values now contain log returns instead of dollar P&L
    
    This replaces equal weighting with realistic empirical weighting
    """
    ghpr = 1.0
    
    for combo in scenario_combinations:
        # Calculate HPR for this joint scenario using log returns
        hpr = 1.0 + np.sum(f_vector * (combo['scenario_values'] / largest_log_loss_vector))
        
        # Each HPR raised to the power of its empirical probability
        if hpr > 0:
            ghpr *= (hpr ** combo['joint_probability'])
        else:
            return 0.0  # Ruin scenario
    
    return ghpr


def time_weighted_return(log_returns_array: np.ndarray, f: float, largest_log_loss: float) -> float:
    """
    Compute Time-Weighted Return (TWR) using log returns
    
    Args:
        log_returns_array: Array of trade log returns
        f: Fraction of capital risked (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade log loss magnitude
        
    Returns:
        TWR value
        
    Formula:
        TWR(f) = ∏(i=1 to n) HPR_i(f)
    """
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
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


def vince_drawdown_risk(
    pl_series: pd.Series,
    confidence: float = 0.95,
    error: float = 0.01,
    periods_per_year: int = 365,
    initial_capital: float = 10000.0,
    returns: bool = True,
    ruin_threshold: float = 0.5
) -> dict:
    """
    Unified Vince drawdown engine with ruin risk.

    Given a P/L series, this function:
      1) Estimates required Monte Carlo runs for ±error at confidence.
      2) Generates permuted equity curves and tracks each sim's min equity.
      3) Computes drawdown metrics on the stacked series.
      4) Calculates ruin risk: fraction of simulations below threshold.

    Args:
        pl_series: pd.Series of per-period P/L or returns.
        confidence: quantile for CAR (same as percentile constraint).
        error: ±error margin for CAR estimate.
        periods_per_year: bars per year (e.g., 365).
        initial_capital: starting equity per simulation.
        returns: if True, treat pl_series as returns; else as absolute P/L.
        ruin_threshold: fraction of initial equity defining ruin (e.g., 0.5).

    Returns:
        {
            'peaks': np.ndarray,       # running max of stacked equity
            'drawdowns': np.ndarray,   # drawdown values
            'max_dd': float,           # maximum historical drawdown
            'car': float,              # Current Account Risk at confidence
            'rrr': float,              # Risk-Return Ratio (CAGR/CAR)
            'ruin_risk': float         # probability of falling below threshold
        }
    """
    # 1) Determine number of simulations
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = 0.5
    n_sims = int((z / error) ** 2 * p * (1 - p))
    print(f"Number of simulations needed: {n_sims}")

    # 2) Generate equity curves and record minima
    all_equity = []
    ruin_count = 0
    pl_vals = np.asarray(pl_series.values)  # Ensure numpy array
    for _ in range(n_sims):
        perm = np.random.permutation(pl_vals)
        if returns:
            eq = initial_capital * np.cumprod(1 + perm)
        else:
            eq = initial_capital + np.cumsum(perm)
        all_equity.append(eq)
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

    return {
        'peaks': peaks,
        'drawdowns': dd,
        'max_dd': max_dd,
        'car': car,
        'rrr': rrr,
        'ruin_risk': ruin_risk
    }


def romad(egm_value: float, max_dd_value: float) -> float:
    """
    Calculate Return over Maximum Drawdown (RoMaD)
    
    Args:
        egm_value: Expected Geometric Mean return
        max_dd_value: Maximum drawdown value
        
    Returns:
        RoMaD ratio
        
    Raises:
        ValueError: When max_dd_value is zero but egm_value is non-zero
        
    Formula:
        RoMaD(f) = EGM(f) / MaxDD(f)
    """
    if not np.isfinite(egm_value):
        raise ValueError(f"EGM value must be finite, got: {egm_value}")
    
    if max_dd_value == 0:
        if egm_value == 0:
            return 0.0  # No return, no drawdown
        else:
            raise ValueError(f"Cannot calculate RoMaD: max drawdown is zero but EGM is {egm_value}")
    
    if max_dd_value < 0:
        raise ValueError(f"Maximum drawdown must be non-negative, got: {max_dd_value}")
    
    result = egm_value / max_dd_value
    
    if not np.isfinite(result):
        raise ValueError(f"RoMaD calculation resulted in non-finite value: {result}")
    
    return float(result)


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
    log_returns_array: np.ndarray,
    equity_curve: Union[pd.Series, ArrayLike],
    f: float,
    largest_log_loss: Optional[float] = None
) -> dict:
    """
    Compute comprehensive LSM metrics for a trading strategy using log returns
    
    Args:
        log_returns_array: Array of trade log returns
        equity_curve: Equity curve over time
        f: Fraction of capital risked (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade log loss magnitude (calculated if not provided)
        
    Returns:
        Dictionary containing all LSM metrics
    """
    if largest_log_loss is None:
        largest_log_loss = float(-np.min(log_returns_array)) if np.min(log_returns_array) < 0 else 1.0
    
    # Ensure equity_curve is numpy array
    curve_array = np.asarray(equity_curve.values if isinstance(equity_curve, pd.Series) else equity_curve)
    
    # Compute LSM metrics using log returns
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
    ghpr_value = compute_ghpr(log_returns_array, f, largest_log_loss)
    twr_value = time_weighted_return(log_returns_array, f, largest_log_loss)
    egm_value = geometric_mean(hpr_array)
    max_dd_value = max_drawdown(curve_array)
    romad_value = romad(egm_value, max_dd_value)
    pf_value = profit_factor(log_returns_array)  # Note: profit_factor should handle log returns
    sharpe_value = sharpe_ratio(log_returns_array)  # Note: sharpe_ratio should handle log returns
    
    return {
        'f_fraction': f,
        'largest_log_loss': largest_log_loss,
        'n_trades': len(log_returns_array),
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
    log_returns_matrix: np.ndarray,
    f_vector: np.ndarray,
    n_clusters: int = 10,
    use_car: bool = False,
    car_confidence: float = 0.95,
    ruin_threshold: float = 0.5
) -> dict:
    """
    LSM analysis for portfolio of trading systems using empirical distributions and log returns
    
    Args:
        log_returns_matrix: 2D array where columns = systems, rows = trades (log returns)
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        n_clusters: Number of K-means clusters per system
        use_car: Whether to use CAR instead of MaxDD
        car_confidence: Confidence level for CAR calculation
        ruin_threshold: Fraction of initial capital defining ruin
        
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
    if log_returns_matrix.ndim == 1:
        log_returns_matrix = log_returns_matrix.reshape(-1, 1)
    
    n_trades, n_systems = log_returns_matrix.shape
    
    # Calculate largest log loss vector
    largest_log_loss_vector = np.array([
        float(-np.min(log_returns_matrix[:, k])) if np.min(log_returns_matrix[:, k]) < 0 else 1.0
        for k in range(n_systems)
    ])
    
    # Create empirical distributions
    distributions = []
    for k in range(n_systems):
        dist = create_empirical_distribution(log_returns_matrix[:, k], n_clusters)
        distributions.append(dist)
    
    # Generate scenario combinations
    scenario_combinations = generate_scenario_combinations(distributions)
    
    # Calculate weighted GHPR
    weighted_ghpr = compute_weighted_ghpr(scenario_combinations, f_vector, largest_log_loss_vector)
    
    # Simulate portfolio equity curve
    equity_curve = simulate_aggregate_equity(f_vector, scenario_combinations, largest_log_loss_vector)
    
    # Calculate portfolio metrics
    max_dd_value = max_drawdown(equity_curve)
    
    # Calculate portfolio log returns for Vince analysis
    portfolio_log_returns = np.sum(log_returns_matrix * f_vector, axis=1)  # Weighted portfolio log returns per trade
    portfolio_log_returns_series = pd.Series(portfolio_log_returns)
    
    if use_car:
        vince_result = vince_drawdown_risk(
            portfolio_log_returns_series, 
            confidence=car_confidence,
            returns=True,  # Log returns, not P&L values
            ruin_threshold=ruin_threshold
        )
        risk_metric = vince_result['car']
        risk_metric_name = 'car'
        vince_rrr = vince_result['rrr']
        ruin_risk = vince_result['ruin_risk']
    else:
        risk_metric = max_dd_value
        risk_metric_name = 'max_dd'
        vince_rrr = np.nan
        ruin_risk = np.nan
    
    # RoMaD calculation
    romad_value = romad(weighted_ghpr - 1.0, risk_metric)
    
    return {
        'weighted_ghpr': weighted_ghpr,
        'max_drawdown': max_dd_value,
        'romad': romad_value,
        'n_scenarios': len(scenario_combinations),
        'n_systems': n_systems,
        'f_vector': f_vector,
        'largest_log_loss_vector': largest_log_loss_vector,
        'total_return': (equity_curve[-1] / equity_curve[0]) - 1 if len(equity_curve) > 0 else 0.0,
        'vince_rrr': vince_rrr,
        'ruin_risk': ruin_risk,
        f'{risk_metric_name}': risk_metric
    }


def simulate_equity_curve(log_returns_array: np.ndarray, f: float, largest_log_loss: float, initial_capital: float = 10000) -> np.ndarray:
    """
    Simulate equity curve from log returns using position sizing
    
    Args:
        log_returns_array: Array of trade log returns
        f: Position size fraction (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade log loss magnitude
        initial_capital: Starting capital
        
    Returns:
        Array of equity values over time
    """
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
    equity_curve = np.zeros(len(hpr_array) + 1)
    equity_curve[0] = initial_capital
    
    for i, hpr in enumerate(hpr_array):
        equity_curve[i + 1] = equity_curve[i] * hpr
    
    return equity_curve


def calculate_romad_from_returns(returns: Union[pd.Series, np.ndarray], return_type: str = 'log') -> float:
    """
    Calculate Return over Maximum Drawdown (RoMaD) from returns series.
    
    Args:
        returns: Series or array of returns
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)
        
    Returns:
        RoMaD ratio
        
    Formula:
        RoMaD = total_return / max_drawdown
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)
    
    if len(returns_array) == 0:
        return 0.0
    
    if return_type == 'log':
        # For log returns: cumulative sum gives total log return
        cumulative_returns = np.cumsum(returns_array)
        total_return = cumulative_returns[-1] if len(cumulative_returns) > 0 else 0.0
        
        # Calculate maximum drawdown in log space
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = running_max - cumulative_returns
        max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
        
    else:  # simple returns
        # For simple returns: cumulative product gives total return
        cumulative_returns = np.cumprod(1 + returns_array) - 1
        total_return = cumulative_returns[-1] if len(cumulative_returns) > 0 else 0.0
        
        # Calculate maximum drawdown
        equity_curve = 1 + cumulative_returns
        running_max = np.maximum.accumulate(equity_curve)
        drawdowns = (running_max - equity_curve) / running_max
        max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
    
    # Handle edge cases
    if max_drawdown > 0:
        return float(total_return / max_drawdown)
    else:
        return float(total_return) if total_return > 0 else 0.0


def calculate_sharpe_from_returns(returns: Union[pd.Series, np.ndarray], risk_free_rate: float = 0.0) -> float:
    """
    Calculate Sharpe ratio from returns series.
    
    Args:
        returns: Series or array of returns (any type)
        risk_free_rate: Risk-free rate (annualized)
        
    Returns:
        Sharpe ratio
        
    Formula:
        Sharpe = (mean_return - risk_free_rate) / std_return
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)
    
    if len(returns_array) == 0:
        return 0.0
    
    # Need at least 2 data points to calculate standard deviation
    if len(returns_array) < 2:
        return 0.0
    
    mean_return = float(np.mean(returns_array))
    std_return = float(np.std(returns_array, ddof=1))
    
    if std_return == 0:
        return 0.0
    
    return (mean_return - risk_free_rate) / std_return


def calculate_total_return_from_returns(returns: Union[pd.Series, np.ndarray], return_type: str = 'log') -> float:
    """
    Calculate total return from returns series.
    
    Args:
        returns: Series or array of returns
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)
        
    Returns:
        Total return
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)
    
    if len(returns_array) == 0:
        return 0.0
    
    if return_type == 'log':
        # For log returns: sum gives total log return
        return float(np.sum(returns_array))
    else:  # simple returns
        # For simple returns: cumulative product
        return float(np.prod(1 + returns_array) - 1)


def calculate_max_drawdown_from_returns(returns: Union[pd.Series, np.ndarray], return_type: str = 'log') -> float:
    """
    Calculate maximum drawdown from returns series.
    
    Args:
        returns: Series or array of returns
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)
        
    Returns:
        Maximum drawdown as a fraction
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)
    
    if len(returns_array) == 0:
        return 0.0
    
    if return_type == 'log':
        # For log returns
        cumulative_returns = np.cumsum(returns_array)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = running_max - cumulative_returns
        return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0
        
    else:  # simple returns
        # For simple returns
        equity_curve = np.cumprod(1 + returns_array)
        running_max = np.maximum.accumulate(equity_curve)
        drawdowns = (running_max - equity_curve) / running_max
        return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0


def calculate_performance_metrics(
    returns: Union[pd.Series, np.ndarray], 
    metric: str = 'romad',
    return_type: str = 'log',
    risk_free_rate: float = 0.0
) -> float:
    """
    Unified function to calculate performance metrics from returns.
    
    Args:
        returns: Series or array of returns
        metric: Performance metric to calculate ('romad', 'sharpe', 'total_return', 'max_drawdown')
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)
        risk_free_rate: Risk-free rate for Sharpe ratio calculation
        
    Returns:
        Performance metric value
    """
    if metric == 'romad':
        return calculate_romad_from_returns(returns, return_type)
    elif metric == 'sharpe':
        return calculate_sharpe_from_returns(returns, risk_free_rate)
    elif metric == 'total_return':
        return calculate_total_return_from_returns(returns, return_type)
    elif metric == 'max_drawdown':
        return calculate_max_drawdown_from_returns(returns, return_type)
    else:
        # Default to total return
        return calculate_total_return_from_returns(returns, return_type) 