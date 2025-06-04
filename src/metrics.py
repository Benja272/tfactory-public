"""
LSM Metrics Module

Financial performance metrics following Ralph Vince's Leverage Space Model (LSM) framework.
All metrics are based on geometric means and drawdown-adjusted returns.
"""

from typing import Union, Optional, Any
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
    Compute Geometric Holding Period Return (GHPR)
    
    Args:
        pl_array: Array of trade P/L values
        f: Fraction of capital risked
        BL: Largest single-trade loss magnitude
        
    Returns:
        GHPR value
        
    Formula:
        GHPR(f) = [∏(i=1 to n) HPR_i(f)]^(1/n)
    """
    hpr_array = compute_hpr(pl_array, f, BL)
    return float(np.prod(hpr_array) ** (1.0 / len(hpr_array)))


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
        RoMaD ratio
        
    Formula:
        RoMaD(f) = EGM(f) / MaxDD(f)
    """
    if max_dd_value == 0:
        return np.inf if egm_value > 0 else 0.0
    
    return egm_value / max_dd_value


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