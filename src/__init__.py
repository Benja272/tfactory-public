"""
Trading Factory - Modular Algorithmic Trading Library

Phase 1: Basic Infrastructure ✅
- Data fetching (yfinance, ccxt)
- Preprocessing (log returns, signal alignment)
- Basic backtesting with costs

Phase 2: LSM Performance Metrics ✅
- LSM metrics (HPR, GHPR, EGM, TWR, RoMaD)
- Comprehensive performance measurement
- Geometric mean-based calculations

Phase 3: LSM Position Sizing ✅
- Kelly fraction and confidence weighting
- Single-asset f optimization via grid search
- Multi-asset f optimization with genetic algorithms
- CAR and MaxDD constraint validation
"""

# Phase 1 - Basic Infrastructure
from .data_fetcher import DataFetcher
from .preprocessing import (
    compute_log_returns,
    align_signals_and_prices,
    validate_data_quality,
    fill_missing_data
)
from .backtest import Backtester

# Phase 2 - LSM Performance Metrics  
from .metrics import (
    compute_hpr,
    geometric_mean,
    compute_ghpr,
    time_weighted_return,
    max_drawdown,
    vince_drawdown_risk,
    romad,
    profit_factor,
    sharpe_ratio,
    compute_lsm_metrics,
    simulate_equity_curve
)

# Phase 3 - LSM Position Sizing
from .position_sizing import (
    find_optimal_f_single,
    find_optimal_f_multi,
    kelly_fraction,
    confidence_weighted_f,
    validate_f_constraints
)

__version__ = "0.3.0"
__author__ = "Trading Factory"

__all__ = [
    # Phase 1 - Basic Infrastructure
    "DataFetcher",
    "compute_log_returns",
    "align_signals_and_prices", 
    "validate_data_quality",
    "fill_missing_data",
    "Backtester",
    
    # Phase 2 - LSM Performance Metrics
    "compute_hpr",
    "geometric_mean", 
    "compute_ghpr",
    "time_weighted_return",
    "max_drawdown",
    "vince_drawdown_risk",
    "romad",
    "profit_factor",
    "sharpe_ratio",
    "compute_lsm_metrics",
    "simulate_equity_curve",
    
    # Phase 3 - LSM Position Sizing
    "find_optimal_f_single",
    "find_optimal_f_multi", 
    "kelly_fraction",
    "confidence_weighted_f",
    "validate_f_constraints"
] 