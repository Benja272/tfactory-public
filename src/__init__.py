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

Phase 3: Enhanced LSM Position Sizing ✅
- Empirical distribution approach using K-means clustering
- Unified position sizing function for single and multi-asset optimization
- HPR^P_i weighting with empirical probabilities
- Scenario-based optimization with joint probability modeling
- Advanced risk constraints (CAR and MaxDD)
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
    compute_weighted_ghpr,
    time_weighted_return,
    max_drawdown,
    vince_drawdown_risk,
    romad,
    profit_factor,
    sharpe_ratio,
    compute_lsm_metrics,
    compute_portfolio_lsm_metrics,
    simulate_equity_curve
)

# Phase 3 - Enhanced LSM Position Sizing
from .position_sizing import (
    # New unified approach
    find_optimal_f,
    create_empirical_distribution,
    generate_scenario_combinations,
    compute_empirical_ghpr,
    simulate_aggregate_equity,
    compute_joint_hpr,
    
    # Legacy functions (backward compatibility)
    kelly_fraction,
    confidence_weighted_f
)

__version__ = "0.3.1"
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
    "compute_weighted_ghpr",
    "time_weighted_return",
    "max_drawdown",
    "vince_drawdown_risk",
    "romad",
    "profit_factor",
    "sharpe_ratio",
    "compute_lsm_metrics",
    "compute_portfolio_lsm_metrics",
    "simulate_equity_curve",
    
    # Phase 3 - Enhanced LSM Position Sizing
    "find_optimal_f",
    "create_empirical_distribution",
    "generate_scenario_combinations", 
    "compute_empirical_ghpr",
    "simulate_aggregate_equity",
    "compute_joint_hpr",
    "kelly_fraction",
    "confidence_weighted_f"
] 