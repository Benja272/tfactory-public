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

Phase 5: Comprehensive Testing Framework ✅
- Unified Tester class with intelligent caching
- Walk-forward testing with permutation validation
- Position sizing validation with empirical distributions
- Statistical robustness testing framework
"""

# Core Infrastructure
from .data_fetcher import DataFetcher
from .preprocessing import (
    OHLCData, MultiMarketOHLC, create_ohlc_data, create_multi_market_ohlc,
    compute_log_returns, align_signals_and_prices, validate_data_quality, fill_missing_data
)
from .backtest import Backtester
from .strategies import Strategy, MovingAverageCrossStrategy, MeanReversionStrategy, BreakoutStrategy
from .optimization import StrategyOptimizer

# Performance Metrics
from .metrics import (
    compute_hpr, geometric_mean, compute_ghpr, compute_weighted_ghpr,
    time_weighted_return, max_drawdown, romad, profit_factor, sharpe_ratio,
    calculate_performance_metrics, compute_lsm_metrics, compute_portfolio_lsm_metrics,
    simulate_equity_curve
)

# Position Sizing
from .position_sizing import (
    find_optimal_f, create_empirical_distribution, generate_scenario_combinations,
    compute_empirical_ghpr, simulate_aggregate_equity, compute_joint_hpr,
    kelly_fraction, confidence_weighted_f, vince_drawdown_risk
)

# Testing and Validation Framework
from .tester import (
    Tester, WalkForwardConfig, PositionSizingConfig, WindowType,
    WalkForwardResults, PermutationResults, WalkForwardPermutationResults,
    PositionSizingResults, MonkeyTestResults, ComprehensiveResults,
    monkey_test, multipletests, SimulationConfig,
    StatisticalResult, EnhancedStatisticalResult
)

# Module imports for easy access
from . import data_fetcher, preprocessing, strategies, optimization
from . import position_sizing, metrics, backtest, tester, simulation

__version__ = "0.3.1"
__author__ = "Trading Factory"

__all__ = [
    # Data and preprocessing
    "DataFetcher", "compute_log_returns", "align_signals_and_prices", 
    "validate_data_quality", "fill_missing_data", "OHLCData", "MultiMarketOHLC",
    "create_ohlc_data", "create_multi_market_ohlc",
    
    # Strategy framework
    "Strategy", "MovingAverageCrossStrategy", "MeanReversionStrategy", "BreakoutStrategy",
    
    # Core backtesting
    "Backtester", "calculate_performance_metrics", "compute_hpr",
    
    # Performance metrics
    "geometric_mean", "compute_ghpr", "compute_weighted_ghpr",
    "time_weighted_return", "max_drawdown", "romad", "profit_factor", "sharpe_ratio",
    "compute_lsm_metrics", "compute_portfolio_lsm_metrics", "simulate_equity_curve",
    
    # Position sizing 
    "find_optimal_f", "create_empirical_distribution", "generate_scenario_combinations",
    "compute_empirical_ghpr", "simulate_aggregate_equity", "compute_joint_hpr",
    "kelly_fraction", "confidence_weighted_f", "vince_drawdown_risk",
    
    # Optimization
    "StrategyOptimizer",
    
    # Testing and validation framework
    "Tester", "WalkForwardConfig", "PositionSizingConfig", "WindowType",
    "WalkForwardResults", "PermutationResults", "WalkForwardPermutationResults",
    "PositionSizingResults", "MonkeyTestResults", "ComprehensiveResults",
    "monkey_test", "multipletests", "SimulationConfig",
    "StatisticalResult", "EnhancedStatisticalResult"
] 