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
    OHLCData, MultiMarketOHLC, create_ohlc_data, create_multi_market_ohlc,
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
    confidence_weighted_f,
    vince_drawdown_risk,
)

# Import all modules for easy access
from . import data_fetcher
from . import preprocessing
from . import strategies
from . import optimization
from . import position_sizing
from . import metrics
from . import backtest
from . import tests
from . import walk_forward
from . import simulation

# Import key classes and functions
from .data_fetcher import DataFetcher
from .preprocessing import compute_log_returns, align_signals_and_prices, validate_data_quality
from .strategies import Strategy, MovingAverageCrossStrategy, BreakoutStrategy, MeanReversionStrategy
from .optimization import StrategyOptimizer
from .position_sizing import find_optimal_f, create_empirical_distribution
from .metrics import (
    compute_hpr, geometric_mean, compute_ghpr, time_weighted_return,
    max_drawdown, romad, profit_factor, sharpe_ratio, compute_lsm_metrics,
    simulate_equity_curve, compute_portfolio_lsm_metrics
)
from .backtest import Backtester

# Import all optimization functions  
from .optimization import StrategyOptimizer

# Import position sizing functions
from .position_sizing import find_optimal_f, create_empirical_distribution

# Import all testing and validation functions (Phase 5)
from .tests import (
    bar_permutation_test, monkey_test,
    walk_forward_test, walk_forward_permutation, walk_forward_position_sizing,
    comprehensive_robustness_test, WindowType,
    EnhancedStatisticalResult, StatisticalResult,
    SimulationConfig, multipletests
)

from .walk_forward import (
    WalkForwardTester,
    WalkForwardConfig,
    PositionSizingConfig,
    WalkForwardResults,
    PermutationResults,
    WalkForwardPermutationResults,
    PositionSizingResults,
    MonkeyTestResults,
    ComprehensiveResults
)

# Core data types (NEW - Enhanced log space architecture)
from .preprocessing import (
    OHLCData, MultiMarketOHLC, create_ohlc_data, create_multi_market_ohlc,
    compute_log_returns, align_signals_and_prices, validate_data_quality, fill_missing_data
)

# Data fetching (ENHANCED with OHLCData support)
from .data_fetcher import DataFetcher

# Backtesting (Enhanced with dynamic stepping and commissions)
from .backtest import Backtester

# Strategy framework (ENHANCED for log space)
from .strategies import Strategy, MovingAverageCrossStrategy, BreakoutStrategy, MeanReversionStrategy

# Optimization
from .optimization import StrategyOptimizer

# Metrics and position sizing (Comprehensive LSM)
from .metrics import (
    geometric_mean, compute_hpr, compute_ghpr, compute_weighted_ghpr,
    time_weighted_return, max_drawdown, romad, profit_factor, sharpe_ratio,
    calculate_performance_metrics,
    compute_lsm_metrics, compute_portfolio_lsm_metrics, simulate_equity_curve
)

from .position_sizing import (
    find_optimal_f, create_empirical_distribution, generate_scenario_combinations,
    compute_empirical_ghpr, simulate_aggregate_equity, compute_joint_hpr,
    vince_drawdown_risk
)

__version__ = "0.3.1"
__author__ = "Trading Factory"

__all__ = [
    # Enhanced data types
    "OHLCData", "MultiMarketOHLC", "create_ohlc_data", "create_multi_market_ohlc",
    
    # Data handling
    "DataFetcher", "compute_log_returns", "align_signals_and_prices", 
    "validate_data_quality", "fill_missing_data",
    
    # Backtesting
    "Backtester",
    
    # Strategies (Enhanced for log space)
    "Strategy", "MovingAverageCrossStrategy", "BreakoutStrategy", "MeanReversionStrategy",
    
    # Optimization
    "StrategyOptimizer",
    
    # Metrics
    "geometric_mean", "compute_hpr", "compute_ghpr", "compute_weighted_ghpr",
    "time_weighted_return", "max_drawdown", "romad", "profit_factor", "sharpe_ratio",
    "calculate_performance_metrics", "compute_lsm_metrics", "compute_portfolio_lsm_metrics", 
    "simulate_equity_curve",
    
    # Position Sizing
    "find_optimal_f", "create_empirical_distribution", "generate_scenario_combinations",
    "compute_empirical_ghpr", "simulate_aggregate_equity", "compute_joint_hpr",
    "vince_drawdown_risk",
    
    # Testing and Validation (Enhanced framework)
    "bar_permutation_test", "monkey_test",
    "walk_forward_test", "walk_forward_permutation", "walk_forward_position_sizing",
    "comprehensive_robustness_test", "WindowType", "StatisticalResult",
    
    # Walk-forward framework (Enhanced OOP)
    "WalkForwardTester", "WalkForwardConfig", "PositionSizingConfig", 
    "ComprehensiveResults"
] 