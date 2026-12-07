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
- Walk-forward testing with position sizing integration
- Enhanced permutation testing (bar and block permutation)
- Comprehensive validation with automated assessment
- Configuration-driven testing pipeline

Phase 6: Advanced Statistical Simulation ✅
- Bootstrap engine with autocorrelation detection and GPU acceleration
- Romano-Wolf FWER control and Benjamini-Hochberg FDR procedures
- Westfall-Young studentized maxT over the shared-index bootstrap null
- Bayesian multiple testing with prior incorporation
- Adaptive FDR procedures and hypothesis family management
- Statistical power analysis and confidence interval methods

Phase 7.1: Core STATN Implementation ✅
- Enhanced STATN (Stationarity Analysis) for regime detection
- Multi-indicator analysis: trend, volatility, momentum, mean-reversion
- Binary state classification with quantile thresholds
- Regime change detection and persistence distribution analysis
- Integration with existing OHLC data pipeline

Current Status: Phase 7.1 Complete
Next: Phase 7.2 (Statistical Validation), Phase 7.3 (Seasonality Analysis)
"""

# Core Infrastructure
from src import preprocessing
from src.core.data_fetcher import DataFetcher
from src.preprocessing import (
    OHLCData,
    MultiMarketOHLC,
    create_ohlc_data,
    create_multi_market_ohlc,
    compute_log_returns,
    align_signals_and_prices,
    validate_data_quality,
    fill_missing_data,
)
from src.core.backtest import Backtester
from src.core.strategies import Strategy, MovingAverageCrossStrategy, MeanReversionStrategy, BreakoutStrategy
from src.core.optimization import StrategyOptimizer

# Performance Metrics
from src.core.metrics import (
    compute_hpr,
    geometric_mean,
    compute_ghpr,
    compute_weighted_ghpr,
    time_weighted_return,
    max_drawdown,
    romad,
    profit_factor,
    sharpe_ratio,
    calculate_performance_metrics,
    compute_lsm_metrics,
    compute_portfolio_lsm_metrics,
    simulate_equity_curve,
)

# Position Sizing
from src.core.position_sizing import (
    find_optimal_f,
    create_empirical_distribution,
    generate_scenario_combinations,
    compute_empirical_ghpr,
    simulate_aggregate_equity,
    compute_joint_hpr,
    kelly_fraction,
    confidence_weighted_f,
    quantile_order_statistic_ci,
    vince_drawdown_risk,
)

# Testing and Validation Framework
from src.core.tester import (
    TesterCore,
    WalkForwardConfig,
    PositionSizingConfig,
    WindowType,
    WalkForwardResults,
    PermutationResults,
    WalkForwardPermutationResults,
    PositionSizingResults,
    MonkeyTestResults,
    ComprehensiveResults,
    monkey_test,
    multipletests,
    SimulationConfig,
    StatisticalTestResult,
    MetricType,
)

# Module imports for easy access
from src.core import data_fetcher, strategies, optimization
from src.core import position_sizing, metrics, backtest, tester

__version__ = "0.3.1"
__author__ = "Trading Factory"

__all__ = [
    # Data and preprocessing
    "DataFetcher",
    "compute_log_returns",
    "align_signals_and_prices",
    "validate_data_quality",
    "fill_missing_data",
    "OHLCData",
    "MultiMarketOHLC",
    "create_ohlc_data",
    "create_multi_market_ohlc",
    # Strategy framework
    "Strategy",
    "MovingAverageCrossStrategy",
    "MeanReversionStrategy",
    "BreakoutStrategy",
    # Core backtesting
    "Backtester",
    "calculate_performance_metrics",
    "compute_hpr",
    # Performance metrics
    "geometric_mean",
    "compute_ghpr",
    "compute_weighted_ghpr",
    "time_weighted_return",
    "max_drawdown",
    "romad",
    "profit_factor",
    "sharpe_ratio",
    "compute_lsm_metrics",
    "compute_portfolio_lsm_metrics",
    "simulate_equity_curve",
    # Position sizing
    "find_optimal_f",
    "create_empirical_distribution",
    "generate_scenario_combinations",
    "compute_empirical_ghpr",
    "simulate_aggregate_equity",
    "compute_joint_hpr",
    "kelly_fraction",
    "confidence_weighted_f",
    "quantile_order_statistic_ci",
    "vince_drawdown_risk",
    # Optimization
    "StrategyOptimizer",
    # Testing and validation framework
    "TesterCore",
    "WalkForwardConfig",
    "PositionSizingConfig",
    "WindowType",
    "WalkForwardResults",
    "PermutationResults",
    "WalkForwardPermutationResults",
    "PositionSizingResults",
    "MonkeyTestResults",
    "ComprehensiveResults",
    "monkey_test",
    "multipletests",
    "SimulationConfig",
    "StatisticalResult",
    "EnhancedStatisticalResult",
    "MetricType",
]
