"""
Robustness Testing Module - Phase 5

Statistical validation framework for trading strategies with rigorous hypothesis testing.
Implements 5-layer validation system:
1. Bar permutation tests
2. Monkey testing (random strategy comparison)  
3. Walk-forward testing (with fixed/incremental windows)
4. Walk-forward permutation (OOS dataset permutation)
5. LSM Position Sizing (final validation on realized trade returns)
"""

from typing import Dict, Any, Optional, Callable, Union, Tuple, List
import warnings
from dataclasses import dataclass
from enum import Enum

import pandas as pd
import numpy as np
from scipy import stats

from .backtest import Backtester
from .optimization import StrategyOptimizer
from .metrics import calculate_performance_metrics, compute_hpr
from .preprocessing import compute_log_returns
from .position_sizing import find_optimal_f
from .simulation import (
    BenjaminiHochbergFDR,
    MonteCarloEngine,
    BootstrapEngine
)
from .simulation.statistical_tests import StatisticalTests


@dataclass
class SimulationConfig:
    """Centralized configuration for simulation module features."""
    # GPU acceleration
    use_gpu: bool = True
    gpu_threshold_permutations: int = 500
    gpu_threshold_data_size: int = 100
    
    # Statistical testing
    alpha: float = 0.05
    confidence_level: float = 0.95
    autocorr_threshold: float = 0.1
    
    # Bootstrap settings
    n_bootstrap: int = 5000
    bootstrap_method: str = 'auto'  # 'auto', 'simple', 'block', 'stationary'
    
    # Multiple testing
    multiple_testing_method: str = 'auto'  # 'auto', 'romano_wolf', 'westfall_young', 'fdr_bh'
    auto_method_threshold: int = 10  # Use Romano-Wolf for >=10 hypotheses
    
    # Advanced sampling for monkey test
    advanced_sampling: bool = True
    sampling_method: str = 'quasi_monte_carlo'  # 'uniform', 'quasi_monte_carlo', 'adaptive'
    
    # Effect size and power analysis
    min_effect_size: float = 0.2  # Cohen's d
    min_statistical_power: float = 0.8
    
    # Random state
    random_state: Optional[int] = None


# =============================================================================
# HELPER FUNCTIONS FOR CODE REUSE
# =============================================================================


def _calculate_random_strategy_performance(df: pd.DataFrame, random_signals: np.ndarray, metric: str) -> float:
    """
    Calculate performance for a random strategy.
    
    Args:
        df: OHLC DataFrame
        random_signals: Array of random signals
        metric: Performance metric to calculate
        
    Returns:
        Performance value for the random strategy
    """
    # Simple mock calculation - in practice this would use the same 
    # backtesting framework as the real strategy
    returns = df['Close'].pct_change().fillna(0)
    signals = pd.Series(random_signals, index=df.index)
    strategy_returns = returns * signals.shift(1).fillna(0)
    
    # Check if strategy generated any actual trades
    trading_signals = signals[signals != 0]
    if len(trading_signals) == 0:
        # For random strategies, this is expected sometimes, so we return 0
        # rather than throwing an error (unlike real strategies)
        return 0.0
    
    if metric == 'romad':
        cumulative = (1 + strategy_returns).cumprod()
        total_return = float(cumulative.iloc[-1] - 1)
        max_dd = float((cumulative / cumulative.cummax() - 1).min())
        return total_return / abs(max_dd) if max_dd != 0 else 0.0
    elif metric == 'sharpe':
        mean_ret = float(strategy_returns.mean())
        std_ret = float(strategy_returns.std())
        return mean_ret / std_ret if std_ret > 0 else 0.0
    else:  # total_return
        cumulative_product = (1 + strategy_returns).prod()
        # Ensure numeric conversion for type safety
        numeric_result = pd.to_numeric(cumulative_product, errors='coerce')
        return float(numeric_result - 1) if pd.notna(numeric_result) else 0.0


def _generate_advanced_random_signals(n_periods: int, method: str = 'quasi_monte_carlo', random_state: Optional[int] = None) -> np.ndarray:
    """
    Generate advanced random signals using simulation module capabilities.
    
    Args:
        n_periods: Number of periods to generate signals for
        method: Sampling method ('uniform', 'quasi_monte_carlo', 'adaptive')
        random_state: Random seed for reproducibility
        
    Returns:
        Array of random signals with improved statistical properties
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    if method == 'quasi_monte_carlo':
        # Use quasi-Monte Carlo for better space coverage
        try:
            from scipy.stats import qmc
            sampler = qmc.LatinHypercube(d=1)
            # Generate uniform samples and map to signal space
            uniform_samples = sampler.random(n_periods).flatten()
            # Map to signal probabilities with bias toward hold (0)
            signal_probs = np.array([0.2, 0.6, 0.2])  # [-1, 0, 1] probabilities
            cumulative_probs = np.cumsum(signal_probs)
            signals = np.searchsorted(cumulative_probs, uniform_samples) - 1
            return signals.astype(float)
        except ImportError:
            # Fallback to uniform if scipy.stats.qmc not available
            method = 'uniform'
    
    if method == 'adaptive':
        # Adaptive sampling based on market volatility proxy
        returns = np.random.normal(0, 0.02, n_periods)  # Mock returns
        volatility = np.abs(returns)
        # Higher volatility = more likely to trade
        trade_prob = np.clip(volatility * 10, 0.1, 0.8)
        signals = np.zeros(n_periods)
        for i in range(n_periods):
            if np.random.random() < trade_prob[i]:
                signals[i] = np.random.choice([-1, 1])
        return signals
    
    # Default uniform sampling
    signal_probs = np.random.dirichlet([1, 3, 1])  # Bias toward hold (0)
    return np.random.choice([-1, 0, 1], size=n_periods, p=signal_probs)


def _optimize_strategy_on_permuted_data(df: pd.DataFrame, strategy_class: type, param_grid: Dict[str, List], commission_type: str) -> float:
    """
    Optimize strategy parameters on a given dataset (original or permuted).
    
    Args:
        df: OHLC DataFrame
        strategy_class: Strategy class to optimize
        param_grid: Parameter grid for optimization
        commission_type: Commission type for backtesting
        
    Returns:
        Best metric value from optimization
    """
    try:
        backtester_phase2 = Backtester(
            dynamic_stepping=False,  # NO dynamic stepping in Phase 2
            commission_type=commission_type
        )
        
        # Run full parameter optimization on this dataset
        optimizer = StrategyOptimizer(strategy_class, df, backtester_phase2)
        optimization_result = optimizer.run_grid_search(param_grid, objective_metric='romad')
        
        if 'error' in optimization_result:
            return -np.inf  # Failed optimization
        
        return optimization_result['best_metric_value']
    except Exception:
        return -np.inf


def _calculate_monkey_strategy_performance(df: pd.DataFrame, best_in_sample_params: Dict[str, Any], strategy_class: type, commission_type: str) -> float:
    """
    Calculate performance for monkey test strategy comparison.
    
    Args:
        df: OHLC DataFrame
        best_in_sample_params: Optimized parameters from in-sample optimization
        strategy_class: Strategy class to test
        commission_type: Commission type for backtesting
        
    Returns:
        Performance metric value
    """
    try:
        backtester_monkey = Backtester(
            dynamic_stepping=False,
            commission_type=commission_type
        )
        strategy = strategy_class(best_in_sample_params)
        signals = strategy.generate_signals(df)
        
        # FIXED: Convert close prices to log returns for backtester
        log_returns = compute_log_returns(df['Close'])
        backtest_result = backtester_monkey.run_backtest(signals, log_returns)
        
        if 'trade_returns' in backtest_result and len(backtest_result['trade_returns']) > 0:
            return calculate_performance_metrics(np.array(backtest_result['trade_returns']), 'romad', 'log')
        else:
            warnings.warn("No trades generated in monkey test")
            return np.nan
    except Exception as e:
        warnings.warn(f"Monkey test strategy failed: {e}")
        return np.nan


class WindowType(Enum):
    """Window type for walk-forward testing"""
    FIXED = "fixed"        # Sliding window with fixed size
    INCREMENTAL = "incremental"  # Expanding window


@dataclass
class StatisticalResult:
    """Container for statistical test results"""
    test_statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    is_significant: bool
    n_samples: int
    method: str


@dataclass
class EnhancedStatisticalResult(StatisticalResult):
    """Enhanced statistical result with simulation module features"""
    statistical_power: float = 0.0
    sample_size_recommendation: int = 0
    bootstrap_confidence_interval: Optional[Tuple[float, float]] = None
    effect_size_confidence_interval: Optional[Tuple[float, float]] = None
    autocorrelation: float = 0.0
    computation_device: str = 'cpu'


def permute_bars(
    ohlc: Union[pd.DataFrame, List[pd.DataFrame]], 
    preserve_trend: bool = False,
    block_size: Optional[int] = None,
    start_index: int = 0,
    seed: Optional[int] = None
) -> Union[pd.DataFrame, List[pd.DataFrame]]:
    """
    Sophisticated bar permutation for hypothesis testing with multi-market support.
    
    This implementation properly handles:
    - Multiple markets simultaneously with correlation preservation
    - Full OHLC bar relationships using logarithmic space  
    - Separate permutation of gaps vs intrabar movements
    - Realistic price reconstruction maintaining OHLC consistency
    
    Args:
        ohlc: Single OHLC DataFrame or list of OHLC DataFrames for multiple markets
        preserve_trend: If True, use block bootstrap to preserve trends
        block_size: Block size for trend-preserving permutation (auto if None)
        start_index: Index to start permutation from (preserve earlier data)
        seed: Random seed for reproducibility
        
    Returns:
        Permuted OHLC data in same format as input
        
    Statistical Purpose:
        H₀: Strategy performance = random chance
        H₁: Strategy performance > random chance
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Handle single market input
    if isinstance(ohlc, pd.DataFrame):
        ohlc_list = [ohlc]
        single_market = True
    else:
        ohlc_list = ohlc
        single_market = False
        # Verify all markets have same index
        time_index = ohlc_list[0].index
        for mkt in ohlc_list:
            if not np.all(time_index == mkt.index):
                raise ValueError("All markets must have matching time indexes")
    
    n_markets = len(ohlc_list)
    time_index = ohlc_list[0].index
    n_bars = len(ohlc_list[0])
    
    # Validate start_index
    if start_index >= n_bars - 1:
        raise ValueError("start_index must be less than n_bars - 1")
    
    perm_index = start_index + 1
    perm_n = n_bars - perm_index
    
    if perm_n <= 0:
        raise ValueError("No bars available for permutation after start_index")
    
    # Initialize arrays for relative price movements
    start_bar = np.empty((n_markets, 4))
    relative_open = np.empty((n_markets, perm_n))
    relative_high = np.empty((n_markets, perm_n)) 
    relative_low = np.empty((n_markets, perm_n))
    relative_close = np.empty((n_markets, perm_n))
    
    # Process each market
    for mkt_i, market_data in enumerate(ohlc_list):
        # Use DataFetcher standard format: ['Open', 'High', 'Low', 'Close', 'Volume']
        required_cols = ['Open', 'High', 'Low', 'Close']
        
        # Validate required columns are present
        missing_cols = [col for col in required_cols if col not in market_data.columns]
        if missing_cols:
            raise ValueError(f"Market {mkt_i} missing required columns: {missing_cols}. Expected DataFetcher.columns format.")
        
        # Convert to log space for realistic price movements
        try:
            log_bars = np.log(market_data[required_cols].values)
        except Exception as e:
            raise ValueError(f"Failed to compute log prices for market {mkt_i}: {e}")
        
        # Store start bar (unchanged)
        start_bar[mkt_i] = log_bars[start_index]
        
        # Calculate relative movements
        # Gap: open relative to previous close
        r_o = log_bars[1:, 0] - log_bars[:-1, 3]  # open[i] - close[i-1]
        
        # Intrabar: high/low/close relative to open
        r_h = log_bars[:, 1] - log_bars[:, 0]  # high - open
        r_l = log_bars[:, 2] - log_bars[:, 0]  # low - open  
        r_c = log_bars[:, 3] - log_bars[:, 0]  # close - open
        
        # Store relative movements for permutation
        relative_open[mkt_i] = r_o[perm_index-1:]  # Gap movements
        relative_high[mkt_i] = r_h[perm_index:]    # Intrabar movements
        relative_low[mkt_i] = r_l[perm_index:]
        relative_close[mkt_i] = r_c[perm_index:]
    
    # Permutation strategy
    idx = np.arange(perm_n)
    
    if preserve_trend:
        # Block bootstrap to preserve local correlations
        if block_size is None:
            block_size = max(5, int(np.sqrt(perm_n)))
        
        # Create blocks for intrabar movements
        intrabar_blocks = []
        gap_blocks = []
        
        for i in range(0, perm_n, block_size):
            end_i = min(i + block_size, perm_n)
            intrabar_blocks.append(slice(i, end_i))
            gap_blocks.append(slice(i, end_i))
        
        # Shuffle blocks
        np.random.shuffle(intrabar_blocks)
        np.random.shuffle(gap_blocks)
        
        # Reconstruct permuted arrays
        perm_relative_high = np.zeros_like(relative_high)
        perm_relative_low = np.zeros_like(relative_low)  
        perm_relative_close = np.zeros_like(relative_close)
        perm_relative_open = np.zeros_like(relative_open)
        
        pos = 0
        for block in intrabar_blocks:
            block_size_actual = block.stop - block.start
            if pos + block_size_actual <= perm_n:
                perm_relative_high[:, pos:pos+block_size_actual] = relative_high[:, block]
                perm_relative_low[:, pos:pos+block_size_actual] = relative_low[:, block]
                perm_relative_close[:, pos:pos+block_size_actual] = relative_close[:, block]
                pos += block_size_actual
        
        pos = 0
        for block in gap_blocks:
            block_size_actual = block.stop - block.start
            if pos + block_size_actual <= perm_n:
                perm_relative_open[:, pos:pos+block_size_actual] = relative_open[:, block]
                pos += block_size_actual
        
        relative_high = perm_relative_high
        relative_low = perm_relative_low
        relative_close = perm_relative_close
        relative_open = perm_relative_open
        
    else:
        # Full shuffle - separate permutations for gaps vs intrabar movements
        perm1 = np.random.permutation(idx)
        relative_high = relative_high[:, perm1]
        relative_low = relative_low[:, perm1]
        relative_close = relative_close[:, perm1]
        
        perm2 = np.random.permutation(idx)
        relative_open = relative_open[:, perm2]
    
    # Reconstruct permuted OHLC data
    permuted_ohlc = []
    
    for mkt_i, market_data in enumerate(ohlc_list):
        perm_bars = np.zeros((n_bars, 4))
        
        # Use DataFetcher standard format: ['Open', 'High', 'Low', 'Close', 'Volume']
        required_cols = ['Open', 'High', 'Low', 'Close']
        
        # Copy original data before start_index (unchanged)
        original_log_bars = np.log(market_data[required_cols].values)
        perm_bars[:perm_index] = original_log_bars[:perm_index]
        
        # Reconstruct permuted bars
        for i in range(perm_index, n_bars):
            k = i - perm_index
            if k < len(relative_open[mkt_i]):
                # Open = previous close + gap
                perm_bars[i, 0] = perm_bars[i-1, 3] + relative_open[mkt_i][k]
                # High = open + relative high
                perm_bars[i, 1] = perm_bars[i, 0] + relative_high[mkt_i][k]
                # Low = open + relative low  
                perm_bars[i, 2] = perm_bars[i, 0] + relative_low[mkt_i][k]
                # Close = open + relative close
                perm_bars[i, 3] = perm_bars[i, 0] + relative_close[mkt_i][k]
        
        # Convert back from log space
        perm_bars = np.exp(perm_bars)
        
        # Create DataFrame with same structure as input (preserve original column names)
        perm_df = pd.DataFrame(
            perm_bars, 
            index=time_index, 
            columns=required_cols
        )
        
        permuted_ohlc.append(perm_df)
    
    # Return in same format as input
    if single_market:
        return permuted_ohlc[0] 
    else:
        return permuted_ohlc


def bar_permutation_test(
    strategy_func: Callable,
    data: pd.DataFrame,
    n_permutations: int = 1000,
    metric: str = 'romad',
    alpha: float = 0.05,
    preserve_trend: bool = False,
    random_state: Optional[int] = None,
    config: Optional[SimulationConfig] = None
) -> EnhancedStatisticalResult:
    """
    Statistical permutation test using sophisticated bar permutation.
    
    Uses the MonteCarloEngine from simulation module for advanced statistical analysis,
    GPU acceleration, and comprehensive statistical testing framework.
    
    H₀: Strategy performance ≤ random permuted bar performance
    H₁: Strategy performance > random permuted bar performance
    
    Args:
        strategy_func: Function that takes data and returns performance metric
        data: OHLCV DataFrame 
        n_permutations: Number of permutations for statistical test
        metric: Performance metric to test ('romad', 'sharpe', 'total_return')
        alpha: Significance level (default 0.05)
        preserve_trend: Use trend-preserving permutation
        random_state: Random seed for reproducibility
        config: SimulationConfig for enhanced settings
        
    Returns:
        EnhancedStatisticalResult with p-value, confidence intervals, effect size
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Use default config if not provided
    if config is None:
        config = SimulationConfig(random_state=random_state)
    
    # Use simulation module's MonteCarloEngine
    mc_engine = MonteCarloEngine(
        use_gpu=config.use_gpu,
        autocorr_threshold=config.autocorr_threshold,
        confidence_level=config.confidence_level,
        random_state=random_state
    )
    
    # Use MonteCarloEngine for sophisticated bar permutation
    mc_result = mc_engine.bar_permutation_test(
        strategy_func=strategy_func,
        ohlc_data=data,
        n_permutations=n_permutations,
        preserve_trend=preserve_trend,
        alpha=alpha
    )
    
    # Convert to EnhancedStatisticalResult with additional simulation features
    return EnhancedStatisticalResult(
        test_statistic=mc_result.statistic,
        p_value=mc_result.p_value,
        confidence_interval=mc_result.confidence_interval,
        effect_size=mc_result.effect_size,
        is_significant=mc_result.p_value < alpha,
        n_samples=mc_result.n_permutations,
        method=f"monte_carlo_{mc_result.method_used}",
        statistical_power=mc_result.statistical_power,
        sample_size_recommendation=0,  # Could be enhanced with power analysis
        bootstrap_confidence_interval=None,  # Could add bootstrap validation
        effect_size_confidence_interval=None,  # Could add effect size CI
        autocorrelation=mc_result.autocorrelation,
        computation_device=mc_result.computation_device
    )


def monkey_test(
    strategy_func: Callable,
    data: pd.DataFrame,
    n_random_strategies: int = 1000,
    metric: str = 'romad',
    alpha: float = 0.05,
    random_state: Optional[int] = None,
    config: Optional[SimulationConfig] = None
) -> Dict[str, Any]:
    """
    Enhanced monkey test using simulation module's advanced sampling.
    
    Compare strategy against random strategies using sophisticated sampling methods
    for better statistical coverage and more reliable inference.
    
    H₀: Strategy performance ≤ 95th percentile of random strategies
    H₁: Strategy performance > 95th percentile of random strategies
    
    Args:
        strategy_func: Function that takes data and returns performance metric
        data: OHLCV DataFrame
        n_random_strategies: Number of random strategies to generate
        metric: Performance metric to compare
        alpha: Significance level
        random_state: Random seed
        config: SimulationConfig for enhanced settings
        
    Returns:
        Dictionary with percentile rank, p-value, and enhanced distribution stats
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Use default config if not provided
    if config is None:
        config = SimulationConfig(random_state=random_state)
    
    # Calculate original strategy performance
    original_performance = strategy_func(data)
    
    # Generate random strategies using enhanced sampling
    random_results = []
    n_periods = len(data)
    
    # Initialize statistical tests for enhanced analysis
    stat_tests = StatisticalTests()
    
    print(f"   Generating {n_random_strategies} random strategies using {config.sampling_method}...")
    
    for i in range(n_random_strategies):
        if i > 0 and i % 200 == 0:
            print(f"   Progress: {i}/{n_random_strategies} random strategies completed")
        
        # Generate enhanced random signals
        if config.advanced_sampling:
            random_signals = _generate_advanced_random_signals(
                n_periods=n_periods,
                method=config.sampling_method,
                random_state=random_state + i if random_state else None
            )
        else:
            # Fallback to simple random signals
            signal_probs = np.random.dirichlet([1, 3, 1])  # Bias toward hold (0)
            random_signals = np.random.choice([-1, 0, 1], size=n_periods, p=signal_probs)
        
        # Create random strategy data
        random_data = data.copy()
        random_data['signals'] = random_signals
        
        try:
            # Use enhanced performance calculation
            perf = _calculate_random_strategy_performance(random_data, random_signals, metric)
            random_results.append(perf)
        except Exception as e:
            warnings.warn(f"Random strategy {i} failed: {e}")
            continue
    
    random_results = np.array(random_results)
    
    # Enhanced statistical analysis using simulation module
    percentile_rank = stats.percentileofscore(random_results, original_performance)
    
    # Statistical test with enhanced p-value calculation
    n_better = np.sum(random_results >= original_performance)
    p_value = (n_better + 1) / (len(random_results) + 1)  # Conservative p-value
    
    # Enhanced effect size calculation
    effect_size = stat_tests.cohens_d(
        np.array([original_performance]), 
        null_mean=float(np.mean(random_results))
    )
    
    # Power analysis for sample size adequacy
    power_result = stat_tests.estimate_power(effect_size, sample_size=len(random_results))
    
    # Bootstrap confidence interval for percentile rank (if enabled)
    bootstrap_ci = None
    if config.n_bootstrap > 0 and len(random_results) > 10:
        try:
            bootstrap_engine = BootstrapEngine()
            bootstrap_result = bootstrap_engine.bootstrap_ttest(
                returns=random_results,
                null_mean=float(np.mean(random_results)),
                n_bootstrap=min(config.n_bootstrap, 1000),  # Limit for monkey test
                method='simple'
            )
            bootstrap_ci = bootstrap_result.confidence_interval
        except Exception:
            bootstrap_ci = None
    
    return {
        'original_performance': original_performance,
        'percentile_rank': percentile_rank,
        'p_value': p_value,
        'is_significant': p_value < alpha,
        'effect_size': effect_size,
        'statistical_power': power_result['power'],
        'random_distribution': {
            'mean': np.mean(random_results),
            'std': np.std(random_results),
            'min': np.min(random_results),
            'max': np.max(random_results),
            'p5': np.percentile(random_results, 5),
            'p95': np.percentile(random_results, 95),
            'skewness': stats.skew(random_results),
            'kurtosis': stats.kurtosis(random_results)
        },
        'enhanced_analysis': {
            'sampling_method': config.sampling_method,
            'bootstrap_ci_percentile': bootstrap_ci,
            'sample_size_adequate': power_result['power'] >= config.min_statistical_power,
            'effect_size_adequate': abs(effect_size) >= config.min_effect_size
        },
        'n_random_strategies': len(random_results),
        'recommendation': 'PASS' if percentile_rank > 95 and power_result['power'] >= 0.8 else 'FAIL'
    }


def walk_forward_test(
    strategy_class: type,
    param_grid: Dict[str, List],
    data: pd.DataFrame,
    train_size: int = 150,  # Smaller training window for 500-day dataset
    step_size: int = 80,    # Larger steps for bigger OOS periods  
    window_type: WindowType = WindowType.FIXED,
    min_oos_size: int = 60,  # Much larger minimum OOS size
    metric: str = 'romad',
    alpha: float = 0.05,
    dynamic_stepping: bool = True,
    commission_type: str = 'percentage'
) -> Dict[str, Any]:
    """
    Walk-forward testing with flexible window types and enhanced backtesting.
    
    Two window options as requested:
    - FIXED: Sliding window with fixed train_size  
    - INCREMENTAL: Expanding window that grows with each step
    
    Args:
        strategy_class: Strategy class to test
        param_grid: Parameter grid for optimization
        data: OHLCV DataFrame
        train_size: Initial training window size
        step_size: Step size for moving forward
        window_type: FIXED (sliding) or INCREMENTAL (expanding)
        min_oos_size: Minimum out-of-sample size
        metric: Optimization and evaluation metric
        alpha: Significance level for statistical tests
        dynamic_stepping: Enable trade-based dynamic stepping for lookahead prevention
        commission_type: Commission type ('percentage' or 'fixed')
        
    Returns:
        Dictionary with OOS results and statistical analysis
    """
    # Initialize enhanced backtester
    backtester = Backtester(
        dynamic_stepping=dynamic_stepping,
        commission_type=commission_type
    )
    n_data = len(data)
    oos_results = []
    parameter_stability = []
    
    # Calculate walk-forward splits
    current_pos = train_size
    
    while current_pos + min_oos_size <= n_data:
        # Define training window
        if window_type == WindowType.FIXED:
            # Fixed size sliding window
            train_start = current_pos - train_size
            train_end = current_pos
        else:  # INCREMENTAL
            # Expanding window from beginning
            train_start = 0
            train_end = current_pos
        
        # Define OOS window
        oos_start = current_pos
        oos_end = min(current_pos + step_size, n_data)
        
        # Split data
        train_data = data.iloc[train_start:train_end].copy()
        oos_data = data.iloc[oos_start:oos_end].copy()
        
        # Optimize parameters on training data
        optimizer = StrategyOptimizer(strategy_class, train_data, backtester)
        optimization_result = optimizer.run_grid_search(param_grid, objective_metric='romad')
        
        if 'error' in optimization_result:
            raise RuntimeError(f"Optimization failed at position {current_pos}: {optimization_result['error']}")
        
        # Test optimized strategy on OOS data
        best_params = optimization_result['best_params']
        oos_strategy = strategy_class(best_params)
        oos_signals = oos_strategy.generate_signals(oos_data)
        
        # Run backtest on OOS data using log returns
        oos_log_returns = compute_log_returns(oos_data['Close'])
        oos_backtest = backtester.run_backtest(oos_signals, oos_log_returns)
        
        # Calculate OOS performance using metrics.py functions
        if 'trade_returns' in oos_backtest and len(oos_backtest['trade_returns']) > 0:
            trade_returns = np.array(oos_backtest['trade_returns'])
            oos_performance = calculate_performance_metrics(trade_returns, metric, 'log')
        else:
            warnings.warn(f"No trades generated in OOS period {len(oos_results) + 1} - strategy may not be viable for this period")
            oos_performance = np.nan  # Use NaN to indicate missing data
        
        # Store results
        oos_results.append({
            'period': len(oos_results) + 1,
            'train_start': train_start,
            'train_end': train_end,
            'oos_start': oos_start,
            'oos_end': oos_end,
            'train_size': train_end - train_start,
            'oos_size': oos_end - oos_start,
            'best_params': best_params,
            'oos_performance': oos_performance,
            'train_performance': optimization_result['best_metric_value']
        })
        
        parameter_stability.append(best_params)
        current_pos += step_size
    
    # Statistical analysis of OOS results
    oos_performances = [r['oos_performance'] for r in oos_results]
    
    # Filter out NaN values for statistical analysis
    valid_performances = [x for x in oos_performances if np.isfinite(x)]
    
    if len(valid_performances) > 1:
        # Consistency test: H₀: Mean OOS return ≤ 0
        consistency_test = stats.ttest_1samp(valid_performances, 0)
        
        # Stability test: Check variance stability over time
        mid_point = len(valid_performances) // 2
        early_results = valid_performances[:mid_point]
        late_results = valid_performances[mid_point:]
        
        if len(early_results) > 1 and len(late_results) > 1:
            stability_test = stats.levene(early_results, late_results)
        else:
            stability_test = None
        
        # Trend test: Check for trend in OOS performance over time
        periods = list(range(1, len(valid_performances) + 1))
        if len(periods) > 2:
            trend_test = stats.spearmanr(periods, valid_performances)
        else:
            trend_test = None
    else:
        consistency_test = None
        stability_test = None  
        trend_test = None
        if len(valid_performances) == 0:
            warnings.warn("No valid OOS performances - all periods had no trades")
    
    return {
        'oos_results': oos_results,
        'n_periods': len(oos_results),
        'window_type': window_type.value,
        'summary_stats': {
            'mean_oos_performance': np.mean(valid_performances) if valid_performances else np.nan,
            'std_oos_performance': np.std(valid_performances) if len(valid_performances) > 1 else np.nan,
            'min_oos_performance': np.min(valid_performances) if valid_performances else np.nan,
            'max_oos_performance': np.max(valid_performances) if valid_performances else np.nan,
            'positive_periods': sum(1 for x in valid_performances if x > 0),
            'total_periods': len(oos_results),
            'valid_periods': len(valid_performances),
            'nan_periods': len(oos_performances) - len(valid_performances)
        },
        'statistical_tests': {
            'consistency_test': {
                'statistic': getattr(consistency_test, 'statistic', None),
                'p_value': getattr(consistency_test, 'pvalue', None),
                'is_significant': getattr(consistency_test, 'pvalue', 1.0) < alpha,
                'interpretation': 'Mean OOS performance significantly > 0' if consistency_test and getattr(consistency_test, 'pvalue', 1.0) < alpha else 'No significant positive performance'
            } if consistency_test else None,
            'stability_test': {
                'statistic': getattr(stability_test, 'statistic', None),
                'p_value': getattr(stability_test, 'pvalue', None),
                'is_significant': getattr(stability_test, 'pvalue', 1.0) < alpha,
                'interpretation': 'Performance variance is stable over time' if stability_test and getattr(stability_test, 'pvalue', 1.0) >= alpha else 'Performance variance changes over time'
            } if stability_test else None,
            'trend_test': {
                'correlation': getattr(trend_test, 'statistic', None) if trend_test else None,
                'p_value': getattr(trend_test, 'pvalue', None),
                'is_significant': getattr(trend_test, 'pvalue', 1.0) < alpha,
                'interpretation': f"{'Positive' if trend_test and getattr(trend_test, 'statistic', 0) > 0 else 'Negative'} trend in performance over time" if trend_test and getattr(trend_test, 'pvalue', 1.0) < alpha else 'No significant trend'
            } if trend_test else None
        },
        'parameter_stability': parameter_stability,
        'recommendation': 'PASS' if consistency_test and getattr(consistency_test, 'pvalue', 1.0) < alpha else 'FAIL'
    }


def walk_forward_permutation(
    strategy_class: type,
    param_grid: Dict[str, List],
    data: pd.DataFrame,
    n_permutations: int = 100,
    preserve_trend: bool = False,
    random_state: Optional[int] = None,
    **walk_forward_kwargs
) -> Dict[str, Any]:
    """
    Walk-forward testing with OOS dataset permutation.
    
    For each OOS period, permute the OOS data and compare strategy performance
    against permuted performance to test robustness.
    
    Args:
        strategy_class: Strategy class to test
        param_grid: Parameter grid for optimization  
        data: OHLCV DataFrame
        n_permutations: Number of permutations per OOS period
        preserve_trend: Whether to preserve trends in permutation
        random_state: Random seed for reproducibility
        **walk_forward_kwargs: Arguments for walk_forward_test
        
    Returns:
        Dictionary with permutation test results
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Remove random_state from walk_forward_kwargs to avoid parameter conflicts
    walk_forward_kwargs.pop('random_state', None)
    
    # First, run normal walk-forward test
    original_wf_results = walk_forward_test(
        strategy_class, param_grid, data, **walk_forward_kwargs
    )
    
    # Extract OOS periods for permutation testing
    oos_results = original_wf_results['oos_results']
    backtester = Backtester()
    
    permutation_results = []
    
    for oos_period in oos_results:
        # Get the optimized parameters and OOS data for this period
        best_params = oos_period['best_params']
        oos_start = oos_period['oos_start']
        oos_end = oos_period['oos_end']
        
        oos_data = data.iloc[oos_start:oos_end].copy()
        original_oos_performance = oos_period['oos_performance']
        
        # Generate permuted OOS performances
        permuted_oos_performances = []
        
        for i in range(n_permutations):
            # Permute the OOS dataset bars
            try:
                # Use sophisticated bar permutation on full OHLC data
                permuted_oos_data = permute_bars(
                    oos_data,
                    preserve_trend=preserve_trend,
                    seed=random_state + i if random_state else i  # Fix: provide seed parameter
                )
                
                # Test strategy on permuted OOS data using same optimized parameters
                strategy = strategy_class(best_params)
                permuted_signals = strategy.generate_signals(permuted_oos_data)
                
                # Run backtest on permuted OOS data using log returns
                # Handle both DataFrame and List[DataFrame] returns from permute_bars
                if isinstance(permuted_oos_data, list):
                    permuted_df = permuted_oos_data[0]  # Take first DataFrame if list
                else:
                    permuted_df = permuted_oos_data
                
                permuted_log_returns = compute_log_returns(permuted_df['Close'])
                permuted_backtest = backtester.run_backtest(permuted_signals, permuted_log_returns)
                
                # Calculate performance using metrics.py functions
                if 'trade_returns' in permuted_backtest and len(permuted_backtest['trade_returns']) > 0:
                    metric = walk_forward_kwargs.get('metric', 'romad')
                    permuted_performance = calculate_performance_metrics(np.array(permuted_backtest['trade_returns']), metric, 'log')
                else:
                    # No trades in permutation - this is expected sometimes
                    permuted_performance = np.nan
                    
                permuted_oos_performances.append(permuted_performance)
                
            except Exception as e:
                warnings.warn(f"Permutation {i} failed for OOS period {oos_period['period']}: {e}")
                permuted_oos_performances.append(np.nan)  # Use NaN for failed permutations
                continue
        
        # Statistical analysis for this OOS period
        if permuted_oos_performances:
            permuted_array = np.array(permuted_oos_performances)
            n_better = np.sum(permuted_array >= original_oos_performance)
            p_value = (n_better + 1) / (len(permuted_array) + 1)
            
            permutation_results.append({
                'period': oos_period['period'],
                'original_oos_performance': original_oos_performance,
                'permuted_performances': permuted_oos_performances,
                'permuted_mean': np.mean(permuted_array),
                'permuted_std': np.std(permuted_array),
                'p_value': p_value,
                'is_significant': p_value < 0.05,
                'n_permutations': len(permuted_oos_performances)
            })
    
    # Aggregate statistics across all OOS periods
    all_p_values = [r['p_value'] for r in permutation_results]
    
    # Multiple testing correction
    if all_p_values:
        rejected, corrected_p_values, _, _ = multipletests(
            all_p_values, 
            alpha=0.05, 
            method='fdr_bh'  # Benjamini-Hochberg FDR
        )
        
        n_significant_periods = sum(rejected)
    else:
        corrected_p_values = []
        n_significant_periods = 0
    
    return {
        'original_walk_forward': original_wf_results,
        'permutation_results': permutation_results,
        'aggregate_analysis': {
            'n_oos_periods': len(permutation_results),
            'n_significant_periods': n_significant_periods,
            'proportion_significant': n_significant_periods / len(permutation_results) if permutation_results else 0,
            'mean_p_value': np.mean(all_p_values) if all_p_values else 1.0,
            'corrected_p_values': list(corrected_p_values) if hasattr(corrected_p_values, '__len__') else [],
            'family_wise_significant': n_significant_periods > 0,
        },
        'interpretation': {
            'robustness_level': 'HIGH' if n_significant_periods >= len(permutation_results) * 0.7 else 
                              'MEDIUM' if n_significant_periods >= len(permutation_results) * 0.3 else 'LOW',
            'recommendation': 'PASS' if n_significant_periods >= max(1, len(permutation_results) * 0.3) else 'FAIL',
            'explanation': f"Strategy shows significant outperformance vs permuted OOS data in {n_significant_periods}/{len(permutation_results)} periods"
        }
    }


def walk_forward_position_sizing(
    strategy_class: type,
    param_grid: Dict[str, List],
    data: pd.DataFrame,
    train_size: int = 150,
    step_size: int = 80,
    window_type: WindowType = WindowType.INCREMENTAL,
    min_trades_for_sizing: int = 30,
    n_clusters: int = 10,
    max_dd_threshold: float = 0.15,
    use_car: bool = True,
    car_confidence: float = 0.95,
    ruin_threshold: float = 0.5,
    f_bounds: Tuple[float, float] = (0.01, 1.0),
    commission_type: str = 'percentage',
    metric: str = 'romad',
    alpha: float = 0.05,
    min_oos_size: int = 60
) -> Dict[str, Any]:
    """
    Walk-forward testing with integrated position sizing as specialized wrapper.
    
    This function wraps the core walk_forward_test and adds:
    - Accumulation of log returns from in-sample periods
    - Position sizing calculation using only historical data
    - Dual performance tracking (sized vs unsized)
    - Position sizing benefit analysis
    
    Process for each OOS period:
    1. Run walk_forward_test to get base results
    2. Collect accumulated log returns from all previous in-sample periods
    3. Calculate optimal f using accumulated returns (never using OOS data)
    4. Apply optimal f to OOS trades and compare with f=1 (100% capital) performance
    5. Track both sized and unsized OOS performance
    
    Args:
        strategy_class: Strategy class to test
        param_grid: Parameter grid for optimization
        data: Historical OHLC data
        train_size: Initial training window size
        step_size: Step size for moving forward
        window_type: FIXED (sliding) or INCREMENTAL (expanding)
        min_trades_for_sizing: Minimum number of trades before applying position sizing
        n_clusters: K-means clusters for empirical distribution
        max_dd_threshold: Maximum drawdown threshold for risk constraint
        use_car: Use Vince CAR instead of MaxDD for risk assessment
        car_confidence: Confidence level for CAR calculation
        ruin_threshold: Ruin probability threshold
        f_bounds: (min_f, max_f) bounds for position sizes (max=1.0 means 100% capital)
        commission_type: Commission type ('percentage' or 'fixed')
        metric: Performance metric for evaluation
        alpha: Significance level for statistical tests
        min_oos_size: Minimum out-of-sample size
        
    Returns:
        Dictionary with walk-forward position sizing results including:
        - base_walk_forward_results: Original walk-forward test results
        - oos_results: Enhanced results with both sized and unsized performance
        - position_sizing_summary: Summary of position sizing effectiveness
    """
    print("=" * 60)
    print("WALK-FORWARD POSITION SIZING VALIDATION")
    print("=" * 60)
    
    # Step 1: Run base walk-forward test to get core results
    print("Step 1: Running base walk-forward test...")
    base_results = walk_forward_test(
        strategy_class=strategy_class,
        param_grid=param_grid,
        data=data,
        train_size=train_size,
        step_size=step_size,
        window_type=window_type,
        min_oos_size=min_oos_size,
        metric=metric,
        alpha=alpha,
        dynamic_stepping=True,
        commission_type=commission_type
    )
    
    # Step 2: Re-run optimization for each period to collect trade returns
    print("Step 2: Collecting in-sample trade returns for position sizing...")
    
    # Initialize backtester for in-sample trade collection (no dynamic stepping)
    backtester_insample = Backtester(
        dynamic_stepping=False,
        commission_type=commission_type
    )
    
    accumulated_log_returns = []
    enhanced_oos_results = []
    position_sizing_evolution = []
    
    n_data = len(data)
    current_pos = train_size
    period_idx = 0
    
    while current_pos + min_oos_size <= n_data and period_idx < len(base_results['oos_results']):
        base_period = base_results['oos_results'][period_idx]
        
        # Define training window (same logic as base walk_forward_test)
        if window_type == WindowType.FIXED:
            train_start = current_pos - train_size
            train_end = current_pos
        else:  # INCREMENTAL
            train_start = 0
            train_end = current_pos
        
        # Define OOS window
        oos_start = current_pos
        oos_end = min(current_pos + step_size, n_data)
        
        # Split data
        train_data = data.iloc[train_start:train_end].copy()
        oos_data = data.iloc[oos_start:oos_end].copy()
        
        # Get best parameters from base results
        best_params = base_period['best_params']
        
        # Collect in-sample trade returns for position sizing accumulation
        train_strategy = strategy_class(best_params)
        train_signals = train_strategy.generate_signals(train_data)
        train_log_returns = compute_log_returns(train_data['Close'])
        train_backtest = backtester_insample.run_backtest(train_signals, train_log_returns)
        
        # Accumulate trade returns (no future data leakage)
        if 'trade_returns' in train_backtest and len(train_backtest['trade_returns']) > 0:
            period_trades = np.array(train_backtest['trade_returns'])
            accumulated_log_returns.extend(period_trades)
        
        # Step 3: Calculate optimal f if we have enough accumulated trades
        optimal_f = 1.0  # Default to no position sizing
        position_sizing_success = False
        sizing_error = None
        
        if len(accumulated_log_returns) >= min_trades_for_sizing:
            try:
                print(f"   Period {period_idx + 1}: Calculating optimal f from {len(accumulated_log_returns)} accumulated trades...")
                
                # Convert to numpy array for position sizing
                log_returns_array = np.array(accumulated_log_returns)
                
                # Apply position sizing using accumulated data only
                sizing_result = find_optimal_f(
                    log_returns_matrix=log_returns_array.reshape(-1, 1),  # Single system
                    n_clusters=n_clusters,
                    max_dd_threshold=max_dd_threshold,
                    f_bounds=f_bounds,
                    use_car=use_car,
                    car_confidence=car_confidence,
                    ruin_threshold=ruin_threshold,
                    optimization_method='scipy'  # Single system, use scipy
                )
                
                if sizing_result.get('success', False) and sizing_result.get('constraint_satisfied', False):
                    optimal_f = sizing_result['optimal_f_vector'][0]
                    position_sizing_success = True
                    print(f"   Period {period_idx + 1}: Optimal f = {optimal_f:.4f}")
                else:
                    sizing_error = "Position sizing optimization failed or constraints not satisfied"
                    print(f"   Period {period_idx + 1}: Position sizing failed - using f=1.0")
                
            except Exception as e:
                sizing_error = str(e)
                print(f"   Period {period_idx + 1}: Position sizing error: {e}")
                optimal_f = 1.0
        else:
            print(f"   Period {period_idx + 1}: Only {len(accumulated_log_returns)} trades, need {min_trades_for_sizing} - using f=1.0")
        
        # Step 4: Calculate dual OOS performance (sized vs unsized)
        unsized_performance = base_period['oos_performance']  # From base results
        sized_performance = unsized_performance  # Default to same as unsized
        
        # Get OOS trade returns for position sizing application
        oos_strategy = strategy_class(best_params)
        oos_signals = oos_strategy.generate_signals(oos_data)
        oos_log_returns = compute_log_returns(oos_data['Close'])
        oos_backtest = Backtester(dynamic_stepping=True, commission_type=commission_type).run_backtest(oos_signals, oos_log_returns)
        
        if ('trade_returns' in oos_backtest and len(oos_backtest['trade_returns']) > 0 
            and position_sizing_success and optimal_f != 1.0):
            try:
                oos_trade_returns = np.array(oos_backtest['trade_returns'])
                
                # Apply position sizing to OOS returns
                largest_log_loss = float(-np.min(accumulated_log_returns)) if np.min(accumulated_log_returns) < 0 else 1.0
                
                # Calculate sized HPRs for OOS trades
                sized_hprs = compute_hpr(oos_trade_returns, optimal_f, largest_log_loss)
                
                # Convert HPRs back to log returns for metric calculation
                sized_log_returns = np.log(sized_hprs)
                sized_performance = calculate_performance_metrics(sized_log_returns, metric, 'log')
                
            except Exception as e:
                print(f"   Period {period_idx + 1}: Error applying position sizing to OOS: {e}")
                sized_performance = unsized_performance
        
        # Build enhanced period result
        enhanced_period = {
            # Base results from walk_forward_test
            'period': base_period['period'],
            'train_start': base_period['train_start'],
            'train_end': base_period['train_end'],
            'oos_start': base_period['oos_start'],
            'oos_end': base_period['oos_end'],
            'train_size': base_period['train_size'],
            'oos_size': base_period['oos_size'],
            'best_params': base_period['best_params'],
            'train_performance': base_period['train_performance'],
            
            # Position sizing specific results
            'accumulated_trades_count': len(accumulated_log_returns),
            'position_sizing_applied': position_sizing_success,
            'optimal_f': optimal_f,
            'sizing_error': sizing_error,
            
            # Dual performance tracking
            'unsized_performance': unsized_performance,  # Pure returns (f=1, 100% capital)
            'sized_performance': sized_performance,      # With position sizing applied
            'sizing_benefit': (sized_performance - unsized_performance 
                              if np.isfinite(sized_performance) and np.isfinite(unsized_performance) 
                              else np.nan)
        }
        
        enhanced_oos_results.append(enhanced_period)
        
        # Track position sizing evolution
        position_sizing_evolution.append({
            'period': period_idx + 1,
            'accumulated_trades': len(accumulated_log_returns),
            'optimal_f': optimal_f,
            'position_sizing_success': position_sizing_success,
            'sizing_error': sizing_error
        })
        
        current_pos += step_size
        period_idx += 1
    
    # Step 5: Calculate position sizing summary statistics
    print("Step 3: Calculating position sizing summary statistics...")
    
    valid_unsized = [r['unsized_performance'] for r in enhanced_oos_results if np.isfinite(r['unsized_performance'])]
    valid_sized = [r['sized_performance'] for r in enhanced_oos_results if np.isfinite(r['sized_performance'])]
    valid_benefits = [r['sizing_benefit'] for r in enhanced_oos_results if np.isfinite(r['sizing_benefit'])]
    
    periods_with_sizing = sum(1 for r in enhanced_oos_results if r['position_sizing_applied'])
    periods_improved = sum(1 for b in valid_benefits if b > 0)
    
    position_sizing_summary = {
        'total_periods': len(enhanced_oos_results),
        'periods_with_trades': len(valid_unsized),
        'periods_with_sizing': periods_with_sizing,
        'periods_improved_by_sizing': periods_improved,
        'sizing_success_rate': periods_with_sizing / len(enhanced_oos_results) if enhanced_oos_results else 0.0,
        'improvement_rate': periods_improved / len(valid_benefits) if valid_benefits else 0.0,
        
        'unsized_performance': {
            'mean': np.mean(valid_unsized) if valid_unsized else np.nan,
            'std': np.std(valid_unsized) if len(valid_unsized) > 1 else np.nan,
            'min': np.min(valid_unsized) if valid_unsized else np.nan,
            'max': np.max(valid_unsized) if valid_unsized else np.nan
        },
        
        'sized_performance': {
            'mean': np.mean(valid_sized) if valid_sized else np.nan,
            'std': np.std(valid_sized) if len(valid_sized) > 1 else np.nan,
            'min': np.min(valid_sized) if valid_sized else np.nan,
            'max': np.max(valid_sized) if valid_sized else np.nan
        },
        
        'sizing_benefits': {
            'mean': np.mean(valid_benefits) if valid_benefits else np.nan,
            'std': np.std(valid_benefits) if len(valid_benefits) > 1 else np.nan,
            'total_benefit': np.sum(valid_benefits) if valid_benefits else np.nan,
            'best_period': np.argmax(valid_benefits) + 1 if valid_benefits else None,
            'worst_period': np.argmin(valid_benefits) + 1 if valid_benefits else None
        },
        
        'optimal_f_statistics': {
            'mean': np.mean([r['optimal_f'] for r in enhanced_oos_results if r['position_sizing_applied']]) if periods_with_sizing > 0 else np.nan,
            'min': np.min([r['optimal_f'] for r in enhanced_oos_results if r['position_sizing_applied']]) if periods_with_sizing > 0 else np.nan,
            'max': np.max([r['optimal_f'] for r in enhanced_oos_results if r['position_sizing_applied']]) if periods_with_sizing > 0 else np.nan,
            'final_f': position_sizing_evolution[-1]['optimal_f'] if position_sizing_evolution else 1.0
        }
    }
    
    # Determine overall recommendation
    mean_benefit = position_sizing_summary['sizing_benefits']['mean']
    improvement_rate = position_sizing_summary['improvement_rate']
    
    if np.isfinite(mean_benefit) and mean_benefit > 0 and improvement_rate > 0.5:
        recommendation = 'PASS'
        recommendation_reason = f"Positive mean benefit ({mean_benefit:.4f}) with {improvement_rate:.1%} improvement rate"
    else:
        recommendation = 'FAIL'
        recommendation_reason = f"Poor sizing performance: mean benefit={mean_benefit:.4f}, improvement rate={improvement_rate:.1%}"
    
    print("=" * 60)
    print("WALK-FORWARD POSITION SIZING SUMMARY")
    print("=" * 60)
    print(f"Total periods tested: {position_sizing_summary['total_periods']}")
    print(f"Periods with position sizing: {periods_with_sizing}")
    print(f"Periods improved by sizing: {periods_improved}")
    print(f"Mean sizing benefit: {mean_benefit:.4f}")
    print(f"Total accumulated trades: {len(accumulated_log_returns)}")
    print(f"Final optimal f: {position_sizing_summary['optimal_f_statistics']['final_f']:.4f}")
    print(f"Recommendation: {recommendation}")
    print(f"Reason: {recommendation_reason}")
    
    return {
        'strategy_class': strategy_class.__name__,
        'param_grid': param_grid,
        'window_type': window_type.value,
        'min_trades_for_sizing': min_trades_for_sizing,
        'position_sizing_config': {
            'n_clusters': n_clusters,
            'max_dd_threshold': max_dd_threshold,
            'use_car': use_car,
            'car_confidence': car_confidence,
            'ruin_threshold': ruin_threshold,
            'f_bounds': f_bounds
        },
        
        # Core results
        'base_walk_forward_results': base_results,
        'oos_results': enhanced_oos_results,
        'position_sizing_evolution': position_sizing_evolution,
        'position_sizing_summary': position_sizing_summary,
        
        # Summary metrics
        'total_accumulated_trades': len(accumulated_log_returns),
        'final_optimal_f': position_sizing_summary['optimal_f_statistics']['final_f'],
        'recommendation': recommendation,
        'recommendation_reason': recommendation_reason
    }


def comprehensive_robustness_test(
    strategy_class: type,
    param_grid: Dict[str, List],
    data: pd.DataFrame,
    alpha: float = 0.05,
    n_permutations: int = 1000,
    n_monkey_strategies: int = 1000,
    apply_position_sizing: bool = True,
    random_state: Optional[int] = None,
    commission_type: str = 'percentage'
) -> Dict[str, Any]:
    """
    Run comprehensive 5-layer robustness testing for trading strategies.
    
    Validation Layers (UPDATED):
    1. In-Sample Optimization (find best parameters)
    2. In-Sample Permutation Test (test optimized strategy vs permuted data)
    3. Walk-Forward Testing (out-of-sample validation)
    4. Walk-Forward Permutation (OOS robustness)
    5. Walk-Forward Position Sizing (integrated position sizing validation)
    
    Args:
        strategy_class: Strategy class to test
        param_grid: Parameter grid for optimization
        data: Historical OHLC data
        alpha: Significance level for statistical tests
        n_permutations: Permutations for permutation tests
        n_monkey_strategies: Number of random strategies for monkey test (optional)
        apply_position_sizing: Whether to apply walk-forward position sizing as final validation
        random_state: Random seed for reproducibility
        commission_type: Commission type ('percentage' or 'fixed')
        
    Returns:
        Comprehensive results dictionary with all validation layers
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    results = {
        'strategy_class': strategy_class.__name__,
        'param_grid': param_grid,
        'alpha': alpha,
        'n_permutations': n_permutations,
        'n_monkey_strategies': n_monkey_strategies,
        'apply_position_sizing': apply_position_sizing,
        'commission_type': commission_type
    }
    
    best_in_sample_params = None
    
    # =========================================================================
    # LAYER 1: IN-SAMPLE OPTIMIZATION
    # =========================================================================
    print("Running Layer 1: In-Sample Optimization...")
    try:
        # Initialize backtester WITHOUT dynamic stepping (Phase 1 = in-sample)
        backtester_phase1 = Backtester(
            dynamic_stepping=False,  # NO dynamic stepping in Phase 1
            commission_type=commission_type
        )
        
        # Run parameter optimization using StrategyOptimizer
        optimizer = StrategyOptimizer(strategy_class, data, backtester_phase1)
        optimization_result = optimizer.run_grid_search(param_grid, objective_metric='romad')
        
        if 'error' in optimization_result:
            raise RuntimeError(f"In-sample optimization failed: {optimization_result['error']}")
        
        best_in_sample_params = optimization_result['best_params']
        best_in_sample_performance = optimization_result['best_metric_value']
        
        results['in_sample_optimization'] = {
            'best_params': best_in_sample_params,
            'best_performance': best_in_sample_performance,
            'optimization_success': True,
            'n_parameter_combinations': len(optimization_result.get('all_results', [])),
            'metric_used': 'romad'
        }
        layer_1_pass = True
        
    except Exception as e:
        print(f"Layer 1 failed: {e}")
        results['in_sample_optimization'] = {'error': str(e), 'optimization_success': False}
        layer_1_pass = False
        best_in_sample_params = {key: values[0] for key, values in param_grid.items()}  # Fallback
    
    # =========================================================================
    # LAYER 2: IN-SAMPLE PERMUTATION TEST
    # =========================================================================
    print("Running Layer 2: In-Sample Permutation Test...")
    try:
        if not best_in_sample_params:
            raise RuntimeError("Cannot run permutation test without optimized parameters from Layer 1")
        
        # Get the best performance from Layer 1 for comparison
        best_in_sample_performance = results['in_sample_optimization']['best_performance']
        
        # Run bar permutation test with re-optimization for each permutation
        print(f"   Re-optimizing parameters for {n_permutations} permuted datasets...")
        
        # Create a partial function with the required parameters
        def strategy_optimization_func(df):
            return _optimize_strategy_on_permuted_data(df, strategy_class, param_grid, commission_type)
        
        bar_perm_result = bar_permutation_test(
            strategy_optimization_func, data, n_permutations=n_permutations, 
            alpha=alpha, random_state=random_state
        )
        
        results['in_sample_permutation_test'] = bar_perm_result
        layer_2_pass = bar_perm_result.is_significant
        
        print(f"   Original best performance: {best_in_sample_performance:.4f}")
        print(f"   Permutation test p-value: {bar_perm_result.p_value:.4f}")
        print(f"   Effect size (Cohen's d): {bar_perm_result.effect_size:.4f}")
        
    except Exception as e:
        print(f"Layer 2 failed: {e}")
        results['in_sample_permutation_test'] = {'error': str(e)}
        layer_2_pass = False
    
    # =========================================================================
    # LAYER 3: WALK-FORWARD TESTING
    # =========================================================================
    print("Running Layer 3: Walk-Forward Testing...")
    try:
        # NOW we enable dynamic stepping for out-of-sample testing
        wf_result = walk_forward_test(
            strategy_class, param_grid, data, alpha=alpha,
            dynamic_stepping=True,  # Enable for OOS testing
            commission_type=commission_type
            # Use default larger OOS sizes: train_size=150, step_size=80, min_oos_size=60
        )
        results['walk_forward_test'] = wf_result
        
        # Check if walk-forward test passed
        consistency_test = wf_result.get('statistical_tests', {}).get('consistency_test', {})
        layer_3_pass = consistency_test.get('is_significant', False) if consistency_test else False
        
    except Exception as e:
        print(f"Layer 3 failed: {e}")
        results['walk_forward_test'] = {'error': str(e)}
        layer_3_pass = False
    
    # =========================================================================
    # LAYER 4: WALK-FORWARD PERMUTATION TEST
    # =========================================================================
    print("Running Layer 4: Walk-Forward Permutation Test...")
    try:
        wf_perm_result = walk_forward_permutation(
            strategy_class, param_grid, data, 
            n_permutations=min(n_permutations, 100),  # Reduced for performance
            alpha=alpha, random_state=random_state,
            dynamic_stepping=True,  # Enable for OOS testing
            commission_type=commission_type
        )
        results['walk_forward_permutation_test'] = wf_perm_result
        
        # Check if walk-forward permutation test passed
        aggregate_analysis = wf_perm_result.get('aggregate_analysis', {})
        layer_4_pass = aggregate_analysis.get('family_wise_significant', False)
        
    except Exception as e:
        print(f"Layer 4 failed: {e}")
        results['walk_forward_permutation_test'] = {'error': str(e)}
        layer_4_pass = False
    
    # =========================================================================
    # LAYER 5: WALK-FORWARD POSITION SIZING (FINAL VALIDATION)
    # =========================================================================
    layer_5_pass = False
    if apply_position_sizing:
        print("Running Layer 5: Walk-Forward Position Sizing Validation...")
        try:
            wf_position_sizing_result = walk_forward_position_sizing(
                strategy_class=strategy_class,
                param_grid=param_grid,
                data=data,
                train_size=150,
                step_size=80,
                window_type=WindowType.INCREMENTAL,
                min_trades_for_sizing=30,
                n_clusters=10,
                max_dd_threshold=0.15,
                use_car=True,
                commission_type=commission_type
            )
            results['walk_forward_position_sizing'] = wf_position_sizing_result
            
            # Check if position sizing validation passed
            layer_5_pass = wf_position_sizing_result.get('recommendation') == 'PASS'
            
            print(f"   Position sizing periods: {wf_position_sizing_result['summary_stats']['periods_with_sizing']}")
            print(f"   Mean sizing benefit: {wf_position_sizing_result['summary_stats']['sizing_benefits']['mean']:.4f}")
            print(f"   Final optimal f: {wf_position_sizing_result['final_optimal_f']:.3f}")
            
        except Exception as e:
            print(f"Layer 5 failed: {e}")
            results['walk_forward_position_sizing'] = {'error': str(e)}
            layer_5_pass = False
    else:
        results['walk_forward_position_sizing'] = {'skipped': True}
    
    # =========================================================================
    # OPTIONAL: MONKEY TEST (ADDITIONAL VALIDATION)
    # =========================================================================
    monkey_test_pass = False
    if n_monkey_strategies > 0:
        print("Running Optional: Monkey Test...")
        try:
            # Create a partial function with the required parameters
            def monkey_strategy_func(df):
                return _calculate_monkey_strategy_performance(df, best_in_sample_params, strategy_class, commission_type)
            
            monkey_result = monkey_test(
                monkey_strategy_func, data, n_random_strategies=n_monkey_strategies,
                alpha=alpha, random_state=random_state
            )
            results['monkey_test'] = monkey_result
            monkey_test_pass = monkey_result.get('percentile_rank', 0) > 95  # Top 5%
            
        except Exception as e:
            print(f"Optional monkey test failed: {e}")
            results['monkey_test'] = {'error': str(e)}
    
    # =========================================================================
    # CALCULATE OVERALL ASSESSMENT
    # =========================================================================
    layers_passed = sum([layer_1_pass, layer_2_pass, layer_3_pass, layer_4_pass, layer_5_pass])
    total_layers = 5 if apply_position_sizing else 4
    
    # Enhanced rating system
    if layers_passed == total_layers:
        robustness_rating = "EXCELLENT"
    elif layers_passed >= total_layers - 1:
        robustness_rating = "GOOD"
    elif layers_passed >= total_layers // 2:
        robustness_rating = "FAIR"
    elif layers_passed > 0:
        robustness_rating = "POOR"
    else:
        robustness_rating = "FAILED"
    
    results.update({
        'layers_passed': layers_passed,
        'total_layers': total_layers,
        'robustness_rating': robustness_rating,
        'layer_1_in_sample_optimization': 'PASS' if layer_1_pass else 'FAIL',
        'layer_2_in_sample_permutation': 'PASS' if layer_2_pass else 'FAIL',
        'layer_3_walk_forward': 'PASS' if layer_3_pass else 'FAIL',
        'layer_4_walk_forward_permutation': 'PASS' if layer_4_pass else 'FAIL',
        'layer_5_walk_forward_position_sizing': 'PASS' if layer_5_pass else 'FAIL' if apply_position_sizing else 'SKIPPED',
        'optional_monkey_test': 'PASS' if monkey_test_pass else 'FAIL' if n_monkey_strategies > 0 else 'SKIPPED',
        'deployment_ready': layers_passed >= (total_layers - 1),  # Allow 1 failure
        'optimization_performed': layer_1_pass,
        'best_parameters_used': best_in_sample_params
    })
    
    return results


def multipletests(pvals, alpha=0.05, method='fdr_bh', is_sorted=False, returnsorted=False):
    """
    Multiple testing correction using advanced simulation module procedures.
    
    Enhanced with Romano-Wolf step-down and Benjamini-Hochberg FDR procedures
    from the simulation module for superior statistical power and FWER control.
    
    Args:
        pvals: Array of p-values
        alpha: Family-wise error rate
        method: Correction method ('fdr_bh', 'romano_wolf', 'auto')
        is_sorted: Whether p-values are already sorted
        returnsorted: Whether to return sorted results
        
    Returns:
        rejected: Boolean array indicating which hypotheses to reject
        corrected_pvals: Corrected p-values
        alpha_sidak: Sidak correction (compatibility)
        alpha_bonf: Bonferroni correction (compatibility)
    """
    pvals = np.array(pvals)
    m = len(pvals)
    
    # Use simulation module's advanced multiple testing
    if method == 'romano_wolf' or (method == 'auto' and m >= 10):
        # Use Romano-Wolf for better power with larger hypothesis families
        # Note: This requires bootstrap distributions, so we fall back to FDR for now
        # In real usage, bootstrap distributions would be provided
        warnings.warn("Romano-Wolf requires bootstrap distributions, falling back to FDR")
        method = 'fdr_bh'
    
    if method == 'fdr_bh' or method == 'auto':
        # Use enhanced Benjamini-Hochberg from simulation module
        fdr_procedure = BenjaminiHochbergFDR(alpha=alpha)
        result = fdr_procedure.fdr_procedure(pvals)
        rejected = np.zeros(m, dtype=bool)
        rejected[result.rejected_hypotheses] = True
        corrected_pvals = result.adjusted_p_values
        
    else:
        # Fallback to simple Bonferroni
        corrected_pvals = np.minimum(pvals * m, 1.0)
        rejected = corrected_pvals <= alpha
    
    # Handle sorting for compatibility
    if returnsorted and not is_sorted:
        sort_indices = np.argsort(pvals)
        return (rejected[sort_indices], corrected_pvals[sort_indices], 
                alpha, alpha / m)  # alpha_sidak, alpha_bonf for compatibility
    
    return rejected, corrected_pvals, alpha, alpha / m


# =============================================================================
# MAIN TEST CLASSES AND FUNCTIONS  
# ============================================================================= 