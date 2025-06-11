"""
Robustness Testing Module - Phase 5

Statistical validation framework for trading strategies with rigorous hypothesis testing.
Implements 4-layer validation system:
1. Bar permutation tests
2. Monkey testing (random strategy comparison)  
3. Walk-forward testing (with fixed/incremental windows)
4. Walk-forward permutation (OOS dataset permutation)
"""

from typing import Dict, Any, Optional, Callable, Union, Tuple, List
import pandas as pd
import numpy as np
from scipy import stats

import warnings
from dataclasses import dataclass
from enum import Enum

# Import our modules
from .strategies import Strategy
from .backtest import Backtester
from .optimization import StrategyOptimizer
from .metrics import compute_lsm_metrics


# =============================================================================
# HELPER FUNCTIONS FOR CODE REUSE
# =============================================================================

def _calculate_performance_metrics(
    backtest_result: Dict[str, Any], 
    metric: str = 'romad',
    starting_capital: float = 10000,
    f_value: float = 0.25
) -> float:
    """
    Extract P&L array from backtest and calculate performance metrics.
    
    Args:
        backtest_result: Dictionary from backtester with 'pl_array' key
        metric: Performance metric to calculate ('romad', 'sharpe', etc.)
        starting_capital: Starting capital for equity curve
        f_value: Position sizing fraction for LSM metrics
        
    Returns:
        Performance metric value
        
    Raises:
        ValueError: If backtest has no valid trades
    """
    if 'pl_array' not in backtest_result or len(backtest_result['pl_array']) == 0:
        raise ValueError("Backtest result contains no valid trades")
    
    pl_array = np.array(backtest_result['pl_array'])
    equity_curve = np.cumsum(pl_array) + starting_capital
    
    metrics = compute_lsm_metrics(pl_array, equity_curve, f=f_value)
    return metrics.get(metric, 0)


def _extract_close_price(data: Union[pd.DataFrame, List[pd.DataFrame]]) -> pd.Series:
    """
    Extract close price series using DataFetcher's standard format.
    Assumes standard column format: ['Open', 'High', 'Low', 'Close', 'Volume']
    
    Args:
        data: OHLC DataFrame or list of DataFrames (uses first if list)
        
    Returns:
        Close price series
        
    Raises:
        ValueError: If Close column cannot be found
    """
    if isinstance(data, list):
        df = data[0]
    else:
        df = data
    
    if 'Close' not in df.columns:
        raise ValueError("Expected 'Close' column not found - data should follow DataFetcher.columns format")
    
    return df['Close']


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
    random_state: Optional[int] = None
) -> StatisticalResult:
    """
    Statistical permutation test using sophisticated bar permutation.
    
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
        
    Returns:
        StatisticalResult with p-value, confidence intervals, effect size
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Calculate original strategy performance - CRITICAL: Must succeed
    try:
        original_performance = strategy_func(data)
        if not np.isfinite(original_performance):
            raise ValueError("Original strategy performance is not finite")
    except Exception as e:
        raise RuntimeError(f"CRITICAL: Failed to calculate original strategy performance: {e}") from e
    
    # Generate permutation distribution
    permuted_results = []
    failed_permutations = 0
    
    for i in range(n_permutations):
        try:
            # Use sophisticated bar permutation
            permuted_data = permute_bars(
                data,
                preserve_trend=preserve_trend,
                seed=random_state + i if random_state else None
            )
            
            # Calculate performance on permuted data
            perf = strategy_func(permuted_data)
            
            # Handle non-finite results
            if np.isfinite(perf):
                permuted_results.append(perf)
            else:
                permuted_results.append(0.0)
                failed_permutations += 1
                
        except Exception as e:
            # Individual permutation failures are acceptable, but track them
            permuted_results.append(0.0)
            failed_permutations += 1
            if i < 10:  # Only warn for first few failures
                warnings.warn(f"Permutation {i} failed: {e}")
            continue
    
    # CRITICAL: Must have valid permutation results
    if not permuted_results:
        raise RuntimeError("CRITICAL: No valid permutation results generated - all permutations failed")
    
    # Warn if too many permutations failed
    if failed_permutations > n_permutations * 0.5:
        warnings.warn(f"High permutation failure rate: {failed_permutations}/{n_permutations} failed")
    
    permuted_results = np.array(permuted_results)
    
    # Calculate statistics
    n_better = np.sum(permuted_results >= original_performance)
    p_value = float((n_better + 1) / (len(permuted_results) + 1))  # Conservative p-value
    
    # Effect size (Cohen's d) - handle edge cases
    permuted_std = np.std(permuted_results)
    if permuted_std > 0:
        effect_size = float((original_performance - np.mean(permuted_results)) / permuted_std)
    else:
        effect_size = 0.0
    
    # Confidence interval for original performance (bootstrap)
    ci_lower = float(np.percentile(permuted_results, 2.5))
    ci_upper = float(np.percentile(permuted_results, 97.5))
    
    return StatisticalResult(
        test_statistic=original_performance,
        p_value=p_value,
        confidence_interval=(ci_lower, ci_upper),
        effect_size=effect_size,
        is_significant=bool(p_value < alpha),
        n_samples=len(permuted_results),
        method=f"bar_permutation_{'trend_preserving' if preserve_trend else 'full_shuffle'}"
    )


def monkey_test(
    strategy_func: Callable,
    data: pd.DataFrame,
    n_random_strategies: int = 1000,
    metric: str = 'romad',
    alpha: float = 0.05,
    random_state: Optional[int] = None
) -> Dict[str, Any]:
    """
    Compare strategy against completely random strategies.
    
    H₀: Strategy performance ≤ 95th percentile of random strategies
    H₁: Strategy performance > 95th percentile of random strategies
    
    Args:
        strategy_func: Function that takes data and returns performance metric
        data: OHLCV DataFrame
        n_random_strategies: Number of random strategies to generate
        metric: Performance metric to compare
        alpha: Significance level
        random_state: Random seed
        
    Returns:
        Dictionary with percentile rank, p-value, and distribution stats
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Calculate original strategy performance
    original_performance = strategy_func(data)
    
    # Generate random strategies
    random_results = []
    n_periods = len(data)
    
    for i in range(n_random_strategies):
        # Generate random signals: -1, 0, 1 with different probabilities
        signal_probs = np.random.dirichlet([1, 3, 1])  # Bias toward hold (0)
        random_signals = np.random.choice(
            [-1, 0, 1], 
            size=n_periods, 
            p=signal_probs
        )
        
        # Create random strategy data
        random_data = data.copy()
        random_data['signals'] = random_signals
        
        try:
            # Use a generic performance calculation for random signals
            def random_strategy_func(df):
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
                    total_return = cumulative.iloc[-1] - 1
                    max_dd = (cumulative / cumulative.cummax() - 1).min()
                    return total_return / abs(max_dd) if max_dd != 0 else 0
                elif metric == 'sharpe':
                    return strategy_returns.mean() / strategy_returns.std() if strategy_returns.std() > 0 else 0
                else:  # total_return
                    return (1 + strategy_returns).prod() - 1
            
            perf = random_strategy_func(random_data)
            random_results.append(perf)
        except Exception as e:
            warnings.warn(f"Random strategy {i} failed: {e}")
            continue
    
    random_results = np.array(random_results)
    
    # Calculate percentile rank
    percentile_rank = stats.percentileofscore(random_results, original_performance)
    
    # Statistical test
    n_better = np.sum(random_results >= original_performance)
    p_value = (n_better + 1) / (len(random_results) + 1)
    
    return {
        'original_performance': original_performance,
        'percentile_rank': percentile_rank,
        'p_value': p_value,
        'is_significant': p_value < alpha,
        'random_distribution': {
            'mean': np.mean(random_results),
            'std': np.std(random_results),
            'min': np.min(random_results),
            'max': np.max(random_results),
            'p5': np.percentile(random_results, 5),
            'p95': np.percentile(random_results, 95)
        },
        'n_random_strategies': len(random_results),
        'recommendation': 'PASS' if percentile_rank > 95 else 'FAIL'
    }


def walk_forward_test(
    strategy_class: type,
    param_grid: Dict[str, List],
    data: pd.DataFrame,
    train_size: int = 252,
    step_size: int = 63,
    window_type: WindowType = WindowType.FIXED,
    min_oos_size: int = 30,
    metric: str = 'romad',
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Walk-forward testing with flexible window types.
    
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
        
    Returns:
        Dictionary with OOS results and statistical analysis
    """
    backtester = Backtester()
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
        train_results = optimizer.run_grid_search(param_grid, metric)
        
        if 'error' in train_results:
            # CRITICAL: If all optimizations fail, this should be an error
            raise RuntimeError(f"CRITICAL: Optimization failed at position {current_pos}: {train_results['error']}")
        
        # Test optimized strategy on OOS data
        best_params = train_results['best_params']
        oos_strategy = strategy_class(best_params)
        oos_signals = oos_strategy.generate_signals(oos_data)
        
        # Backtest on OOS data
        if len(oos_signals[oos_signals != 0]) > 0:  # Ensure we have signals
            oos_backtest = backtester.run_backtest(
                oos_signals, 
                oos_data['Close']
            )
            
            # Calculate OOS performance metrics
            if 'pl_array' in oos_backtest and len(oos_backtest['pl_array']) > 0:
                oos_performance = _calculate_performance_metrics(oos_backtest, metric)
            else:
                # CRITICAL: Backtest succeeded but no trades were generated
                raise RuntimeError(f"CRITICAL: Strategy generated signals but no trades were executed in OOS period {current_pos}")
        else:
            # CRITICAL: Strategy failed to generate any trading signals
            raise RuntimeError(f"CRITICAL: Strategy generated no trading signals in OOS period {current_pos} (dates: {oos_data.index[0]} to {oos_data.index[-1]})")
        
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
            'train_performance': train_results['best_metric_value']
        })
        
        parameter_stability.append(best_params)
        current_pos += step_size
    
    # Statistical analysis of OOS results
    oos_performances = [r['oos_performance'] for r in oos_results]
    
    # Clean the performance data before statistical analysis
    cleaned_performances = []
    for perf in oos_performances:
        if np.isfinite(perf):
            cleaned_performances.append(perf)
        else:
            cleaned_performances.append(0.0)  # Replace inf/nan with 0
    
    oos_performances = cleaned_performances
    
    if len(oos_performances) > 1:
        # Check if we have enough variance for statistical tests
        performance_array = np.array(oos_performances)
        performance_std = np.std(performance_array)
        performance_range = np.max(performance_array) - np.min(performance_array)
        
        # Only run statistical tests if we have meaningful variance
        if performance_std > 1e-10 and performance_range > 1e-10:
            # Consistency test: H₀: Mean OOS return ≤ 0
            try:
                consistency_test = stats.ttest_1samp(oos_performances, 0)
            except Exception:
                consistency_test = None
            
            # Stability test: Check variance stability over time
            # Split OOS results in half and compare variances
            mid_point = len(oos_performances) // 2
            early_results = oos_performances[:mid_point]
            late_results = oos_performances[mid_point:]
            
            if len(early_results) > 1 and len(late_results) > 1:
                early_std = np.std(early_results)
                late_std = np.std(late_results)
                
                # Only run Levene test if both groups have variance
                if early_std > 1e-10 and late_std > 1e-10:
                    try:
                        stability_test = stats.levene(early_results, late_results)
                    except Exception:
                        stability_test = None
                else:
                    stability_test = None
            else:
                stability_test = None
            
            # Trend test: Check for trend in OOS performance over time
            periods = list(range(1, len(oos_performances) + 1))
            if len(periods) > 2:
                try:
                    trend_test = stats.spearmanr(periods, oos_performances)
                except Exception:
                    trend_test = None
            else:
                trend_test = None
        else:
            # Not enough variance for meaningful statistical tests
            consistency_test = None
            stability_test = None  
            trend_test = None
    else:
        consistency_test = None
        stability_test = None  
        trend_test = None
    
    return {
        'oos_results': oos_results,
        'n_periods': len(oos_results),
        'window_type': window_type.value,
        'summary_stats': {
            'mean_oos_performance': np.mean(oos_performances) if oos_performances else 0,
            'std_oos_performance': np.std(oos_performances) if len(oos_performances) > 1 else 0,
            'min_oos_performance': np.min(oos_performances) if oos_performances else 0,
            'max_oos_performance': np.max(oos_performances) if oos_performances else 0,
            'positive_periods': sum(1 for x in oos_performances if x > 0),
            'total_periods': len(oos_performances)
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
    **walk_forward_kwargs
) -> Dict[str, Any]:
    """
    Walk-forward testing with OOS dataset permutation.
    
    CORRECTED APPROACH per user feedback:
    - Permutation is applied to the OOS dataset, not training data
    - For each OOS period, we permute the OOS bars and test strategy performance
    - Compare real OOS performance vs permuted OOS performance
    
    Args:
        strategy_class: Strategy class to test
        param_grid: Parameter grid for optimization
        data: OHLCV DataFrame
        n_permutations: Number of OOS permutations per period
        preserve_trend: Use trend-preserving permutation on OOS data
        **walk_forward_kwargs: Arguments for walk_forward_test
        
    Returns:
        Dictionary with original and permuted OOS results
    """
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
                    seed=i  # Use different seed for each permutation
                )
                
                # Test strategy on permuted OOS data using same optimized parameters
                strategy = strategy_class(best_params)
                permuted_signals = strategy.generate_signals(permuted_oos_data)
                
                if len(permuted_signals[permuted_signals != 0]) > 0:
                    # Handle the close price column access robustly
                    close_prices = _extract_close_price(permuted_oos_data)
                    
                    permuted_backtest = backtester.run_backtest(
                        permuted_signals,
                        close_prices
                    )
                    
                    if 'pl_array' in permuted_backtest and len(permuted_backtest['pl_array']) > 0:
                        metric = walk_forward_kwargs.get('metric', 'romad')
                        permuted_performance = _calculate_performance_metrics(permuted_backtest, metric)
                    else:
                        # CRITICAL: Backtest succeeded but no trades on permuted data
                        raise RuntimeError(f"CRITICAL: Strategy generated signals but no trades on permuted OOS data in period {oos_period['period']}, permutation {i}")
                else:
                    # CRITICAL: Strategy failed to generate signals on permuted data  
                    raise RuntimeError(f"CRITICAL: Strategy generated no signals on permuted OOS data in period {oos_period['period']}, permutation {i}")
                    
                permuted_oos_performances.append(permuted_performance)
                
            except Exception as e:
                warnings.warn(f"Permutation {i} failed for OOS period {oos_period['period']}: {e}")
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


def comprehensive_robustness_test(
    strategy_class: type,
    param_grid: Dict[str, List],
    data: pd.DataFrame,
    alpha: float = 0.05,
    n_permutations: int = 1000,
    n_monkey_strategies: int = 1000,
    random_state: Optional[int] = None
) -> Dict[str, Any]:
    """
    Run all 4 layers of robustness testing.
    
    Complete statistical validation pipeline:
    1. Bar permutation test
    2. Monkey test
    3. Walk-forward test  
    4. Walk-forward permutation test
    
    Args:
        strategy_class: Strategy class to validate
        param_grid: Parameter grid for optimization
        data: OHLCV DataFrame
        alpha: Significance level for all tests
        n_permutations: Permutations for permutation tests
        n_monkey_strategies: Random strategies for monkey test
        random_state: Random seed for reproducibility
        
    Returns:
        Comprehensive results dictionary with recommendations
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    results = {
        'strategy_class': strategy_class.__name__,
        'data_period': f"{data.index[0].date()} to {data.index[-1].date()}",
        'n_data_points': len(data),
        'alpha': alpha
    }
    
    # Helper function to create strategy performance function
    def create_strategy_performance_function(params):
        def strategy_func(df):
            strategy = strategy_class(params)
            signals = strategy.generate_signals(df)
            backtester = Backtester()
            close_prices = _extract_close_price(df)
            backtest = backtester.run_backtest(signals, close_prices)
            
            if 'pl_array' in backtest and len(backtest['pl_array']) > 0:
                return _calculate_performance_metrics(backtest, 'romad')
            return 0
        return strategy_func
    
    # Layer 1: Bar Permutation Test
    print("Running Layer 1: Bar Permutation Test...")
    
    # Use first parameter combination for permutation test
    first_params = {key: values[0] for key, values in param_grid.items()}
    strategy_func = create_strategy_performance_function(first_params)
    
    bar_perm_result = bar_permutation_test(
        strategy_func, data, n_permutations, 'romad', alpha, random_state=random_state
    )
    results['bar_permutation_test'] = bar_perm_result
    
    # Layer 2: Monkey Test
    print("Running Layer 2: Monkey Test...")
    monkey_result = monkey_test(
        strategy_func, data, n_monkey_strategies, 'romad', alpha, random_state=random_state
    )
    results['monkey_test'] = monkey_result
    
    # Layer 3: Walk-Forward Test
    print("Running Layer 3: Walk-Forward Test...")
    wf_result = walk_forward_test(
        strategy_class, param_grid, data, metric='romad', alpha=alpha
    )
    results['walk_forward_test'] = wf_result
    
    # Layer 4: Walk-Forward Permutation Test
    print("Running Layer 4: Walk-Forward Permutation Test...")
    wf_perm_result = walk_forward_permutation(
        strategy_class, param_grid, data, 
        n_permutations=min(100, n_permutations//10),  # Fewer permutations due to computational cost
        metric='romad', alpha=alpha
    )
    results['walk_forward_permutation_test'] = wf_perm_result
    
    # Overall Assessment
    layer_1_pass = bar_perm_result.is_significant
    layer_2_pass = monkey_result['recommendation'] == 'PASS'
    layer_3_pass = wf_result['recommendation'] == 'PASS'  
    layer_4_pass = wf_perm_result['interpretation']['recommendation'] == 'PASS'
    
    layers_passed = sum([layer_1_pass, layer_2_pass, layer_3_pass, layer_4_pass])
    
    results['overall_assessment'] = {
        'layers_passed': layers_passed,
        'total_layers': 4,
        'pass_rate': layers_passed / 4,
        'individual_results': {
            'layer_1_bar_permutation': 'PASS' if layer_1_pass else 'FAIL',
            'layer_2_monkey_test': 'PASS' if layer_2_pass else 'FAIL', 
            'layer_3_walk_forward': 'PASS' if layer_3_pass else 'FAIL',
            'layer_4_wf_permutation': 'PASS' if layer_4_pass else 'FAIL'
        },
        'robustness_rating': (
            'EXCELLENT' if layers_passed == 4 else
            'GOOD' if layers_passed == 3 else  
            'FAIR' if layers_passed == 2 else
            'POOR' if layers_passed == 1 else
            'FAILED'
        ),
        'final_recommendation': 'DEPLOY' if layers_passed >= 3 else 'REJECT',
        'confidence_level': 'HIGH' if layers_passed == 4 else 'MEDIUM' if layers_passed >= 2 else 'LOW'
    }
    
    return results 


def multipletests(pvals, alpha=0.05, method='fdr_bh', is_sorted=False, returnsorted=False):
    """
    Multiple testing correction using Benjamini-Hochberg FDR procedure.
    
    Args:
        pvals: Array of p-values
        alpha: Family-wise error rate
        method: Correction method ('fdr_bh' for Benjamini-Hochberg)
        is_sorted: Whether p-values are already sorted
        returnsorted: Whether to return sorted results
        
    Returns:
        rejected: Boolean array indicating which hypotheses to reject
        corrected_pvals: Corrected p-values
        alpha_sidak: Sidak correction (not used)
        alpha_bonf: Bonferroni correction (not used)
    """
    pvals = np.array(pvals)
    m = len(pvals)
    
    if method == 'fdr_bh':
        # Benjamini-Hochberg FDR procedure
        if not is_sorted:
            sorted_indices = np.argsort(pvals)
            sorted_pvals = pvals[sorted_indices]
        else:
            sorted_pvals = pvals
            sorted_indices = np.arange(m)
        
        # BH critical values: p_i <= (i/m) * alpha
        critical_values = np.arange(1, m + 1) / m * alpha
        rejected_sorted = sorted_pvals <= critical_values
        
        # Find largest i where p_i <= (i/m) * alpha
        if np.any(rejected_sorted):
            max_rejected_idx = np.max(np.where(rejected_sorted)[0])
            rejected_sorted[max_rejected_idx + 1:] = False
        
        # Restore original order
        if not is_sorted:
            rejected = np.zeros(m, dtype=bool)
            rejected[sorted_indices] = rejected_sorted
        else:
            rejected = rejected_sorted
            
        # Corrected p-values (step-up method)
        corrected_pvals = np.minimum(sorted_pvals * m / np.arange(1, m + 1), 1.0)
        corrected_pvals = np.minimum.accumulate(corrected_pvals[::-1])[::-1]
        
        if not is_sorted:
            corrected_restore = np.zeros(m)
            corrected_restore[sorted_indices] = corrected_pvals
            corrected_pvals = corrected_restore
    else:
        # Simple Bonferroni for other methods
        corrected_pvals = np.minimum(pvals * m, 1.0)
        rejected = corrected_pvals <= alpha
    
    return rejected, corrected_pvals, alpha, alpha 


# =============================================================================
# MAIN TEST CLASSES AND FUNCTIONS  
# ============================================================================= 