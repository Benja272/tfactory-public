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
from .metrics import compute_lsm_metrics, calculate_performance_metrics


# =============================================================================
# HELPER FUNCTIONS FOR CODE REUSE
# =============================================================================

def _extract_close_price(data: Union[pd.DataFrame, List[pd.DataFrame]]) -> pd.Series:
    """
    Extract close price series and convert to log returns for backtesting.
    
    Args:
        data: OHLC DataFrame or list of DataFrames (uses first if list)
        
    Returns:
        Log returns series calculated from close prices
        
    Raises:
        ValueError: If Close column cannot be found
    """
    if isinstance(data, list):
        df = data[0]
    else:
        df = data
    
    if 'Close' not in df.columns:
        raise ValueError("Expected 'Close' column not found - data should follow DataFetcher.columns format")
    
    # Convert close prices to log returns for backtesting
    from .preprocessing import compute_log_returns
    close_prices = df['Close']
    log_returns = compute_log_returns(close_prices)
    
    return log_returns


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
    
    print(f"   Running {n_permutations} permutations with full optimization...")
    
    for i in range(n_permutations):
        if i > 0 and i % 100 == 0:
            print(f"   Progress: {i}/{n_permutations} permutations completed")
            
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
    train_size: int = 150,  # Smaller training window for 500-day dataset
    step_size: int = 80,    # Larger steps for bigger OOS periods  
    window_type: WindowType = WindowType.FIXED,
    min_oos_size: int = 60,  # Much larger minimum OOS size
    metric: str = 'romad',
    alpha: float = 0.05,
    dynamic_stepping: bool = True,
    lookahead_period: int = 1,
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
        dynamic_stepping: Enable dynamic stepping for lookahead prevention
        lookahead_period: Lookahead period for dynamic stepping
        commission_type: Commission type ('percentage' or 'fixed')
        
    Returns:
        Dictionary with OOS results and statistical analysis
    """
    # Initialize enhanced backtester
    backtester = Backtester(
        dynamic_stepping=dynamic_stepping,
        lookahead_period=lookahead_period,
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
        from .preprocessing import compute_log_returns
        oos_log_returns = compute_log_returns(oos_data['Close'])
        oos_backtest = backtester.run_backtest(oos_signals, oos_log_returns)
        
        # Calculate OOS performance using metrics.py functions
        if 'trade_returns' in oos_backtest and len(oos_backtest['trade_returns']) > 0:
            trade_returns = np.array(oos_backtest['trade_returns'])
            oos_performance = calculate_performance_metrics(trade_returns, metric, 'log')
        else:
            import warnings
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
            import warnings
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
                    seed=i  # Use different seed for each permutation
                )
                
                # Test strategy on permuted OOS data using same optimized parameters
                strategy = strategy_class(best_params)
                permuted_signals = strategy.generate_signals(permuted_oos_data)
                
                # Run backtest on permuted OOS data using log returns
                from .preprocessing import compute_log_returns
                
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


def lsm_validation_test(
    realized_trade_returns: np.ndarray,
    n_clusters: int = 10,
    max_dd_threshold: float = 0.15,
    use_car: bool = True,
    car_confidence: float = 0.95,
    ruin_threshold: float = 0.5,
    f_bounds: Tuple[float, float] = (0.01, 0.5),
    position_size_per_trade: float = 1000.0  # Add position size parameter
) -> Dict[str, Any]:
    """
    Phase 5: LSM Position Sizing Validation
    
    Final validation phase that applies Leverage Space Model sizing to realized trade returns
    from phases 1-4. Uses empirical distribution modeling with K-means clustering.
    
    Args:
        realized_trade_returns: Array of realized trade returns (log returns) including all costs from phases 1-4
        n_clusters: Number of K-means clusters for empirical distribution
        max_dd_threshold: Maximum drawdown threshold for risk constraint
        use_car: Use Vince CAR instead of MaxDD for risk assessment
        car_confidence: Confidence level for CAR calculation
        ruin_threshold: Ruin probability threshold
        f_bounds: Bounds for position sizing optimization
        position_size_per_trade: Position size in dollars used for each trade
        
    Returns:
        Dictionary with LSM validation results and optimal position sizing
    """
    try:
        from .position_sizing import find_optimal_f
        from .metrics import compute_lsm_metrics, simulate_equity_curve
        
        # Convert log returns to actual P&L values in dollars
        # For small returns: P&L ≈ log_return × position_size
        # For larger returns: P&L = position_size × (exp(log_return) - 1)
        pl_values = position_size_per_trade * (np.exp(realized_trade_returns) - 1)
        
        print(f"Debug conversion - Log returns range: [{np.min(realized_trade_returns):.6f}, {np.max(realized_trade_returns):.6f}]")
        print(f"Debug conversion - P&L values range: [${np.min(pl_values):.2f}, ${np.max(pl_values):.2f}]")
        print(f"Debug conversion - Position size per trade: ${position_size_per_trade:.2f}")
        
        # Reshape for position sizing if single system
        if pl_values.ndim == 1:
            pl_matrix = pl_values.reshape(-1, 1)
        else:
            pl_matrix = pl_values
        
        # Apply LSM position sizing optimization
        lsm_result = find_optimal_f(
            pl_matrix=pl_matrix,
            n_clusters=n_clusters,
            max_dd_threshold=max_dd_threshold,
            f_bounds=f_bounds,
            use_car=use_car,
            car_confidence=car_confidence,
            ruin_threshold=ruin_threshold,
            optimization_method='genetic' if pl_matrix.shape[1] > 1 else 'scipy'
        )
        
        # Extract results
        success = lsm_result.get('success', False)
        optimal_f = lsm_result.get('optimal_f_vector', [0.0])[0] if success else 0.0
        optimal_ghpr = lsm_result.get('optimal_ghpr', 0.0)
        constraint_satisfied = lsm_result.get('constraint_satisfied', False)
        
        # Generate final metrics if optimization succeeded
        final_metrics = {}
        if success and optimal_f > 0:
            trade_pl = pl_matrix[:, 0]  # Single system P&L in dollars
            biggest_loss = -np.min(trade_pl[trade_pl < 0]) if np.any(trade_pl < 0) else 1.0
            
            # Simulate equity curve with optimal f
            equity_curve = simulate_equity_curve(trade_pl, optimal_f, biggest_loss)
            final_metrics = compute_lsm_metrics(trade_pl, equity_curve, optimal_f, biggest_loss)
        
        # Determine if LSM validation passes
        lsm_pass = (
            success and 
            constraint_satisfied and 
            optimal_f > 0.01 and  # Minimum viable position size
            optimal_ghpr > 1.0    # Positive expected geometric return
        )
        
        return {
            'lsm_optimization_success': success,
            'optimal_f': optimal_f,
            'optimal_ghpr': optimal_ghpr,
            'constraint_satisfied': constraint_satisfied,
            'final_metrics': final_metrics,
            'lsm_pass': lsm_pass,
            'n_clusters_used': n_clusters,
            'risk_threshold': max_dd_threshold,
            'use_car': use_car,
            'position_size_used': position_size_per_trade,
            'pl_values_range': f"[${np.min(pl_values):.2f}, ${np.max(pl_values):.2f}]",
            'full_lsm_result': lsm_result
        }
        
    except ImportError as e:
        return {
            'lsm_optimization_success': False,
            'error': f"LSM dependencies not available: {e}",
            'lsm_pass': False
        }
    except Exception as e:
        return {
            'lsm_optimization_success': False,
            'error': f"LSM validation failed: {e}",
            'lsm_pass': False
        }


def comprehensive_robustness_test(
    strategy_class: type,
    param_grid: Dict[str, List],
    data: pd.DataFrame,
    alpha: float = 0.05,
    n_permutations: int = 1000,
    n_monkey_strategies: int = 1000,
    apply_lsm: bool = True,
    random_state: Optional[int] = None,
    dynamic_stepping: bool = True,
    lookahead_period: int = 1,
    commission_type: str = 'percentage'
) -> Dict[str, Any]:
    """
    Run comprehensive 5-layer robustness testing for trading strategies.
    
    Validation Layers (CORRECTED):
    1. In-Sample Optimization (find best parameters)
    2. In-Sample Permutation Test (test optimized strategy vs permuted data)
    3. Walk-Forward Testing (out-of-sample validation)
    4. Walk-Forward Permutation (OOS robustness)
    5. LSM Position Sizing (final validation)
    
    Args:
        strategy_class: Strategy class to test
        param_grid: Parameter grid for optimization
        data: Historical OHLC data
        alpha: Significance level for statistical tests
        n_permutations: Permutations for permutation tests
        n_monkey_strategies: Number of random strategies for monkey test (optional)
        apply_lsm: Whether to apply LSM position sizing as final validation
        random_state: Random seed for reproducibility
        dynamic_stepping: Enable dynamic stepping in walk-forward phases ONLY
        lookahead_period: Lookahead period for dynamic stepping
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
        'apply_lsm': apply_lsm,
        'dynamic_stepping': dynamic_stepping,
        'lookahead_period': lookahead_period,
        'commission_type': commission_type
    }
    
    # Import backtesting components
    from .backtest import Backtester
    from .optimization import StrategyOptimizer
    
    # DEDICATED CLEAN RUN: Get clean trade returns for LSM validation
    # This prevents corruption from permutation/monkey tests
    realized_trade_returns = None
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
        
        # Collect clean trade returns for LSM validation
        if apply_lsm:
            best_strategy = strategy_class(best_in_sample_params)
            signals = best_strategy.generate_signals(data)
            
            # FIXED: Convert close prices to log returns for backtester
            from .preprocessing import compute_log_returns
            log_returns = compute_log_returns(data['Close'])
            clean_backtest_result = backtester_phase1.run_backtest(signals, log_returns)
            
            if 'trade_returns' in clean_backtest_result and len(clean_backtest_result['trade_returns']) > 0:
                clean_trade_returns = clean_backtest_result['trade_returns']
                
                if np.all(np.isfinite(clean_trade_returns)):
                    realized_trade_returns = clean_trade_returns
                    print(f"   Clean trade returns collected: {len(realized_trade_returns)} trades")
                    print(f"   Trade returns range: [{np.min(realized_trade_returns):.6f}, {np.max(realized_trade_returns):.6f}]")
                else:
                    raise ValueError("Trade returns contain non-finite values")
            else:
                import warnings
                warnings.warn("No trade returns generated - strategy may not be viable")
                realized_trade_returns = None
        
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
        
        # Create a function that optimizes parameters for each dataset (original or permuted)
        def optimize_strategy_on_data(df):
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
        
        # Run bar permutation test with re-optimization for each permutation
        print(f"   Re-optimizing parameters for {n_permutations} permuted datasets...")
        bar_perm_result = bar_permutation_test(
            optimize_strategy_on_data, data, n_permutations=n_permutations, 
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
            dynamic_stepping=dynamic_stepping,  # Enable for OOS testing
            lookahead_period=lookahead_period,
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
            dynamic_stepping=dynamic_stepping,  # Enable for OOS testing
            lookahead_period=lookahead_period,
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
    # LAYER 5: LSM POSITION SIZING (FINAL VALIDATION)
    # =========================================================================
    layer_5_pass = False
    if apply_lsm and realized_trade_returns is not None and len(realized_trade_returns) > 0:
        print("Running Layer 5: LSM Position Sizing Validation...")
        try:
            # Use the same backtester configuration as Phase 1 for position size calculation
            backtester_lsm = Backtester(
                dynamic_stepping=False,
                commission_type=commission_type
            )
            position_size_per_trade = backtester_lsm.initial_capital * backtester_lsm.estimated_trade_size_pct
            
            lsm_result = lsm_validation_test(
                realized_trade_returns=realized_trade_returns,
                n_clusters=10,
                max_dd_threshold=0.15,
                use_car=True,
                car_confidence=0.95,
                position_size_per_trade=position_size_per_trade
            )
            results['lsm_validation_test'] = lsm_result
            layer_5_pass = lsm_result.get('lsm_pass', False)
            
        except Exception as e:
            print(f"Layer 5 failed: {e}")
            results['lsm_validation_test'] = {'error': str(e)}
            layer_5_pass = False
    elif apply_lsm:
        results['lsm_validation_test'] = {'error': 'No clean trade returns available for LSM validation'}
    
    # =========================================================================
    # OPTIONAL: MONKEY TEST (ADDITIONAL VALIDATION)
    # =========================================================================
    monkey_test_pass = False
    if n_monkey_strategies > 0:
        print("Running Optional: Monkey Test...")
        try:
            def strategy_func_monkey(df):
                try:
                    backtester_monkey = Backtester(
                        dynamic_stepping=False,
                        commission_type=commission_type
                    )
                    strategy = strategy_class(best_in_sample_params)
                    signals = strategy.generate_signals(df)
                    
                    # FIXED: Convert close prices to log returns for backtester
                    from .preprocessing import compute_log_returns
                    log_returns = compute_log_returns(df['Close'])
                    backtest_result = backtester_monkey.run_backtest(signals, log_returns)
                    
                    if 'trade_returns' in backtest_result and len(backtest_result['trade_returns']) > 0:
                        return calculate_performance_metrics(np.array(backtest_result['trade_returns']), 'romad', 'log')
                    else:
                        import warnings
                        warnings.warn("No trades generated in monkey test")
                        return np.nan
                except Exception as e:
                    import warnings
                    warnings.warn(f"Monkey test strategy failed: {e}")
                    return np.nan
            
            monkey_result = monkey_test(
                strategy_func_monkey, data, n_random_strategies=n_monkey_strategies,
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
    total_layers = 5 if apply_lsm else 4
    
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
        'layer_5_lsm_validation': 'PASS' if layer_5_pass else 'FAIL' if apply_lsm else 'SKIPPED',
        'optional_monkey_test': 'PASS' if monkey_test_pass else 'FAIL' if n_monkey_strategies > 0 else 'SKIPPED',
        'deployment_ready': layers_passed >= (total_layers - 1),  # Allow 1 failure
        'clean_trade_returns_collected': realized_trade_returns is not None if apply_lsm else 'N/A',
        'optimization_performed': layer_1_pass,
        'best_parameters_used': best_in_sample_params
    })
    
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