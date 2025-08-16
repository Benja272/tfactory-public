"""
Monkey Test Layer (Optional)

This layer performs monkey testing using cached baseline performance.
Extracted from TesterCore.run_monkey_test() lines 1623-1696 and helper functions.
"""

import numpy as np
import pandas as pd
import warnings
from typing import Optional, Dict, Any, Callable
from scipy import stats

from ..base.layer_base import BaseValidationLayer
from ..base.execution_context import LayerExecutionContext
from ..base.config_classes import MonkeyTestLayerConfig
from ....logger_instance import validation_logger
from ...result_types.tester_results import MonkeyTestResults
from ...metrics import calculate_performance_metrics
from ....preprocessing import OHLCData, MetricType


class SimulationConfig:
    """Centralized configuration for simulation module features."""
    # GPU acceleration - UPDATED based on performance analysis
    use_gpu: bool = False
    gpu_threshold_permutations: int = 5000  # Much higher threshold
    gpu_threshold_data_size: int = 500      # Much higher threshold
    
    # NEW: Operation-specific GPU settings
    gpu_for_bootstrap: bool = True     # Bootstrap works well on GPU
    gpu_for_permutation: bool = False  # Bar permutation works poorly on GPU
    gpu_bootstrap_samples_threshold: int = 1000  # Minimum samples for GPU bootstrap
    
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


def _calculate_random_strategy_performance(df: pd.DataFrame, random_signals: np.ndarray, metric: MetricType) -> float:
    """
    Calculate performance of a random strategy.
    
    Args:
        df: OHLCV DataFrame with random signals column
        random_signals: Array of random signals
        metric: Performance metric to calculate
        
    Returns:
        Performance value for the random strategy
    """
    try:
        # Create OHLCData object to properly compute log returns
        ohlc_data = OHLCData(df, 'random', '1d', is_log_space=False)
        log_returns = ohlc_data.compute_log_returns()
        
        # Simple backtest: calculate trade returns based on signals
        trade_returns = []
        for i in range(1, len(log_returns)):
            if random_signals[i-1] != 0:  # If we have a position
                trade_return = random_signals[i-1] * log_returns[i]
                trade_returns.append(trade_return)
        
        if len(trade_returns) > 0:
            return calculate_performance_metrics(np.array(trade_returns), metric, 'log')
        else:
            return np.nan
    except Exception:
        return np.nan


def monkey_test(
    strategy_func: Callable,
    data: pd.DataFrame,
    n_random_strategies: int = 1000,
    metric: MetricType = MetricType.ROMAD,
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
    # Import here to avoid circular dependency
    from ....simulation.statistical_tests import StatisticalTests
    from ....simulation import BootstrapEngine
    
    if random_state is not None:
        np.random.seed(random_state)
    
    # Use default config if not provided
    if config is None:
        config = SimulationConfig()
        config.random_state = random_state
    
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


class MonkeyTestLayer(BaseValidationLayer):
    """
    Optional Monkey Test Layer
    
    This layer performs monkey testing using cached baseline performance.
    Compares strategy against random strategies to assess if performance
    is statistically significant compared to random chance.
    """
    
    def __init__(self):
        super().__init__("Monkey Test Layer (Optional)", "monkey_test")
    
    def _execute_layer(
        self, 
        context: LayerExecutionContext, 
        config: Optional[MonkeyTestLayerConfig] = None,
        **layer_params
    ) -> MonkeyTestResults:
        """
        Execute monkey test using cached baseline performance.
        
        Args:
            context: Shared execution context
            config: Monkey test configuration
            **layer_params: Additional layer parameters
            
        Returns:
            MonkeyTestResults with monkey test analysis
        """
        # Use provided config or create default
        if config is None:
            config = MonkeyTestLayerConfig()
        
        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        print("Running optional monkey test using cached baseline performance...")
        
        # Get best parameters from cache or run optimization
        memory_cache = context.get_memory_cache()
        optimization_cache = memory_cache.get('_optimization_cache', {})
        
        if optimization_cache:
            # Use cached optimization result from first period
            first_period_result = optimization_cache[0]
            best_params = first_period_result['best_params']
        else:
            # Run in-sample optimization to get best parameters using existing optimizer
            insample_data = context.get_insample_data()
            optimization_result = context.optimizer.optimize(insample_data)
            best_params = optimization_result.best_params
        
        # Create monkey strategy function
        def monkey_strategy_func(df):
            try:
                strategy = context.strategy_class(best_params)
                signals = strategy.generate_signals(df)
                
                # Create OHLCData object to properly compute log returns
                ohlc_data = OHLCData(df, context.data.symbol, context.data.timeframe, is_log_space=False)
                log_returns = ohlc_data.compute_log_returns()
                backtest_result = context.backtester_insample.run_backtest(signals, log_returns)
                
                if backtest_result.trade_returns is not None and len(backtest_result.trade_returns) > 0:
                    return calculate_performance_metrics(backtest_result.trade_returns, config.metric, 'log')
                else:
                    return np.nan
            except Exception:
                return np.nan
        
        # Run monkey test using existing implementation
        monkey_results = monkey_test(
            monkey_strategy_func,
            context.data.data,
            n_random_strategies=config.n_monkey_strategies,
            metric=config.metric,
            alpha=config.alpha,
            random_state=context.random_state
        )
        
        result = MonkeyTestResults(
            original_performance=monkey_results['original_performance'],
            percentile_rank=monkey_results['percentile_rank'],
            p_value=monkey_results['p_value'],
            is_significant=monkey_results['is_significant'],
            random_distribution=monkey_results['random_distribution'],
            n_random_strategies=monkey_results['n_random_strategies'],
            recommendation=monkey_results['recommendation']
        )
        
        print(f"   Monkey test complete: {result.recommendation}")
        print(f"   Percentile rank: {result.percentile_rank:.1f}%")
        print(f"   P-value: {result.p_value:.4f}")
        
        return result
    
    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Estimate: 0.01s per random strategy
        return 1000 * 0.01  # Default for 1000 random strategies