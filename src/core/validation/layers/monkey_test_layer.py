"""
Monkey Test Layer (Optional)

This layer performs monkey testing using cached baseline performance.
Extracted from TesterCore.run_monkey_test() lines 1623-1696 and helper functions.
"""

import warnings
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ....preprocessing import MetricType, OHLCData
from ...metrics import calculate_performance_metrics
from ...result_types.tester_results import MonkeyTestResults, RandomDistributionStats
from ..base.config_classes import MonkeyTestLayerConfig
from ..base.execution_context import LayerExecutionContext
from ..base.layer_base import BaseValidationLayer


class SimulationConfig:
    """Centralized configuration for simulation module features."""

    # GPU acceleration - UPDATED based on performance analysis
    use_gpu: bool = False
    gpu_threshold_permutations: int = 5000  # Much higher threshold
    gpu_threshold_data_size: int = 500  # Much higher threshold

    # NEW: Operation-specific GPU settings
    gpu_for_bootstrap: bool = True  # Bootstrap works well on GPU
    gpu_for_permutation: bool = False  # Bar permutation works poorly on GPU
    gpu_bootstrap_samples_threshold: int = 1000  # Minimum samples for GPU bootstrap

    # Statistical testing
    alpha: float = 0.05
    confidence_level: float = 0.95
    autocorr_threshold: float = 0.1

    # Bootstrap settings
    n_bootstrap: int = 5000
    bootstrap_method: str = "auto"  # 'auto', 'simple', 'block', 'stationary'

    # Multiple testing
    multiple_testing_method: str = "auto"  # 'auto', 'romano_wolf', 'westfall_young', 'fdr_bh'
    auto_method_threshold: int = 10  # Use Romano-Wolf for >=10 hypotheses

    # Advanced sampling for monkey test
    advanced_sampling: bool = True
    sampling_method: str = "quasi_monte_carlo"  # 'uniform', 'quasi_monte_carlo', 'adaptive'

    # Effect size and power analysis
    min_effect_size: float = 0.2  # Cohen's d
    min_statistical_power: float = 0.8

    # Random state
    random_state: Optional[int] = None


def _generate_random_signals_activity_matched(
    n_periods: int, p_hold: float, random_state: Optional[int] = None
) -> np.ndarray:
    """
    Generate random signals matched to the real strategy's empirical trading frequency.

    Hold probability (p_hold) is derived from the OOS position series of the real
    strategy. Long and short probabilities split the remaining probability equally:
        p_long = p_short = (1 - p_hold) / 2

    This sampler replaces the fixed [0.2, 0.6, 0.2] / Dirichlet prior when
    MonkeyTestLayerConfig.match_activity=True.

    Args:
        n_periods: Number of bars to generate signals for.
        p_hold: Empirical hold probability, already clamped to [0.01, 0.99].
        random_state: Random seed for reproducibility.

    Returns:
        numpy array of float values in {-1.0, 0.0, 1.0}.
    """
    rng = np.random.default_rng(random_state)
    p_side = (1.0 - p_hold) / 2.0
    signals = rng.choice([-1, 0, 1], size=n_periods, p=[p_side, p_hold, p_side])
    return signals.astype(float)


def _generate_advanced_random_signals(
    n_periods: int, method: str = "quasi_monte_carlo", random_state: Optional[int] = None
) -> np.ndarray:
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

    if method == "quasi_monte_carlo":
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
            method = "uniform"

    if method == "adaptive":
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
        ohlc_data = OHLCData(df, "random", "1d", is_log_space=False)
        log_returns = ohlc_data.compute_log_returns()

        # Simple backtest: calculate trade returns based on signals
        trade_returns = []
        for i in range(1, len(log_returns)):
            if random_signals[i - 1] != 0:  # If we have a position
                trade_return = random_signals[i - 1] * log_returns[i]
                trade_returns.append(trade_return)

        if len(trade_returns) > 0:
            return calculate_performance_metrics(np.array(trade_returns), metric, "log")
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
    config: Optional[SimulationConfig] = None,
    p_hold: float = 0.6,
    match_activity: bool = False,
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
        p_hold: Empirical hold probability for activity-matched sampling
        match_activity: If True, use activity-matched sampler instead of legacy sampler

    Returns:
        Dictionary with percentile rank, p-value, and enhanced distribution stats
    """
    # Import here to avoid circular dependency
    from ....simulation import BootstrapEngine
    from ....simulation.statistical_tests import StatisticalTests

    if random_state is not None:
        np.random.seed(random_state)

    # Use default config if not provided
    if config is None:
        config = SimulationConfig()
        config.random_state = random_state

    # Calculate original strategy performance
    original_performance = strategy_func(data)

    # Generate random strategies using enhanced sampling
    raw_results = []
    n_periods = len(data)

    # Initialize statistical tests for enhanced analysis
    stat_tests = StatisticalTests()

    print(f"   Generating {n_random_strategies} random strategies...")

    for i in range(n_random_strategies):
        if i > 0 and i % 200 == 0:
            print(f"   Progress: {i}/{n_random_strategies} random strategies completed")

        # Generate random signals
        if match_activity:
            random_signals = _generate_random_signals_activity_matched(
                n_periods=n_periods,
                p_hold=p_hold,
                random_state=random_state + i if random_state is not None else None,
            )
        elif config.advanced_sampling:
            random_signals = _generate_advanced_random_signals(
                n_periods=n_periods,
                method=config.sampling_method,
                random_state=random_state + i if random_state else None,
            )
        else:
            # Fallback to simple random signals
            signal_probs = np.random.dirichlet([1, 3, 1])  # Bias toward hold (0)
            random_signals = np.random.choice([-1, 0, 1], size=n_periods, p=signal_probs)

        # Create random strategy data
        random_data = data.copy()
        random_data["signals"] = random_signals

        try:
            # Use enhanced performance calculation
            perf = _calculate_random_strategy_performance(random_data, random_signals, metric)
            raw_results.append(perf)
        except Exception as e:
            warnings.warn(f"Random strategy {i} failed: {e}")
            continue

    # Filter NaN results before building statistics
    raw_array = np.array(raw_results, dtype=float)
    valid_mask = np.isfinite(raw_array)
    random_results = raw_array[valid_mask]

    if len(random_results) < 10:
        raise ValueError(
            f"Fewer than 10 valid random strategy results after NaN filtering "
            f"({len(random_results)} valid out of {len(raw_array)} total). "
            "Cannot build a reliable null distribution."
        )

    # Enhanced statistical analysis using simulation module
    percentile_rank = stats.percentileofscore(random_results, original_performance)

    # Statistical test with conservative p-value (Barnard 1945)
    n_better = np.sum(random_results >= original_performance)
    p_value = (n_better + 1) / (len(random_results) + 1)

    # Enhanced effect size calculation
    effect_size = stat_tests.cohens_d(np.array([original_performance]), null_mean=float(np.mean(random_results)))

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
                method="simple",
            )
            bootstrap_ci = bootstrap_result.confidence_interval
        except Exception:
            bootstrap_ci = None

    return {
        "original_performance": original_performance,
        "percentile_rank": percentile_rank,
        "p_value": p_value,
        "is_significant": p_value < alpha,
        "effect_size": effect_size,
        "statistical_power": power_result["power"],
        "random_distribution": {
            "mean": np.mean(random_results),
            "std": np.std(random_results),
            "min": np.min(random_results),
            "max": np.max(random_results),
            "p5": np.percentile(random_results, 5),
            "p95": np.percentile(random_results, 95),
            "skewness": stats.skew(random_results),
            "kurtosis": stats.kurtosis(random_results),
        },
        "enhanced_analysis": {
            "sampling_method": config.sampling_method if not match_activity else "activity_matched",
            "bootstrap_ci_percentile": bootstrap_ci,
            "sample_size_adequate": power_result["power"] >= config.min_statistical_power,
            "effect_size_adequate": abs(effect_size) >= config.min_effect_size,
        },
        "n_random_strategies": len(random_results),
        "recommendation": "PASS" if percentile_rank > 95 and power_result["power"] >= 0.8 else "FAIL",
        "empirical_hold_prob": p_hold,
        "oos_only": True,
        "match_activity": match_activity,
    }


def _compute_empirical_hold_prob(
    memory_cache: Dict[str, Any],
    context: LayerExecutionContext,
    oos_data: "OHLCData",
    best_params: Dict[str, Any],
) -> float:
    """
    Compute the empirical hold probability from the OOS position series.

    Primary source: `_signals_cache` in memory_cache (OOS keys from Layer 3).
    Fallback: run the strategy over oos_data with best_params.

    Args:
        memory_cache: Shared memory cache from LayerExecutionContext.
        context: Full execution context (needed for strategy fallback).
        oos_data: OOS OHLCData slice.
        best_params: Best parameters to use for the fallback strategy run.

    Returns:
        Float p_hold clamped to [0.01, 0.99].
    """
    signals_cache: Dict = memory_cache.get("_signals_cache", {})

    # Collect all OOS position series from the cache
    oos_positions = []
    for key, pos in signals_cache.items():
        # Key format: (period_idx, split_type, str(best_params))
        if isinstance(key, tuple) and len(key) >= 2 and key[1] == "oos":
            if isinstance(pos, (pd.Series, np.ndarray)):
                oos_positions.append(np.asarray(pos))

    if oos_positions:
        all_pos = np.concatenate(oos_positions)
        p_hold = float((all_pos == 0).mean())
    else:
        # Fallback: run strategy over OOS data to get positions
        strategy = context.strategy_class(best_params)
        oos_df = oos_data.data
        # Use resolve_positions if available, else generate_signals
        if hasattr(strategy, "resolve_positions"):
            fallback_pos = strategy.resolve_positions(oos_df, strategy.ALLOW_LONG, strategy.ALLOW_SHORT)
        else:
            signals = strategy.generate_signals(oos_df)
            fallback_pos = signals.iloc[:, 0] if hasattr(signals, "iloc") else signals
        all_pos = np.asarray(fallback_pos)
        p_hold = float((all_pos == 0).mean())

    # Clamp to [0.01, 0.99] to avoid degenerate distributions
    if p_hold < 0.01:
        warnings.warn(
            f"Empirical hold probability {p_hold:.4f} is below 0.01; clamping to 0.01. "
            "The strategy appears to always trade.",
            stacklevel=3,
        )
        p_hold = 0.01
    elif p_hold > 0.99:
        warnings.warn(
            f"Empirical hold probability {p_hold:.4f} exceeds 0.99; clamping to 0.99. "
            "The strategy almost never trades (p_hold would reach 1.0).",
            stacklevel=3,
        )
        p_hold = 0.99

    return p_hold


class MonkeyTestLayer(BaseValidationLayer):
    """
    Optional Monkey Test Layer

    This layer performs monkey testing using cached baseline performance.
    Compares strategy against random strategies to assess if performance
    is statistically significant compared to random chance.

    By default (use_oos_only=True, match_activity=True):
      - Evaluates the real strategy and generates random-signal baselines
        exclusively over the OOS portion of the dataset.
      - Draws random signals with a hold probability that matches the
        empirical OOS trading frequency of the real strategy.
    """

    def __init__(self):
        super().__init__("Monkey Test Layer (Optional)", "layer_6_monkey_test")

    def _execute_layer(
        self, context: LayerExecutionContext, config: Optional[MonkeyTestLayerConfig] = None, **layer_params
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
        optimization_cache = memory_cache.get("_optimization_cache", {})

        if optimization_cache:
            # Use cached optimization result from first period
            first_period_result = optimization_cache[0]
            best_params = first_period_result["best_params"]
        else:
            # Run in-sample optimization to get best parameters using existing optimizer
            insample_data = context.get_insample_data()
            optimization_result = context.optimizer.optimize(insample_data)
            best_params = optimization_result.best_params

        # Resolve data scope based on use_oos_only flag
        if config.use_oos_only:
            eval_data = context.get_oos_data()
        else:
            eval_data = context.data

        # Compute empirical hold probability (only used when match_activity=True)
        if config.match_activity:
            p_hold = _compute_empirical_hold_prob(memory_cache, context, eval_data, best_params)
        else:
            # Legacy default
            p_hold = 0.6

        # Create monkey strategy function evaluated on the chosen data slice
        def monkey_strategy_func(df):
            try:
                strategy = context.strategy_class(best_params)
                signals = strategy.generate_signals(df)

                # Create OHLCData object to properly compute log returns
                ohlc_data = OHLCData(df, context.data.symbol, context.data.timeframe, is_log_space=False)
                log_returns = ohlc_data.compute_log_returns()
                context.backtester_insample.run_backtest(signals, log_returns)
                detailed = context.backtester_insample.extract_trades([0])[0]

                if detailed.num_trades > 0:
                    return calculate_performance_metrics(detailed.trade_returns, config.metric, "log")
                else:
                    return np.nan
            except Exception:
                return np.nan

        # Run monkey test using the chosen data slice
        monkey_results = monkey_test(
            monkey_strategy_func,
            eval_data.data,
            n_random_strategies=config.n_monkey_strategies,
            metric=config.metric,
            alpha=config.alpha,
            random_state=context.random_state,
            p_hold=p_hold,
            match_activity=config.match_activity,
        )

        # Build RandomDistributionStats typed object from the dict
        dist_dict = monkey_results["random_distribution"]
        random_distribution = RandomDistributionStats(
            mean=dist_dict["mean"],
            std=dist_dict["std"],
            min=dist_dict["min"],
            max=dist_dict["max"],
            p5=dist_dict["p5"],
            p95=dist_dict["p95"],
            skewness=dist_dict["skewness"],
            kurtosis=dist_dict["kurtosis"],
        )

        result = MonkeyTestResults(
            original_performance=monkey_results["original_performance"],
            percentile_rank=monkey_results["percentile_rank"],
            p_value=monkey_results["p_value"],
            is_significant=monkey_results["is_significant"],
            random_distribution=random_distribution,
            n_random_strategies=monkey_results["n_random_strategies"],
            recommendation=monkey_results["recommendation"],
            oos_only=config.use_oos_only,
            empirical_hold_prob=monkey_results.get("empirical_hold_prob", p_hold),
        )

        print(f"   Monkey test complete: {result.recommendation}")
        print(f"   Percentile rank: {result.percentile_rank:.1f}%")
        print(f"   P-value: {result.p_value:.4f}")
        print(f"   OOS only: {result.oos_only}  |  empirical_hold_prob: {result.empirical_hold_prob:.3f}")

        return result

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Estimate: 0.01s per random strategy
        return 1000 * 0.01  # Default for 1000 random strategies
