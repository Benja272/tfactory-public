"""
Strategy Optimization Module

This module provides tools for optimizing the parameters of trading strategies.
"""

import hashlib
import json
import os
import pickle
import time
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.metrics import (
    calculate_performance_metrics,
    deflated_sharpe_ratio,
    kurtosis_raw,
    minimum_backtest_length,
    participation_ratio,
    sharpe_ratio,
    sharpe_variance_factor,
    skewness,
)
from src.core.position_sizing import vince_drawdown_risk  # Phase 1 integration
from src.core.result_types.metrics_results import DeflatedSharpeResult, MinBtlResult, ParticipationRatioResult
from src.core.result_types.optimization_results import OptimizationResult, OptimizationTimings
from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult
from src.core.strategies import Strategy
from src.logger_instance import validation_logger
from src.preprocessing import MetricType, OHLCData

# P10 (D9/D5, EC4): OptimizationResult now carries deflated_sharpe/min_btl/
# participation_ratio for the SAME inputs — a cached result computed before this
# phase would silently lack these fields, so bump the token to force a MISS
# rather than a stale HIT.
register_algo_token("deflated_sharpe", "v1")

# Absolute floor for minimum trades — with fewer trades, mean/std ratio
# becomes unstable and produces inflated Sharpe values.
MIN_TRADES_FOR_SHARPE = 5

# Adaptive scaling: minimum trades per year of data. For a 2-year in-sample
# period this yields 20 trades minimum (~1 trade per 26 trading days).
MIN_TRADES_PER_YEAR = 10


@dataclass(frozen=True)
class _BatchAssembly:
    """Per-parameter-set rows plus bookkeeping gathered while assembling a batch run."""

    results: List[Dict[str, Any]]
    best_signals: Optional[pd.Series]
    no_trades_count: int
    insufficient_trades_count: int


def compute_adaptive_min_trades(data: OHLCData) -> int:
    """
    Compute adaptive minimum trades threshold scaled by data period length.

    Uses MIN_TRADES_PER_YEAR × years, floored at MIN_TRADES_FOR_SHARPE.
    Ensures strategies have enough trades relative to the data period for
    reliable metric calculation.

    Args:
        data: OHLCData with DatetimeIndex

    Returns:
        Minimum trades threshold (integer, at least MIN_TRADES_FOR_SHARPE)
    """
    index = data.data.index
    if len(index) < 2:
        return MIN_TRADES_FOR_SHARPE
    date_range_days = (index[-1] - index[0]).days
    years = date_range_days / 365.25
    adaptive = int(np.ceil(MIN_TRADES_PER_YEAR * years))
    return max(MIN_TRADES_FOR_SHARPE, adaptive)


def compute_portfolio_min_trades(markets: List[OHLCData]) -> int:
    """Adaptive min-trades threshold for a portfolio panel (DG22).

    Evaluated on the panel's shared calendar span: alignment is enforced
    upstream (``MultiMarketOHLC``/``require_aligned_universe``), so any
    single market's index is representative of the whole panel's span.
    Delegates to ``compute_adaptive_min_trades`` — SAME years, SAME formula,
    no duplicated logic (design §4: "the threshold itself still comes from
    ``compute_adaptive_min_trades``"). The portfolio path (``PanelObjective``,
    ``src/core/portfolio_objective.py``) applies ``max(2, ...)`` on this
    value against the PORTFOLIO-WIDE ``PER_TRADE`` count, never per asset.
    """
    return compute_adaptive_min_trades(markets[0])


class BaseOptimizer(ABC):
    """
    Abstract base class for all optimization strategies.

    This interface defines the common methods that all optimizers must implement,
    allowing TesterCore to work with different optimization methods without
    tight coupling.
    """

    def __init__(
        self,
        strategy_class: Type[Strategy],
        backtester: Backtester,
        objective_metric: MetricType = MetricType.SHARPE_RATIO,
        random_state: int = 0,
    ):
        """
        Initialize base optimizer.

        Args:
            strategy_class: Strategy class to optimize
            backtester: Backtester instance for performance evaluation
            objective_metric: Metric to optimize for
            random_state: Random seed for reproducibility
        """

        if not (isinstance(strategy_class, type) and issubclass(strategy_class, Strategy)):
            raise TypeError(f"{strategy_class} must be a subclass of Strategy")
        self.strategy_class = strategy_class
        self.backtester = backtester
        self.objective_metric = objective_metric
        self.random_state = random_state

    @abstractmethod
    def optimize(self, data: OHLCData) -> OptimizationResult:
        """
        Run optimization on the given data.

        Args:
            data: OHLC data to optimize on

        Returns:
            OptimizationResult with best parameters and performance metrics
        """
        pass

    @abstractmethod
    def get_id(self) -> str:
        """
        Get a unique identifier for this optimizer configuration.

        Used for cache fingerprinting. Should include all parameters
        that affect optimization behavior.

        Returns:
            String identifier for this optimizer instance
        """
        pass

    def optimize_multiple(self, datasets: List[OHLCData], **kwargs) -> List[OptimizationResult]:
        """
        Optimize on multiple datasets (e.g., for permutation testing).

        Default implementation runs optimize() on each dataset sequentially.
        Subclasses can override this for batch processing optimizations.

        Args:
            datasets: List of OHLC datasets to optimize on
            **kwargs: Additional arguments passed to optimize()

        Returns:
            List of OptimizationResult objects, one per dataset
        """
        results = []
        for data in datasets:
            try:
                result = self.optimize(data, **kwargs)
                results.append(result)
            except Exception as e:
                # Intended: a dataset that fails is recorded on its result (error text,
                # optimization_success=False) so callers count it; it never aborts the rest.
                failed_result = OptimizationResult(
                    best_params={},
                    best_metric_value=self.objective_metric.worst_value,
                    best_signals=None,
                    best_backtest_result=None,
                    best_strategy_returns=None,
                    optimization_success=False,
                    n_evaluations=0,
                    objective_metric=self.objective_metric.value,
                    error=str(e),
                )
                results.append(failed_result)
        return results


class StrategyOptimizer(BaseOptimizer):
    """
    Grid search strategy parameter optimizer.

    This class provides grid search optimization and serves as the default
    optimization strategy. Uses OHLCData for type safety and optimal performance.
    """

    def __init__(
        self,
        strategy_class: Type[Strategy],
        param_grid: Dict[str, List],
        backtester: Backtester,
        objective_metric: MetricType = MetricType.SHARPE_RATIO,
        gpu_batch_size: int = 1000,  # GPU batch configuration
        gpu_memory_gb: float = 8.0,  # GPU memory limit
        random_state: int = None,
    ):
        """
        Initialize the StrategyOptimizer with grid search parameters.

        Args:
            strategy_class: The strategy class to be optimized
            param_grid: Parameter grid to search over
            backtester: Backtester instance for performance evaluation
            objective_metric: Metric to optimize for
            gpu_batch_size: Size of batches for GPU processing
            gpu_memory_gb: Available GPU memory in GB for optimization
            random_state: Random seed for reproducibility
        """
        super().__init__(strategy_class, backtester, objective_metric, random_state)

        self.param_grid = param_grid
        self.verbose = True  # Controls per-param debug output; suppressed during batch runs

        # GPU acceleration parameters
        self.gpu_batch_size = gpu_batch_size
        self.gpu_memory_gb = gpu_memory_gb

    def get_id(self) -> str:
        """
        Get unique identifier for grid search optimizer configuration.

        Returns:
            String identifier including param grid and optimizer settings
        """
        # Create a deterministic representation of the parameter grid
        param_grid_str = json.dumps(self.param_grid, sort_keys=True)

        # Include optimizer-specific settings
        config_dict = {
            "optimizer_type": "grid_search",
            "param_grid": param_grid_str,
            "objective_metric": self.objective_metric.value,
            "gpu_batch_size": self.gpu_batch_size,
            "gpu_memory_gb": self.gpu_memory_gb,
            "random_state": self.random_state,
        }

        config_str = json.dumps(config_dict, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:12]

    def _generate_param_combinations(self, param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        """Generates a list of all parameter combinations from a grid."""
        keys = param_grid.keys()
        values = param_grid.values()
        return [dict(zip(keys, v)) for v in product(*values)]

    def _generate_signals_batch(self, param_combinations: List[Dict[str, Any]], data: OHLCData) -> pd.DataFrame:
        """
        Generate signals for multiple parameter combinations using vectorized batch processing.

        Leverages the strategy's generate_signals_batch method for optimal performance.
        Falls back to sequential processing if batch method fails.

        Args:
            param_combinations: List of parameter dictionaries

        Returns:
            List of signal series (one per parameter combination)
        """
        # Try to use vectorized batch processing first
        try:
            # Find first valid param set to create temp strategy instance
            temp_strategy = None
            for params in param_combinations:
                try:
                    temp_strategy = self.strategy_class(params)
                    break
                except (ValueError, TypeError):
                    continue

            if temp_strategy is None:
                raise ValueError("All parameter combinations failed strategy validation")

            # Use the strategy's vectorized batch method for optimal performance
            signals_list = temp_strategy.generate_signals_batch(data, param_combinations)

            validation_logger.log_operation(
                f"Used vectorized signal generation for {len(param_combinations)} parameter sets"
            )
            return signals_list

        except Exception as e:
            validation_logger.log_operation(f"Vectorized signal generation failed: {e}")
            raise

    def _run_batch_backtests(self, signals_df: pd.DataFrame, data: OHLCData) -> List[np.ndarray]:
        """
        Run backtests for multiple signal series using batch processing.

        Args:
            signals_df: DataFrame of signals (columns = parameter combinations, rows = dates)
            data: OHLC data to use for backtesting

        Returns:
            List of trade returns arrays (one per signal column)
        """
        log_returns = data.compute_log_returns()

        # Run matrix backtest for all strategies at once.
        # Forward SIGNALS_ARE_EVENTS, ALLOW_LONG, and ALLOW_SHORT from the strategy
        # class so that dense-position strategies (SIGNALS_ARE_EVENTS=False) are not
        # corrupted by events_to_positions, which treats 0 as NO_ACTION (hold).
        backtest_results = self.backtester.run_backtest(
            signals_df,
            log_returns,
            signals_are_events=self.strategy_class.SIGNALS_ARE_EVENTS,
            allow_long=self.strategy_class.ALLOW_LONG,
            allow_short=self.strategy_class.ALLOW_SHORT,
        )

        # Extract trade returns for each strategy
        trade_returns_list = []

        # Extract individual trades for all strategies at once
        all_trades_dict = self.backtester.extract_trades(list(range(len(backtest_results))))

        for i in range(len(backtest_results)):
            # Use the individual trade returns, not total return
            trade_analysis = all_trades_dict[i]
            if len(trade_analysis.trade_returns) > 0:
                trade_returns_array = np.array(trade_analysis.trade_returns)
            else:
                trade_returns_array = np.array([])
            trade_returns_list.append(trade_returns_array)

        return trade_returns_list

    def _compute_batch_vince_results(
        self,
        all_trade_returns: List[np.ndarray],
        use_permutations: bool,
        confidence: float,
        error: float,
        periods_per_year: int,
        ruin_threshold: float,
        data: OHLCData,
    ) -> List[VinceDrawdownRiskResult]:
        """Run vectorized position sizing over every non-empty trade-return array."""
        vince_results: List[VinceDrawdownRiskResult] = []
        if use_permutations and any(len(tr) > 0 for tr in all_trade_returns):
            # Use vectorized vince_drawdown_risk for massive speedup
            non_empty_returns = [tr for tr in all_trade_returns if len(tr) > 0]
            if non_empty_returns:
                if self.verbose:
                    validation_logger.log_progress(
                        f"Using GPU-accelerated position sizing for {len(non_empty_returns)} valid strategy results..."
                    )
                vince_results = vince_drawdown_risk(
                    non_empty_returns,
                    confidence=confidence,
                    error=error,
                    # F7-c: the window is THIS optimization run's OHLC data — its
                    # bar count, never the trade count of any individual result.
                    horizon_bars=len(data.data),
                    periods_per_year=periods_per_year,
                    ruin_threshold=ruin_threshold,
                    gpu_batch_size=self.gpu_batch_size,
                    gpu_memory_gb=self.gpu_memory_gb,
                )
        return vince_results

    @staticmethod
    def _permutation_metrics(
        trade_returns_array: np.ndarray,
        vince_result: VinceDrawdownRiskResult,
        min_trades_for_metric: int,
    ) -> Tuple[Dict[str, float], bool]:
        """Build the metrics of one parameter set from its vectorized position-sizing result.

        Returns the metrics and whether the Sharpe minimum-trades filter applied.
        """
        # Calculate additional metrics for compatibility
        f_optimization = 1.0
        largest_log_loss = float(-np.min(trade_returns_array)) if np.min(trade_returns_array) < 0 else 1.0

        # Sharpe ratio: require minimum trades to avoid inflated values
        # from low-trade-count permutations (e.g., 1-3 trades producing Sharpe > 100)
        n_trades = len(trade_returns_array)
        sharpe_filtered = False
        if n_trades >= max(2, min_trades_for_metric):
            std = np.std(trade_returns_array, ddof=1)
            sharpe = float(np.mean(trade_returns_array) / std) if std > 0 else 0.0
        else:
            sharpe_filtered = True
            sharpe = -np.inf

        # Build metrics dictionary using vince results.
        # KEY SEPARATION: analytic EGM/MaxDD ROMAD goes under "romad";
        # permutation CAGR/CAR ratio (vince rrr) goes under "romad_car".
        # Keeping them distinct prevents ambiguous metric selection.
        analytic_total_return = float(np.sum(trade_returns_array))
        analytic_romad = (
            analytic_total_return / vince_result.max_dd
            if vince_result.max_dd > 0
            else (-np.inf if analytic_total_return < 0 else 0.0)
        )
        metrics_dict = {
            "f_fraction": f_optimization,
            "largest_log_loss": largest_log_loss,
            "n_trades": n_trades,
            "max_drawdown": vince_result.max_dd,
            "romad": analytic_romad,
            "romad_car": vince_result.rrr if not np.isnan(vince_result.rrr) else -np.inf,
            "car": vince_result.car,
            "total_return": np.exp(analytic_total_return) - 1,
            "sharpe_ratio": sharpe,
        }
        return metrics_dict, sharpe_filtered

    def _calculate_batch_metric(
        self,
        param_index: int,
        trade_returns_array: np.ndarray,
        metric_type: MetricType,
        periods_per_year: int,
        data: OHLCData,
    ) -> float:
        """Calculate one metric for one parameter set; failures and NaN become -inf."""
        try:
            # F7-c: this branch's `calculate_performance_metrics`
            # call defaults to use_permutations=True internally
            # (not forwarded from the outer `use_permutations` flag
            # here — a pre-existing, separate issue, not fixed by
            # this change), so ROMAD/ROMAD_CAR/MAX_DRAWDOWN can
            # still reach vince_drawdown_risk; supply the window so
            # that path stays correct rather than raising.
            metric_value = calculate_performance_metrics(
                trade_returns_array,
                metric_type,
                "log",
                periods_per_year=periods_per_year,
                horizon_bars=len(data.data),
            )
            # Debug logging for all metric values (especially Sharpe ratios)
            if self.verbose and metric_type.value == "sharpe_ratio":
                validation_logger.log_progress(
                    f"Param {param_index + 1}: Sharpe = {metric_value:.6f}, trades = {len(trade_returns_array)}"
                )
                validation_logger.log_progress(
                    f"Returns: mean={np.mean(trade_returns_array):.6f}, std={np.std(trade_returns_array):.6f}"
                )
                if len(trade_returns_array) <= 5:  # Show actual returns for small arrays
                    validation_logger.log_progress(f"Actual returns: {trade_returns_array}")

            # Replace NaN with -inf for consistency with no-trades case
            if np.isnan(metric_value):
                if self.verbose:
                    validation_logger.log_progress(
                        f"DEBUG: NaN detected for {metric_type.value}, replacing with the worst value"
                    )
                    validation_logger.log_progress(f"Trade returns: {trade_returns_array}")
                    validation_logger.log_progress(
                        f"Mean: {np.mean(trade_returns_array)}, Std: {np.std(trade_returns_array)}"
                    )
                    validation_logger.log_progress(f"Length: {len(trade_returns_array)}")
                validation_logger.log_operation(
                    f"NaN metric {metric_type.value} replaced with its worst value for param set {param_index}"
                )
                metric_value = metric_type.worst_value
            return metric_value
        except (ValueError, ZeroDivisionError, FloatingPointError) as e:
            # Intended: a parameter set whose metric is mathematically undefined (e.g. a
            # degenerate return stream) ranks last, like the no-trades case. Programming
            # errors (TypeError, AttributeError, ...) propagate.
            validation_logger.log_progress(f"Warning: Failed to calculate {metric_type.value}: {e}")
            return metric_type.worst_value

    def _non_permutation_metrics(
        self,
        param_index: int,
        trade_returns_array: np.ndarray,
        metrics_to_calculate: List[MetricType],
        periods_per_year: int,
        min_trades_for_metric: int,
        data: OHLCData,
    ) -> Tuple[Dict[str, float], bool]:
        """Calculate only the requested metrics for one parameter set.

        Returns the metrics and whether the minimum-trades filter rejected the set.
        """
        n_trades = len(trade_returns_array)
        if n_trades < max(2, min_trades_for_metric):
            base_metrics = {mt.value: mt.worst_value for mt in metrics_to_calculate}
            base_metrics["n_trades"] = n_trades
            return base_metrics, True

        base_metrics = {}
        for metric_type in metrics_to_calculate:
            base_metrics[metric_type.value] = self._calculate_batch_metric(
                param_index, trade_returns_array, metric_type, periods_per_year, data
            )

        base_metrics["n_trades"] = len(trade_returns_array)
        return base_metrics, False

    def _assemble_batch_results(
        self,
        param_combinations: List[Dict[str, Any]],
        all_signals: pd.DataFrame,
        all_trade_returns: List[np.ndarray],
        vince_results: List[VinceDrawdownRiskResult],
        metrics_to_calculate: List[MetricType],
        objective_metric: MetricType,
        use_permutations: bool,
        periods_per_year: int,
        min_trades_for_metric: int,
        data: OHLCData,
    ) -> _BatchAssembly:
        """Compute per-parameter-set metrics and track the best signals."""
        results = []
        best_signals = None
        best_metric = objective_metric.worst_value
        vince_idx = 0  # Index for vince_results

        # Statistics tracking
        no_trades_count = 0
        insufficient_trades_count = 0

        for i, params in enumerate(param_combinations):
            trade_returns_array = all_trade_returns[i]

            if len(trade_returns_array) == 0:
                # No trades generated
                no_trades_count += 1
                if self.verbose:
                    validation_logger.log_progress(f" Parameter set {i + 1}: No trades generated with params {params}")
                metrics_dict = {
                    "romad": -np.inf,
                    "romad_car": -np.inf,
                    "total_return": -np.inf,
                    "sharpe_ratio": -np.inf,
                    "max_drawdown": np.inf,
                    "n_trades": 0,
                }
            elif use_permutations:
                # Use results from vectorized position sizing
                vince_result = vince_results[vince_idx]
                vince_idx += 1
                metrics_dict, sharpe_filtered = self._permutation_metrics(
                    trade_returns_array, vince_result, min_trades_for_metric
                )
                if sharpe_filtered:
                    insufficient_trades_count += 1
            else:
                # Calculate only specified metrics (non-permutation mode)
                metrics_dict, filtered = self._non_permutation_metrics(
                    i, trade_returns_array, metrics_to_calculate, periods_per_year, min_trades_for_metric, data
                )
                if filtered:
                    insufficient_trades_count += 1
                    results.append({"params": params, **metrics_dict})
                    continue

            # Store results for this parameter set
            results.append({"params": params, **metrics_dict})

            # Track best result for caching
            current_metric_value = metrics_dict.get(objective_metric.value, objective_metric.worst_value)
            if objective_metric.improvement(current_metric_value, best_metric) > 0:
                best_metric = current_metric_value
                # Extract the column as a Series for the best signals
                best_signals = all_signals.iloc[:, i].copy()
                # Note: best_backtest_result would need to be reconstructed for full compatibility

        return _BatchAssembly(
            results=results,
            best_signals=best_signals,
            no_trades_count=no_trades_count,
            insufficient_trades_count=insufficient_trades_count,
        )

    def _log_batch_statistics(
        self,
        assembly: _BatchAssembly,
        total_params: int,
        min_trades_for_metric: int,
    ) -> None:
        """Log the statistical summary of generated and filtered parameter sets."""
        no_trades_count = assembly.no_trades_count
        insufficient_trades_count = assembly.insufficient_trades_count
        successful_params = total_params - no_trades_count
        success_rate = (successful_params / total_params) * 100 if total_params > 0 else 0

        validation_logger.log_progress(
            f"Parameter stats: {successful_params}/{total_params} generated trades ({success_rate:.1f}%), "
            f"{no_trades_count} no trades ({100 - success_rate:.1f}%)"
        )
        if insufficient_trades_count > 0:
            validation_logger.log_progress(
                f"Sharpe filter: {insufficient_trades_count}/{total_params} param sets had fewer than "
                f"{min_trades_for_metric} trades (min_trades_for_metric) — metric set to -inf"
            )
        if self.verbose:
            validation_logger.log_progress("\nParameter Set Statistics:")
            validation_logger.log_progress(f"Total parameter combinations tested: {total_params}")
            validation_logger.log_progress(f"Generated trades: {successful_params} ({success_rate:.1f}%)")
            validation_logger.log_progress(f" No trades generated: {no_trades_count} ({100 - success_rate:.1f}%)")
            if insufficient_trades_count > 0:
                validation_logger.log_progress(
                    f"Insufficient trades for Sharpe (<{min_trades_for_metric}): {insufficient_trades_count}"
                )

    @staticmethod
    def _compute_deflation_diagnostics(
        results_df: pd.DataFrame,
        all_trade_returns: List[np.ndarray],
        objective_metric: MetricType,
        n_results: int,
    ) -> Tuple[Optional[DeflatedSharpeResult], Optional[MinBtlResult]]:
        """Deflated Sharpe and minimum backtest length at the L1 reporting point.

        P10 (D9/D5): REPORTING ONLY -- never a gate, never read by is_significant anywhere.
        """
        deflated_sharpe = None
        min_btl = None

        best_idx = int(objective_metric.best_index(results_df[objective_metric.value]))
        best_trade_returns = all_trade_returns[best_idx]
        if len(best_trade_returns) >= 2 and n_results > 1:
            sr_hat_nonannualized = sharpe_ratio(best_trade_returns, annualize=False)
            best_skew = skewness(best_trade_returns)
            best_kurtosis_raw = kurtosis_raw(best_trade_returns)
            if sharpe_variance_factor(sr_hat_nonannualized, best_skew, best_kurtosis_raw) > 0:
                deflated_sharpe = deflated_sharpe_ratio(
                    sr_hat=sr_hat_nonannualized,
                    skew=best_skew,
                    kurtosis_raw_value=best_kurtosis_raw,
                    n_periods=len(best_trade_returns),
                    n_trials=n_results,
                )

        if n_results > 1:
            min_btl = minimum_backtest_length(n_trials=n_results)
        return deflated_sharpe, min_btl

    def _select_best_result(self, results_df: pd.DataFrame, objective_metric: MetricType) -> pd.Series:
        """Pick the row with the best objective value and debug-log it when verbose."""
        best_result = results_df.loc[objective_metric.best_index(results_df[objective_metric.value])]
        if self.verbose:
            validation_logger.log_progress("DEBUG: Best result analysis:")
            validation_logger.log_progress(
                f"Objective metric ({objective_metric.value}): {best_result[objective_metric.value]}"
            )
            if "sharpe_ratio" in best_result:
                validation_logger.log_progress(f"Best Sharpe ratio: {best_result['sharpe_ratio']}")
            validation_logger.log_progress(f"Best params: {best_result['params']}")
        return best_result

    def _build_timings(
        self,
        t_start: float,
        t_signals: float,
        t_backtest: float,
        t_position: float,
        t_metrics: float,
        total_params: int,
        n_bars: int,
    ) -> OptimizationTimings:
        """Build the timing breakdown and log its summary."""
        timings = OptimizationTimings(
            signal_generation_s=t_signals - t_start,
            backtesting_s=t_backtest - t_signals,
            trade_extraction_s=0.0,  # Included in backtesting time
            metrics_calculation_s=t_metrics - t_position,
            position_sizing_s=t_position - t_backtest,
            total_s=t_metrics - t_start,
        )
        validation_logger.log_progress(
            f"Optimization completed in {timings.total_s:.2f}s — "
            f"bottleneck: {timings.bottleneck} ({timings.bottleneck_pct:.0f}%)"
        )
        if self.verbose:
            validation_logger.log_progress(f"\n{timings.summary(n_params=total_params, n_bars=n_bars)}")
        return timings

    @staticmethod
    def _empty_batch_result(objective_metric: MetricType) -> OptimizationResult:
        """Failure result for a batch run that produced no rows."""
        return OptimizationResult(
            best_params={},
            best_metric_value=objective_metric.worst_value,
            best_signals=None,
            best_backtest_result=None,
            best_strategy_returns=None,
            optimization_success=False,
            n_evaluations=0,
            objective_metric=objective_metric.value,
            error="No valid results generated in batch processing",
        )

    @staticmethod
    def _build_batch_result(
        objective_metric: MetricType,
        results_df: pd.DataFrame,
        best_result: pd.Series,
        assembly: _BatchAssembly,
        best_strategy_returns: Optional[pd.Series],
        timings: OptimizationTimings,
        deflated_sharpe: Optional[DeflatedSharpeResult],
        min_btl: Optional[MinBtlResult],
        participation_ratio_result: Optional[ParticipationRatioResult],
    ) -> OptimizationResult:
        """Package the successful batch run into an OptimizationResult."""
        return OptimizationResult(
            best_params=best_result["params"],
            best_metric_value=float(best_result[objective_metric.value]),
            best_signals=assembly.best_signals,
            best_backtest_result=None,  # Would need reconstruction for full compatibility
            best_strategy_returns=best_strategy_returns,
            optimization_success=True,
            n_evaluations=len(results_df),
            objective_metric=objective_metric.value,
            error=None,
            all_results=results_df.sort_values(
                by=objective_metric.value, ascending=not objective_metric.higher_is_better
            ).reset_index(drop=True),
            timings=timings,
            n_filtered_by_min_trades=assembly.insufficient_trades_count,
            deflated_sharpe=deflated_sharpe,
            min_btl=min_btl,
            participation_ratio=participation_ratio_result,
        )

    def _run_batch_optimization(
        self,
        param_combinations: List[Dict[str, Any]],
        metrics_to_calculate: List[MetricType],
        objective_metric: MetricType,
        use_permutations: bool,
        confidence: float,
        error: float,
        periods_per_year: int,
        ruin_threshold: float,
        data: OHLCData,
        min_trades_for_metric: int = 0,
    ) -> OptimizationResult:
        """
        Run optimization using vectorized batch processing for improved performance.

        This is the core vectorized implementation that provides significant speedup
        for large parameter spaces by batching signal generation, backtesting, and
        position sizing calculations.

        Args:
            param_combinations: List of parameter dictionaries to test
            metrics_to_calculate: List of metrics to calculate
            objective_metric: Metric to optimize for
            use_permutations: Whether to use permutation-based risk calculations
            confidence: Confidence level for permutation calculations
            error: Error margin for Monte Carlo simulations
            periods_per_year: Number of periods per year for annualization
            ruin_threshold: Ruin threshold for risk calculations

        Returns:
            GridSearchResult with optimization results
        """
        t_start = time.perf_counter()

        # Step 1: Batch signal generation (vectorized when possible)
        all_signals = self._generate_signals_batch(param_combinations, data)
        t_signals = time.perf_counter()

        # Step 2: Batch backtesting
        all_trade_returns = self._run_batch_backtests(all_signals, data)
        t_backtest = time.perf_counter()

        # Step 3: Batch position sizing and metrics (the big speedup from Phase 1!)
        vince_results = self._compute_batch_vince_results(
            all_trade_returns, use_permutations, confidence, error, periods_per_year, ruin_threshold, data
        )
        t_position = time.perf_counter()

        # Step 4: Assemble results
        total_params = len(param_combinations)
        assembly = self._assemble_batch_results(
            param_combinations,
            all_signals,
            all_trade_returns,
            vince_results,
            metrics_to_calculate,
            objective_metric,
            use_permutations,
            periods_per_year,
            min_trades_for_metric,
            data,
        )
        self._log_batch_statistics(assembly, total_params, min_trades_for_metric)
        if not assembly.results:
            return self._empty_batch_result(objective_metric)

        results_df = pd.DataFrame(assembly.results)
        best_result = self._select_best_result(results_df, objective_metric)

        # Get strategy returns directly from the best backtest (reuse calculated returns)
        log_returns = data.compute_log_returns()
        best_signals = assembly.best_signals
        best_strategy_returns = best_signals * log_returns if best_signals is not None else None

        deflated_sharpe, min_btl = self._compute_deflation_diagnostics(
            results_df, all_trade_returns, objective_metric, len(assembly.results)
        )
        participation_ratio_result = None
        # N_eff (D5): participation ratio of the grid's per-bar returns matrix
        # (all_signals is T_bars x N_trials; multiplying by log_returns gives the
        # per-bar strategy return of every trial). log_returns.diff().dropna()
        # drops the first bar, so reindex to its (shorter) index before the raw
        # numpy multiply -- log_returns.index is always a subset of all_signals'.
        # Degenerate (never-triggering) columns are excluded -- a constant-zero
        # column has undefined correlation and carries no independent information.
        aligned_signals = all_signals.reindex(log_returns.index)
        grid_returns = aligned_signals.to_numpy(dtype=float) * log_returns.to_numpy(dtype=float)[:, None]
        active_columns = np.std(grid_returns, axis=0, ddof=1) > 0
        if int(active_columns.sum()) >= 2:
            grid_correlation = np.corrcoef(grid_returns[:, active_columns], rowvar=False)
            participation_ratio_result = participation_ratio(grid_correlation)
            # T-1 bound: T is the number of rows fed into corrcoef above
            # (grid_returns.shape[0]), i.e. the length of log_returns, NOT the
            # bar count in data.data (which is one longer, since
            # compute_log_returns() drops the first bar via diff().dropna()).
            # Deriving the bound from grid_returns.shape[0] keeps it tied to
            # the matrix actually passed to corrcoef so it can never drift.
            t_obs = grid_returns.shape[0]
            assert participation_ratio_result.n_eff <= (t_obs - 1) + 1e-6, (
                f"N_eff={participation_ratio_result.n_eff:.4f} exceeded the T-1={t_obs - 1} "
                "invariant -- by Cauchy-Schwarz this can never bind, so the grid correlation "
                "matrix construction above is likely wrong"
            )

        t_metrics = time.perf_counter()

        timings = self._build_timings(
            t_start, t_signals, t_backtest, t_position, t_metrics, total_params, len(data.data)
        )
        return self._build_batch_result(
            objective_metric,
            results_df,
            best_result,
            assembly,
            best_strategy_returns,
            timings,
            deflated_sharpe,
            min_btl,
            participation_ratio_result,
        )

    def optimize(
        self,
        data: OHLCData,
        metrics_to_calculate: Optional[List[MetricType]] = None,
        use_permutations: bool = False,
        confidence: float = 0.95,
        error: float = 0.01,
        periods_per_year: int = 365,
        ruin_threshold: float = 0.5,
        min_trades_for_metric: int = 0,
    ) -> OptimizationResult:
        """
        Optimize strategy parameters on the given data using grid search.

        Args:
            data: OHLC data to optimize on
            metrics_to_calculate: List of metrics to calculate (defaults to objective_metric)
            use_permutations: If True, use Monte Carlo permutations for drawdown calculations
            confidence: Confidence level for permutation-based calculations
            error: Error margin for Monte Carlo simulation
            periods_per_year: Number of periods per year for annualization
            ruin_threshold: Ruin threshold for vince_drawdown_risk
            min_trades_for_metric: Minimum trade count for reliable metric calculation.
                Parameter sets with fewer trades get -inf. Used during permutation testing
                to filter out low-trade strategies that produce inflated Sharpe ratios.

        Returns:
            OptimizationResult: Results containing the best parameters and performance metrics
        """
        if metrics_to_calculate is None:
            metrics_to_calculate = [MetricType.SHARPE_RATIO]

        # Ensure objective metric is always calculated
        if self.objective_metric not in metrics_to_calculate:
            metrics_to_calculate = [self.objective_metric] + metrics_to_calculate

        # Ensure data is in price space for strategy compatibility
        data = data.to_price_space() if data.is_log_space else data

        param_combinations = self._generate_param_combinations(self.param_grid)

        if not param_combinations:
            return OptimizationResult(
                best_params={},
                best_metric_value=self.objective_metric.worst_value,
                best_signals=None,
                best_backtest_result=None,
                best_strategy_returns=None,
                optimization_success=False,
                n_evaluations=0,
                objective_metric=self.objective_metric.value,
                error="Empty parameter grid",
            )

        if use_permutations:
            validation_logger.log_decision("metrics", "permutation-based", f"confidence={confidence:.0%}")
        else:
            validation_logger.log_decision("metrics", "standard", "standard metric calculation")

        # Choose optimization method based on parameter space size
        # Use vectorized batch processing for significant speedup
        validation_logger.log_decision("processing", "vectorized", f">{100} combinations")
        return self._run_batch_optimization(
            param_combinations,
            metrics_to_calculate,
            self.objective_metric,
            use_permutations,
            confidence,
            error,
            periods_per_year,
            ruin_threshold,
            data,
            min_trades_for_metric,
        )

    def optimize_multiple(self, datasets: List[OHLCData], **kwargs) -> List[OptimizationResult]:
        """
        Optimized batch processing for multiple datasets (e.g., permutation testing).

        Overrides the base class to provide intelligent batch processing for grid search.
        Uses chunking and parallel processing when beneficial.
        Automatically suppresses per-param verbose output during batch runs.

        Args:
            datasets: List of OHLC datasets to optimize on
            **kwargs: Additional arguments passed to optimize()

        Returns:
            List of OptimizationResult objects, one per dataset
        """
        n_datasets = len(datasets)
        param_combinations = self._generate_param_combinations(self.param_grid)
        n_combinations = len(param_combinations)

        # Suppress per-param verbose output during batch runs
        original_verbose = self.verbose
        self.verbose = False
        # Also suppress strategy-level verbose output
        setattr(self.strategy_class, "_batch_verbose", False)

        try:
            # Determine processing strategy based on total workload
            total_optimizations = n_datasets * n_combinations

            if total_optimizations > 10000:  # Large workload: use chunked processing
                validation_logger.log_decision(
                    "batch_processing",
                    "chunked",
                    f"{n_datasets} datasets × {n_combinations} parameters = {total_optimizations:,} total optimizations",
                )
                results = self._optimize_multiple_chunked(datasets, **kwargs)

            elif n_datasets > 20:  # Medium workload: parallel processing
                validation_logger.log_decision(
                    "batch_processing", "parallel", f"{n_datasets} datasets, {n_combinations} parameters each"
                )
                results = self._optimize_multiple_parallel(datasets, **kwargs)

            else:  # Small workload: sequential processing
                validation_logger.log_decision(
                    "batch_processing", "sequential", f"{n_datasets} datasets, {n_combinations} parameters each"
                )
                results = super().optimize_multiple(datasets, **kwargs)

            # Log batch summary (exclude -inf from avg/max to avoid misleading stats)
            successful = [r for r in results if r.optimization_success]
            finite_metrics = [r.best_metric_value for r in successful if np.isfinite(r.best_metric_value)]
            avg_metric = np.mean(finite_metrics) if finite_metrics else 0.0
            max_metric = (max if self.objective_metric.higher_is_better else min)(finite_metrics, default=0.0)

            # Aggregate timing from individual results
            timed_results = [r for r in results if r.timings is not None]
            total_time = sum(r.timings.total_s for r in timed_results) if timed_results else 0.0

            validation_logger.log_progress(
                f"Batch complete: {len(successful)}/{len(results)} successful, "
                f"best {self.objective_metric.value}={max_metric:.4f}, "
                f"avg={avg_metric:.4f}, "
                f"total compute time={total_time:.1f}s"
            )

            return results
        finally:
            self.verbose = original_verbose
            setattr(self.strategy_class, "_batch_verbose", True)

    def _optimize_multiple_chunked(
        self, datasets: List[OHLCData], chunk_size: int = 10, **kwargs
    ) -> List[OptimizationResult]:
        """
        Process multiple datasets in chunks to manage memory usage.

        Args:
            datasets: List of datasets to optimize
            chunk_size: Number of datasets to process per chunk
            **kwargs: Additional arguments for optimize()

        Returns:
            List of optimization results
        """
        all_results = []
        n_datasets = len(datasets)

        for chunk_start in range(0, n_datasets, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_datasets)
            chunk_datasets = datasets[chunk_start:chunk_end]

            validation_logger.log_progress(
                f"Processing chunk {chunk_start // chunk_size + 1}/{(n_datasets + chunk_size - 1) // chunk_size}: datasets {chunk_start + 1}-{chunk_end}"
            )

            # Process chunk using parallel method
            chunk_results = self._optimize_multiple_parallel(chunk_datasets, **kwargs)
            all_results.extend(chunk_results)

        return all_results

    def _optimize_multiple_parallel(self, datasets: List[OHLCData], **kwargs) -> List[OptimizationResult]:
        """
        Process multiple datasets in parallel using ProcessPoolExecutor.

        Falls back to sequential processing if parallelism fails (e.g. pickling issues).

        Args:
            datasets: List of datasets to optimize
            **kwargs: Additional arguments for optimize()

        Returns:
            List of optimization results
        """
        n_datasets = len(datasets)
        max_workers = min(n_datasets, os.cpu_count() or 4)

        try:
            return self._run_parallel(datasets, max_workers, **kwargs)
        except (BrokenProcessPool, pickle.PicklingError, OSError) as e:
            # Intended: a pool that cannot start or ship its inputs falls back to the
            # sequential run, which computes the identical results (only slower).
            validation_logger.log_operation(f"Parallel execution failed ({e}), falling back to sequential")
            return self._run_sequential(datasets, **kwargs)

    def _run_parallel(self, datasets: List[OHLCData], max_workers: int, **kwargs) -> List[OptimizationResult]:
        """Execute optimization across datasets using process-based parallelism."""
        n_datasets = len(datasets)
        _failed = OptimizationResult(
            best_params={},
            best_metric_value=self.objective_metric.worst_value,
            best_signals=None,
            best_backtest_result=None,
            best_strategy_returns=None,
            optimization_success=False,
            n_evaluations=0,
            objective_metric=self.objective_metric.value,
            error="Not completed",
        )
        results: List[OptimizationResult] = [_failed] * n_datasets
        log_interval = max(1, n_datasets // 10)

        validation_logger.log_progress(f"Parallel optimization: {n_datasets} datasets, {max_workers} workers")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {executor.submit(self.optimize, data, **kwargs): i for i, data in enumerate(datasets)}
            completed = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    # Intended: recorded on the dataset's result (error text,
                    # optimization_success=False), never silently dropped.
                    results[idx] = OptimizationResult(
                        best_params={},
                        best_metric_value=self.objective_metric.worst_value,
                        best_signals=None,
                        best_backtest_result=None,
                        best_strategy_returns=None,
                        optimization_success=False,
                        n_evaluations=0,
                        objective_metric=self.objective_metric.value,
                        error=f"Dataset {idx} optimization failed: {e}",
                    )
                    validation_logger.log_operation(f"Dataset {idx} failed", str(e))
                completed += 1
                if completed % log_interval == 0:
                    validation_logger.log_progress(f"Parallel: {completed}/{n_datasets} ({completed / n_datasets:.0%})")

        successful_count = sum(1 for r in results if r.optimization_success)
        successful_metrics = [r.best_metric_value for r in results if r.optimization_success]
        best_metric = (
            (max if self.objective_metric.higher_is_better else min)(successful_metrics)
            if successful_metrics
            else self.objective_metric.worst_value
        )
        validation_logger.log_progress(
            f"Parallel complete: {successful_count}/{n_datasets} successful, "
            f"best {self.objective_metric.value}={best_metric:.4f}"
        )
        return results

    def _run_sequential(self, datasets: List[OHLCData], **kwargs) -> List[OptimizationResult]:
        """Sequential fallback for when parallel execution is not possible."""
        results = []
        n_datasets = len(datasets)
        log_interval = max(1, n_datasets // 10)

        for i, data in enumerate(datasets):
            if i > 0 and i % log_interval == 0:
                successful_count = sum(1 for r in results if r.optimization_success)
                validation_logger.log_progress(
                    f"Sequential {i}/{n_datasets} ({i / n_datasets:.0%}) — {successful_count} successful"
                )
            try:
                result = self.optimize(data, **kwargs)
                results.append(result)
            except Exception as e:
                # Intended: recorded on the dataset's result (error text,
                # optimization_success=False), never silently dropped.
                results.append(
                    OptimizationResult(
                        best_params={},
                        best_metric_value=self.objective_metric.worst_value,
                        best_signals=None,
                        best_backtest_result=None,
                        best_strategy_returns=None,
                        optimization_success=False,
                        n_evaluations=0,
                        objective_metric=self.objective_metric.value,
                        error=f"Dataset {i} optimization failed: {e}",
                    )
                )
                validation_logger.log_operation(f"Dataset {i} failed", str(e))

        successful_count = sum(1 for r in results if r.optimization_success)
        successful_metrics = [r.best_metric_value for r in results if r.optimization_success]
        best_metric = (
            (max if self.objective_metric.higher_is_better else min)(successful_metrics)
            if successful_metrics
            else self.objective_metric.worst_value
        )
        validation_logger.log_progress(
            f"Sequential complete: {successful_count}/{n_datasets} successful, "
            f"best {self.objective_metric.value}={best_metric:.4f}"
        )
        return results
