"""
Strategy Optimization Module

This module provides tools for optimizing the parameters of trading strategies.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Type, Union
import pandas as pd
import numpy as np
from itertools import product

from .strategies import Strategy
from .backtest import Backtester
from .metrics import calculate_performance_metrics, compute_lsm_metrics, simulate_equity_curve
from .position_sizing import vince_drawdown_risk  # Phase 1 integration
from ..preprocessing import OHLCData, create_ohlc_data
from .result_types.optimization_results import OptimizationResult
from ..preprocessing import MetricType
from ..logger_instance import validation_logger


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
        objective_metric: MetricType = MetricType.ROMAD,
        random_state: int = None
    ):
        """
        Initialize base optimizer.
        
        Args:
            strategy_class: Strategy class to optimize
            backtester: Backtester instance for performance evaluation
            objective_metric: Metric to optimize for
            random_state: Random seed for reproducibility
        """
            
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
                # Create failed result
                failed_result = OptimizationResult(
                    best_params={},
                    best_metric_value=-np.inf,
                    best_signals=None,
                    best_backtest_result=None,
                    best_log_returns=None,
                    optimization_success=False,
                    n_evaluations=0,
                    objective_metric=self.objective_metric.value,
                    error=str(e)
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
        objective_metric: MetricType = MetricType.ROMAD,
        gpu_batch_size: int = 1000,      # GPU batch configuration
        gpu_memory_gb: float = 8.0,      # GPU memory limit
        random_state: int = None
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
        
        # GPU acceleration parameters
        self.gpu_batch_size = gpu_batch_size
        self.gpu_memory_gb = gpu_memory_gb
    
    def get_id(self) -> str:
        """
        Get unique identifier for grid search optimizer configuration.
        
        Returns:
            String identifier including param grid and optimizer settings
        """
        import hashlib
        import json
        
        # Create a deterministic representation of the parameter grid
        param_grid_str = json.dumps(self.param_grid, sort_keys=True)
        
        # Include optimizer-specific settings
        config_dict = {
            'optimizer_type': 'grid_search',
            'param_grid': param_grid_str,
            'objective_metric': self.objective_metric.value,
            'gpu_batch_size': self.gpu_batch_size,
            'gpu_memory_gb': self.gpu_memory_gb,
            'random_state': self.random_state
        }
        
        config_str = json.dumps(config_dict, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:12]
    

    def _generate_param_combinations(self, param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        """Generates a list of all parameter combinations from a grid."""
        keys = param_grid.keys()
        values = param_grid.values()
        return [dict(zip(keys, v)) for v in product(*values)]
    
    def _generate_signals_batch(self, param_combinations: List[Dict[str, Any]], data: OHLCData) -> List[pd.Series]:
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
            # Create a temporary strategy instance for batch processing
            temp_strategy = self.strategy_class(param_combinations[0] if param_combinations else {})
            
            # Use the strategy's vectorized batch method for optimal performance
            signals_list = temp_strategy.generate_signals_batch(data, param_combinations)
            
            validation_logger.log_operation(f"Used vectorized signal generation for {len(param_combinations)} parameter sets")
            return signals_list
            
        except Exception as e:
            print(f"⚠️  Vectorized signal generation failed ({e}), falling back to sequential processing...")
            raise e
    
    def _run_batch_backtests(self, signals_list: List[pd.Series], data: OHLCData) -> List[np.ndarray]:
        """
        Run backtests for multiple signal series using batch processing.
        
        Args:
            signals_list: List of signal series
            data: OHLC data to use for backtesting
            
        Returns:
            List of trade returns arrays (one per signal series)
        """
        log_returns = data.compute_log_returns()
        trade_returns_list = []
        
        for i, signals in enumerate(signals_list):
            try:
                # Run backtest for this signal series
                backtest_result = self.backtester.run_backtest(signals, log_returns)
                
                # Extract trade returns
                trade_returns = backtest_result.trade_returns
                if trade_returns is None or len(trade_returns) == 0:
                    # No trades generated - use empty array
                    trade_returns_array = np.array([])
                else:
                    trade_returns_array = np.array(trade_returns)
                
                trade_returns_list.append(trade_returns_array)
                
            except Exception as e:
                print(f"Skipping backtest {i}: {e}")
                # Add empty array to maintain index alignment
                trade_returns_list.append(np.array([]))
        
        return trade_returns_list
    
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
        data: OHLCData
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
        # Step 1: Batch signal generation (vectorized when possible)
        all_signals = self._generate_signals_batch(param_combinations, data)
        
        # Step 2: Batch backtesting
        all_trade_returns = self._run_batch_backtests(all_signals, data)
        
        # Step 3: Batch position sizing and metrics (the big speedup from Phase 1!)
        if use_permutations and any(len(tr) > 0 for tr in all_trade_returns):
            # Use vectorized vince_drawdown_risk for massive speedup
            non_empty_returns = [tr for tr in all_trade_returns if len(tr) > 0]
            if non_empty_returns:
                print(f"🎮 Using GPU-accelerated position sizing for {len(non_empty_returns)} valid strategy results...")
                vince_results = vince_drawdown_risk(
                    non_empty_returns,
                    confidence=confidence,
                    error=error,
                    periods_per_year=periods_per_year,
                    ruin_threshold=ruin_threshold,
                    gpu_batch_size=self.gpu_batch_size,
                    gpu_memory_gb=self.gpu_memory_gb
                )
        
        # Step 4: Assemble results
        results = []
        best_signals = None
        best_backtest_result = None
        best_log_returns = None
        best_metric = -np.inf
        vince_idx = 0  # Index for vince_results
        
        for i, params in enumerate(param_combinations):
            try:
                trade_returns_array = all_trade_returns[i]
                
                if len(trade_returns_array) == 0:
                    # No trades generated
                    print(f"   ⚠️  Parameter set {i+1}: No trades generated with params {params}")
                    metrics_dict = {
                        'romad': -np.inf, 
                        'total_return': -np.inf, 
                        'sharpe_ratio': -np.inf, 
                        'n_trades': 0
                    }
                else:
                    if use_permutations:
                        # Use results from vectorized position sizing
                        vince_result = vince_results[vince_idx]
                        vince_idx += 1
                        
                        # Calculate additional metrics for compatibility
                        f_optimization = 1.0
                        largest_log_loss = float(-np.min(trade_returns_array)) if np.min(trade_returns_array) < 0 else 1.0
                        
                        # Build metrics dictionary using vince results
                        metrics_dict = {
                            'f_fraction': f_optimization,
                            'largest_log_loss': largest_log_loss,
                            'n_trades': len(trade_returns_array),
                            'max_drawdown': vince_result.max_dd,
                            'romad': vince_result.rrr if not np.isnan(vince_result.rrr) else -np.inf,
                            'car': vince_result.car,
                            'total_return': np.exp(np.sum(trade_returns_array)) - 1,
                            'sharpe_ratio': np.mean(trade_returns_array) / np.std(trade_returns_array) if np.std(trade_returns_array) > 0 else 0
                        }
                    else:
                        # Calculate only specified metrics (non-permutation mode)
                        base_metrics = {}
                        for metric_type in metrics_to_calculate:
                            try:
                                base_metrics[metric_type.value] = calculate_performance_metrics(
                                    trade_returns_array, metric_type, 'log'
                                )
                            except Exception as e:
                                print(f"   Warning: Failed to calculate {metric_type.value}: {e}")
                                base_metrics[metric_type.value] = -np.inf
                        
                        base_metrics['n_trades'] = len(trade_returns_array)
                        metrics_dict = base_metrics
                
                # Store results for this parameter set
                results.append({
                    'params': params,
                    **metrics_dict
                })
                
                # Track best result for caching
                current_metric_value = metrics_dict.get(objective_metric.value, -np.inf)
                if current_metric_value > best_metric:
                    best_metric = current_metric_value
                    best_signals = all_signals[i].copy()
                    # Note: best_backtest_result would need to be reconstructed for full compatibility
                    
            except Exception as e:
                print(f"   Skipping result assembly for params {i} {params}: {e}")
                continue
        
        # Assemble final result
        if not results:
            return OptimizationResult(
                best_params={},
                best_metric_value=-np.inf,
                best_signals=None,
                best_backtest_result=None,
                best_log_returns=None,
                optimization_success=False,
                n_evaluations=0,
                objective_metric=objective_metric.value,
                error="No valid results generated in batch processing"
            )
        
        results_df = pd.DataFrame(results)
        best_result = results_df.loc[results_df[objective_metric.value].idxmax()]
        
        return OptimizationResult(
            best_params=best_result['params'],
            best_metric_value=float(best_result[objective_metric.value]),
            best_signals=best_signals,
            best_backtest_result=None,  # Would need reconstruction for full compatibility
            best_log_returns=data.compute_log_returns(),
            optimization_success=True,
            n_evaluations=len(results),
            objective_metric=objective_metric.value,
            error=None,
            all_results=results_df.sort_values(by=objective_metric.value, ascending=False).reset_index(drop=True)
        )

    def optimize(
        self,
        data: OHLCData,
        metrics_to_calculate: List[MetricType] = None,
        use_permutations: bool = False,
        confidence: float = 0.95,
        error: float = 0.01,
        periods_per_year: int = 365,
        ruin_threshold: float = 0.5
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

        Returns:
            OptimizationResult: Results containing the best parameters and performance metrics
        """
        # Ensure data is in price space for strategy compatibility
        data = data.to_price_space() if data.is_log_space else data
        
        # Default metrics to calculate
        if metrics_to_calculate is None:
            metrics_to_calculate = [self.objective_metric]
            
        param_combinations = self._generate_param_combinations(self.param_grid)
        n_combinations = len(param_combinations)
        
        if use_permutations:
            validation_logger.log_decision("metrics", "permutation-based", f"confidence={confidence:.0%}")
        else:
            validation_logger.log_decision("metrics", "standard", "standard metric calculation")
        
        # Choose optimization method based on parameter space size
        if n_combinations > 100:
            # Use vectorized batch processing for significant speedup
            validation_logger.log_decision("processing", "vectorized", f">{100} combinations")
            return self._run_batch_optimization(
                param_combinations, metrics_to_calculate, self.objective_metric,
                use_permutations, confidence, error, periods_per_year, ruin_threshold,
                data
            )
        else:
            # Use sequential processing for small parameter spaces (no overhead)
            validation_logger.log_decision("processing", "sequential", f"<= {100} combinations")
        
        # Sequential processing (original implementation)
        results = []
        results_error = None
        
        # Cache best result details for optimization
        best_signals = None
        best_backtest_result = None
        best_log_returns = None
        best_metric = -np.inf

        for params in param_combinations:
            try:
                # 1. Initialize strategy with current parameter set
                strategy = self.strategy_class(params)
                
                # 2. Generate signals using the OHLCData
                signals = strategy.generate_signals(data)

                # 3. Run backtest using log returns (not close prices)
                log_returns = data.compute_log_returns()
                backtest_result = self.backtester.run_backtest(signals, log_returns)
                
                # 4. Check for trades and calculate objective metric
                trade_returns = backtest_result.trade_returns
                if trade_returns is None or len(trade_returns) == 0:
                    # No trades generated
                    metrics_dict = {'romad': -np.inf, 'total_return': -np.inf, 'sharpe_ratio': -np.inf, 'n_trades': 0}
                else:
                    # Calculate metrics using current approach
                    trade_returns_array = np.array(trade_returns)
                    
                    if use_permutations:
                        # Enhanced LSM metrics with permutation-based risk calculation
                        # For optimization: f=1.0 (full capital allocation)
                        f_optimization = 1.0
                        largest_log_loss = float(-np.min(trade_returns_array)) if np.min(trade_returns_array) < 0 else 1.0
                        
                        # Generate equity curve for metric calculation
                        print(f"Trade returns array: {trade_returns_array}")
                        print(f"F optimization: {f_optimization}")
                        print(f"Largest log loss: {largest_log_loss}")

                        metrics_result = compute_lsm_metrics(
                            log_returns_array=trade_returns_array,
                            f=f_optimization,
                            largest_log_loss=largest_log_loss,
                            use_permutations=True,
                            confidence=confidence,
                            error=error,
                            periods_per_year=periods_per_year,
                            ruin_threshold=ruin_threshold
                        )
                        
                        # Convert LSMMetricsResult to dictionary for storage
                        metrics_dict = {
                            'f_fraction': metrics_result.f_fraction,
                            'largest_log_loss': metrics_result.largest_log_loss,
                            'n_trades': metrics_result.n_trades,
                            'hpr_mean': metrics_result.hpr_mean,
                            'ghpr': metrics_result.ghpr,
                            'twr': metrics_result.twr,
                            'egm': metrics_result.egm,
                            'max_drawdown': metrics_result.max_drawdown,
                            'romad': metrics_result.romad,
                            'profit_factor': metrics_result.profit_factor,
                            'sharpe_ratio': metrics_result.sharpe_ratio,
                            'total_return': metrics_result.total_return
                        }
                    else:
                        # Calculate only the specified metrics
                        base_metrics = {}
                        for metric_type in metrics_to_calculate:
                            try:
                                base_metrics[metric_type.value] = calculate_performance_metrics(trade_returns_array, metric_type, 'log')
                            except Exception as e:
                                print(f"   Warning: Failed to calculate {metric_type.value}: {e}")
                                base_metrics[metric_type.value] = -np.inf
                        
                        base_metrics['n_trades'] = len(trade_returns)
                        metrics_dict = base_metrics

                # 5. Store results for this parameter set
                results.append({
                    'params': params,
                    **metrics_dict
                })
                
                # Cache the best result details (OPTIMIZATION: avoid recomputation)
                current_metric_value = metrics_dict.get(self.objective_metric.value, -np.inf)
                if current_metric_value > best_metric:
                    best_metric = current_metric_value
                    best_signals = signals.copy()
                    best_backtest_result = backtest_result.copy()
                    best_log_returns = log_returns.copy()

            except Exception as e:
                print(f"   Skipping params {params} due to error: {e}")
                continue

        if not results:
            results_error = 'No valid results were generated for any parameter set.'


        results_df = pd.DataFrame(results)
        if self.objective_metric.value not in results_df.columns:
            results_error = f"Objective metric '{self.objective_metric.value}' not found in results. Available metrics: {list(results_df.columns)}"

        if results_error is not None:
            return OptimizationResult(
                best_params={},
                best_metric_value=-np.inf,
                best_signals=None,
                best_backtest_result=None,
                best_log_returns=None,
                optimization_success=False,
                n_evaluations=0,
                objective_metric=self.objective_metric.value,
                error=results_error
            )

        best_result = results_df.loc[results_df[self.objective_metric.value].idxmax()]
        
        # Extract values with explicit type conversion
        best_params_value = best_result['params']
        best_metric_value_raw = best_result[self.objective_metric.value]

        return OptimizationResult(
            best_params=best_params_value if isinstance(best_params_value, dict) else dict(best_params_value),
            best_metric_value=np.float64(best_metric_value_raw).item(),  # Convert to Python float
            best_signals=best_signals,
            best_backtest_result=best_backtest_result,
            best_log_returns=best_log_returns,
            optimization_success=True,
            n_evaluations=len(results),
            objective_metric=self.objective_metric.value,
            error=None,
            all_results=results_df.sort_values(by=self.objective_metric.value, ascending=False).reset_index(drop=True)
        )
    
    def optimize_multiple(self, datasets: List[OHLCData], **kwargs) -> List[OptimizationResult]:
        """
        Optimized batch processing for multiple datasets (e.g., permutation testing).
        
        Overrides the base class to provide intelligent batch processing for grid search.
        Uses chunking and parallel processing when beneficial.
        
        Args:
            datasets: List of OHLC datasets to optimize on
            **kwargs: Additional arguments passed to optimize()
            
        Returns:
            List of OptimizationResult objects, one per dataset
        """
        n_datasets = len(datasets)
        param_combinations = self._generate_param_combinations(self.param_grid)
        n_combinations = len(param_combinations)
        
        # Determine processing strategy based on total workload
        total_optimizations = n_datasets * n_combinations
        
        if total_optimizations > 10000:  # Large workload: use chunked processing
            validation_logger.log_decision(
                "batch_processing", "chunked", 
                f"{n_datasets} datasets × {n_combinations} parameters = {total_optimizations:,} total optimizations"
            )
            return self._optimize_multiple_chunked(datasets, **kwargs)
        
        elif n_datasets > 20:  # Medium workload: parallel processing
            validation_logger.log_decision(
                "batch_processing", "parallel", 
                f"{n_datasets} datasets, {n_combinations} parameters each"
            )
            return self._optimize_multiple_parallel(datasets, **kwargs)
        
        else:  # Small workload: sequential processing
            validation_logger.log_decision(
                "batch_processing", "sequential", 
                f"{n_datasets} datasets, {n_combinations} parameters each"
            )
            return super().optimize_multiple(datasets, **kwargs)
    
    def _optimize_multiple_chunked(self, datasets: List[OHLCData], chunk_size: int = 10, **kwargs) -> List[OptimizationResult]:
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
                f"Processing chunk {chunk_start//chunk_size + 1}/{(n_datasets + chunk_size - 1)//chunk_size}: datasets {chunk_start+1}-{chunk_end}"
            )
            
            # Process chunk using parallel method
            chunk_results = self._optimize_multiple_parallel(chunk_datasets, **kwargs)
            all_results.extend(chunk_results)
        
        return all_results
    
    def _optimize_multiple_parallel(self, datasets: List[OHLCData], **kwargs) -> List[OptimizationResult]:
        """
        Process multiple datasets with optimized parallel-like processing.
        
        For now, this is still sequential but with optimized progress reporting.
        Future enhancement: actual parallel processing using multiprocessing.
        
        Args:
            datasets: List of datasets to optimize
            **kwargs: Additional arguments for optimize()
            
        Returns:
            List of optimization results
        """
        results = []
        n_datasets = len(datasets)
        
        for i, data in enumerate(datasets):
            if i > 0 and i % 10 == 0:
                validation_logger.log_progress(f"Processed {i}/{n_datasets} datasets ({i/n_datasets:.1%})")
            
            try:
                result = self.optimize(data, **kwargs)
                results.append(result)
            except Exception as e:
                # Create failed result
                failed_result = OptimizationResult(
                    best_params={},
                    best_metric_value=-np.inf,
                    best_signals=None,
                    best_backtest_result=None,
                    best_log_returns=None,
                    optimization_success=False,
                    n_evaluations=0,
                    objective_metric=self.objective_metric.value,
                    error=f"Dataset {i} optimization failed: {e}"
                )
                results.append(failed_result)
                validation_logger.log_operation(f"Dataset {i} failed", str(e))
        
        successful_count = sum(1 for r in results if r.optimization_success)
        validation_logger.log_progress(f"Completed: {successful_count}/{n_datasets} successful optimizations")
        
        return results 