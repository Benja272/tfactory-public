"""
Strategy Optimization Module

This module provides tools for optimizing the parameters of trading strategies.
"""
from typing import Dict, Any, List, Type, Union
import pandas as pd
import numpy as np
from itertools import product

from .strategies import Strategy
from .backtest import Backtester
from .metrics import calculate_performance_metrics, compute_lsm_metrics, simulate_equity_curve
from .position_sizing import vince_drawdown_risk  # Phase 1 integration
from ..preprocessing import OHLCData, create_ohlc_data
from .result_types.optimization_results import GridSearchResult
from ..preprocessing import MetricType
from ..logger_instance import validation_logger


class StrategyOptimizer:
    """
    Orchestrates strategy parameter optimization using grid search.
    
    Now uses OHLCData for type safety and optimal performance.
    """

    def __init__(
        self, 
        strategy_class: Type[Strategy], 
        data: OHLCData, 
        backtester: Backtester,
        gpu_batch_size: int = 1000,      # NEW: GPU batch configuration
        gpu_memory_gb: float = 8.0       # NEW: GPU memory limit
    ):
        """
        Initializes the StrategyOptimizer with vectorized batch processing capabilities.

        Args:
            strategy_class (Type[Strategy]): The strategy class to be optimized.
            data (OHLCData): Historical OHLC data for backtesting as OHLCData object.
            backtester (Backtester): An instance of the Backtester class.
            gpu_batch_size (int): Size of batches for GPU processing (Phase 1 integration)
            gpu_memory_gb (float): Available GPU memory in GB for optimization
        """
        if not issubclass(strategy_class, Strategy):
            raise TypeError("strategy_class must be a subclass of Strategy.")
        self.strategy_class = strategy_class
        
        # Ensure data is in price space for strategy compatibility
        # Most strategies expect price space for calculations
        self.data = data.to_price_space() if data.is_log_space else data
        
        # Store original OHLCData for potential future optimizations
        self._ohlc_data = data
        
        self.backtester = backtester
        
        # NEW: GPU acceleration parameters
        self.gpu_batch_size = gpu_batch_size
        self.gpu_memory_gb = gpu_memory_gb
    
    @classmethod
    def from_dataframe(
        cls,
        strategy_class: Type[Strategy],
        data: pd.DataFrame,
        backtester: Backtester,
        symbol: str = "UNKNOWN",
        timeframe: str = "1d"
    ) -> 'StrategyOptimizer':
        """
        Create StrategyOptimizer from DataFrame (backward compatibility).
        
        Args:
            strategy_class: The strategy class to be optimized
            data: Historical OHLC DataFrame
            backtester: An instance of the Backtester class
            symbol: Symbol name for OHLCData creation
            timeframe: Data timeframe for OHLCData creation
            
        Returns:
            StrategyOptimizer instance with OHLCData
        """
        # Convert DataFrame to OHLCData for optimal performance
        ohlc_data = create_ohlc_data(data, symbol, timeframe, log_space=False)  # Start in price space
        
        return cls(
            strategy_class=strategy_class,
            data=ohlc_data,
            backtester=backtester,
            gpu_batch_size=1000,  # Default GPU batch size
            gpu_memory_gb=8.0     # Default GPU memory
        )

    def _generate_param_combinations(self, param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        """Generates a list of all parameter combinations from a grid."""
        keys = param_grid.keys()
        values = param_grid.values()
        return [dict(zip(keys, v)) for v in product(*values)]
    
    def _generate_signals_batch(self, param_combinations: List[Dict[str, Any]]) -> List[pd.Series]:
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
            signals_list = temp_strategy.generate_signals_batch(self.data, param_combinations)
            
            validation_logger.log_operation(f"Used vectorized signal generation for {len(param_combinations)} parameter sets")
            return signals_list
            
        except Exception as e:
            print(f"⚠️  Vectorized signal generation failed ({e}), falling back to sequential processing...")
            
            # Fallback to sequential processing
            signals_list = []
            for i, params in enumerate(param_combinations):
                try:
                    # Create strategy instance with these parameters
                    strategy = self.strategy_class(params)
                    
                    # Generate signals using the OHLCData
                    signals = strategy.generate_signals(self.data)
                    signals_list.append(signals)
                    
                except Exception as e2:
                    print(f"Skipping signal generation for parameter set {i} {params}: {e2}")
                    # Add empty signals series to maintain index alignment
                    empty_signals = pd.Series(0, index=self.data.index)
                    signals_list.append(empty_signals)
            
            return signals_list
    
    def _run_backtests_batch(self, signals_list: List[pd.Series]) -> List[np.ndarray]:
        """
        Run backtests for multiple signal series using batch processing.
        
        Args:
            signals_list: List of signal series
            
        Returns:
            List of trade returns arrays (one per signal series)
        """
        log_returns = self.data.compute_log_returns()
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
        ruin_threshold: float
    ) -> GridSearchResult:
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
        n_combinations = len(param_combinations)
        
        # Step 1: Batch signal generation (vectorized when possible)
        all_signals = self._generate_signals_batch(param_combinations)
        
        # Step 2: Batch backtesting
        all_trade_returns = self._run_backtests_batch(all_signals)
        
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
            return GridSearchResult(
                best_params={},
                best_metric_value=-np.inf,
                best_signals=None,
                best_backtest_result=None,
                best_log_returns=None,
                all_results=pd.DataFrame(),
                use_permutations=use_permutations,
                confidence=confidence,
                objective_metric=objective_metric.value,
                error="No valid results generated in batch processing"
            )
        
        results_df = pd.DataFrame(results)
        best_result = results_df.loc[results_df[objective_metric.value].idxmax()]
        
        return GridSearchResult(
            best_params=best_result['params'],
            best_metric_value=float(best_result[objective_metric.value]),
            best_signals=best_signals,
            best_backtest_result=None,  # Would need reconstruction for full compatibility
            best_log_returns=self.data.compute_log_returns(),
            all_results=results_df.sort_values(by=objective_metric.value, ascending=False).reset_index(drop=True),
            use_permutations=use_permutations,
            confidence=confidence,
            objective_metric=objective_metric.value,
            error=None
        )

    def run_grid_search(
        self,
        param_grid: Dict[str, List[Any]],
        metrics_to_calculate: List[MetricType],
        objective_metric: MetricType = MetricType.ROMAD,
        use_permutations: bool = True,
        confidence: float = 0.95,
        error: float = 0.01,
        periods_per_year: int = 365,
        ruin_threshold: float = 0.5
    ) -> GridSearchResult:
        """
        Performs a grid search to find the optimal parameters for the strategy using permutation-based metrics.

        Args:
            param_grid (Dict[str, List[Any]]): A dictionary where keys are parameter names
                                              and values are lists of parameter values to test.
            objective_metric (str): The metric from the backtest results to optimize for (e.g., 'romad').
            use_permutations (bool): If True, use Monte Carlo permutations for drawdown calculations
            confidence (float): Confidence level for permutation-based calculations
            error (float): Error margin for Monte Carlo simulation
            periods_per_year (int): Number of periods per year for annualization
            ruin_threshold (float): Ruin threshold for vince_drawdown_risk

        Returns:
            GridSearchResult: Results containing the best parameters, the best metric value,
                             a DataFrame of all results, and cached signals/trade_returns for the best result.
        """
        param_combinations = self._generate_param_combinations(param_grid)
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
                param_combinations, metrics_to_calculate, objective_metric,
                use_permutations, confidence, error, periods_per_year, ruin_threshold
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
                
                # 2. Generate signals using the OHLCData (compatible with both DataFrame and OHLCData)
                signals = strategy.generate_signals(self.data)

                # 3. Run backtest using log returns (not close prices)
                log_returns = self.data.compute_log_returns()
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
                current_metric_value = metrics_dict.get(objective_metric.value, -np.inf)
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
        if objective_metric.value not in results_df.columns:
            results_error = f"Objective metric '{objective_metric.value}' not found in results. Available metrics: {list(results_df.columns)}"

        if results_error is not None:
            return GridSearchResult(
                best_params={},
                best_metric_value=-np.inf,
                best_signals=None,
                best_backtest_result=None,
                best_log_returns=None,
                all_results=pd.DataFrame(),
                use_permutations=use_permutations,
                confidence=confidence,
                objective_metric=objective_metric.value,
                error=results_error
            )

        best_result = results_df.loc[results_df[objective_metric.value].idxmax()]
        
        # Extract values with explicit type conversion
        best_params_value = best_result['params']
        best_metric_value_raw = best_result[objective_metric.value]

        return GridSearchResult(
            best_params=best_params_value if isinstance(best_params_value, dict) else dict(best_params_value),
            best_metric_value=np.float64(best_metric_value_raw).item(),  # Convert to Python float
            best_signals=best_signals,
            best_backtest_result=best_backtest_result,
            best_log_returns=best_log_returns,
            all_results=results_df.sort_values(by=objective_metric.value, ascending=False).reset_index(drop=True),
            use_permutations=use_permutations,
            confidence=confidence,
            objective_metric=objective_metric.value,
            error=None
        ) 