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
from .metrics import calculate_performance_metrics
from .preprocessing import compute_log_returns, OHLCData, create_ohlc_data
from .result_types.optimization_results import GridSearchResult


class StrategyOptimizer:
    """
    Orchestrates strategy parameter optimization using grid search.
    
    Now uses OHLCData for type safety and optimal performance.
    """

    def __init__(self, strategy_class: Type[Strategy], data: OHLCData, backtester: Backtester):
        """
        Initializes the StrategyOptimizer.

        Args:
            strategy_class (Type[Strategy]): The strategy class to be optimized.
            data (OHLCData): Historical OHLC data for backtesting as OHLCData object.
            backtester (Backtester): An instance of the Backtester class.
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
            backtester=backtester
        )

    def _generate_param_combinations(self, param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        """Generates a list of all parameter combinations from a grid."""
        keys = param_grid.keys()
        values = param_grid.values()
        return [dict(zip(keys, v)) for v in product(*values)]

    def run_grid_search(
        self,
        param_grid: Dict[str, List[Any]],
        objective_metric: str = 'romad',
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
        results = []
        
        # Cache best result details for optimization
        best_signals = None
        best_backtest_result = None
        best_log_returns = None
        best_metric = -np.inf

        print(f"Optimizing {self.strategy_class.__name__} over {len(param_combinations)} parameter sets...")
        if use_permutations:
            print(f"Using permutation-based metrics (confidence={confidence:.0%})")

        for params in param_combinations:
            try:
                # 1. Initialize strategy with current parameter set
                strategy = self.strategy_class(params)
                
                # 2. Generate signals using the OHLCData (compatible with both DataFrame and OHLCData)
                signals = strategy.generate_signals(self.data)

                # 3. Run backtest using log returns (not close prices)
                log_returns = compute_log_returns(self.data.data['Close'])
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
                        from .metrics import compute_lsm_metrics, simulate_equity_curve
                        # Enhanced LSM metrics with permutation-based risk calculation
                        # For optimization: f=1.0 (full capital allocation)
                        f_optimization = 1.0
                        largest_log_loss = float(-np.min(trade_returns_array)) if np.min(trade_returns_array) < 0 else 1.0
                        
                        # Generate equity curve for metric calculation
                        equity_curve = simulate_equity_curve(trade_returns_array, f_optimization, largest_log_loss)
                        
                        metrics_result = compute_lsm_metrics(
                            log_returns_array=trade_returns_array,
                            equity_curve=equity_curve,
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
                        # Standard metrics computation
                        from .metrics import calculate_performance_metrics
                        base_metrics = {}
                        for metric_name in ['romad', 'total_return', 'sharpe']:
                            try:
                                base_metrics[metric_name] = calculate_performance_metrics(trade_returns_array, metric_name, 'log')
                            except Exception as e:
                                print(f"   Warning: Failed to calculate {metric_name}: {e}")
                                base_metrics[metric_name] = -np.inf
                        
                        base_metrics['n_trades'] = len(trade_returns)
                        # Map 'sharpe' to 'sharpe_ratio' for consistency
                        if 'sharpe' in base_metrics:
                            base_metrics['sharpe_ratio'] = base_metrics.pop('sharpe')
                        metrics_dict = base_metrics

                # 5. Store results for this parameter set
                results.append({
                    'params': params,
                    **metrics_dict
                })
                
                # Cache the best result details (OPTIMIZATION: avoid recomputation)
                current_metric_value = metrics_dict.get(objective_metric, -np.inf)
                if current_metric_value > best_metric:
                    best_metric = current_metric_value
                    best_signals = signals.copy()
                    best_backtest_result = backtest_result.copy()
                    best_log_returns = log_returns.copy()

            except Exception as e:
                print(f"   Skipping params {params} due to error: {e}")
                continue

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
                objective_metric=objective_metric,
                error='No valid results were generated for any parameter set.'
            )

        results_df = pd.DataFrame(results)
        if objective_metric not in results_df.columns:
            return GridSearchResult(
                best_params={},
                best_metric_value=-np.inf,
                best_signals=None,
                best_backtest_result=None,
                best_log_returns=None,
                all_results=results_df,
                use_permutations=use_permutations,
                confidence=confidence,
                objective_metric=objective_metric,
                error=f"Objective metric '{objective_metric}' not found in results. Available metrics: {list(results_df.columns)}"
            )

        best_result = results_df.loc[results_df[objective_metric].idxmax()]
        
        # Extract values with explicit type conversion
        best_params_value = best_result['params']
        best_metric_value_raw = best_result[objective_metric]

        return GridSearchResult(
            best_params=best_params_value if isinstance(best_params_value, dict) else dict(best_params_value),
            best_metric_value=np.float64(best_metric_value_raw).item(),  # Convert to Python float
            best_signals=best_signals,
            best_backtest_result=best_backtest_result,
            best_log_returns=best_log_returns,
            all_results=results_df.sort_values(by=objective_metric, ascending=False).reset_index(drop=True),
            use_permutations=use_permutations,
            confidence=confidence,
            objective_metric=objective_metric,
            error=None
        ) 