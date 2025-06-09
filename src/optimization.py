"""
Strategy Optimization Module

This module provides tools for optimizing the parameters of trading strategies.
"""
from typing import Dict, Any, List, Type
import pandas as pd
import numpy as np
from itertools import product

from .strategies import Strategy
from .backtest import Backtester
from .metrics import compute_lsm_metrics, simulate_equity_curve


class StrategyOptimizer:
    """
    Orchestrates strategy parameter optimization using grid search.
    """

    def __init__(self, strategy_class: Type[Strategy], data: pd.DataFrame, backtester: Backtester):
        """
        Initializes the StrategyOptimizer.

        Args:
            strategy_class (Type[Strategy]): The strategy class to be optimized.
            data (pd.DataFrame): Historical OHLCV data for backtesting.
            backtester (Backtester): An instance of the Backtester class.
        """
        if not issubclass(strategy_class, Strategy):
            raise TypeError("strategy_class must be a subclass of Strategy.")
        self.strategy_class = strategy_class
        self.data = data
        self.backtester = backtester

    def _generate_param_combinations(self, param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        """Generates a list of all parameter combinations from a grid."""
        keys = param_grid.keys()
        values = param_grid.values()
        return [dict(zip(keys, v)) for v in product(*values)]

    def run_grid_search(
        self,
        param_grid: Dict[str, List[Any]],
        objective_metric: str = 'romad',
        fixed_f: float = 0.1
    ) -> Dict[str, Any]:
        """
        Performs a grid search to find the optimal parameters for the strategy.

        Args:
            param_grid (Dict[str, List[Any]]): A dictionary where keys are parameter names
                                              and values are lists of parameter values to test.
            objective_metric (str): The metric from the backtest results to optimize for (e.g., 'romad').
            fixed_f (float): A fixed 'f' value to use for calculating LSM metrics for fair comparison.

        Returns:
            Dict[str, Any]: A dictionary containing the best parameters, the best metric value,
                            and a DataFrame of all results.
        """
        param_combinations = self._generate_param_combinations(param_grid)
        results = []

        print(f"Optimizing {self.strategy_class.__name__} over {len(param_combinations)} parameter sets...")

        for params in param_combinations:
            try:
                # 1. Initialize strategy with current parameter set
                strategy = self.strategy_class(params)
                
                # 2. Generate signals using the full dataset
                signals = strategy.generate_signals(self.data)

                # 3. Run backtest using close prices
                backtest_result = self.backtester.run_backtest(signals, self.data['Close'])
                
                # 4. Check for trades and calculate objective metric
                pl_array = backtest_result.get('pl_array')
                if pl_array is None or len(pl_array) == 0:
                    metrics = {'romad': -np.inf, 'ghpr': 0, 'n_trades': 0}
                else:
                    BL = -np.min(pl_array[pl_array < 0]) if np.any(pl_array < 0) else 1.0
                    if BL <= 0: BL = 1.0
                    
                    simulated_equity = simulate_equity_curve(pl_array, f=fixed_f, BL=BL, initial_capital=self.backtester.initial_capital)
                    
                    metrics = compute_lsm_metrics(
                        pl_array=pl_array,
                        equity_curve=simulated_equity,
                        f=fixed_f,
                        BL=BL
                    )
                
                results.append({'params': params, **metrics})

            except Exception as e:
                print(f"   Skipping params {params} due to error: {e}")
                continue

        if not results:
            return {'error': 'No valid results were generated for any parameter set.'}

        results_df = pd.DataFrame(results)
        if objective_metric not in results_df.columns:
            raise ValueError(f"Objective metric '{objective_metric}' not found in results. Available metrics: {list(results_df.columns)}")

        best_result = results_df.loc[results_df[objective_metric].idxmax()]

        return {
            'best_params': best_result['params'],
            'best_metric_value': best_result[objective_metric],
            'all_results': results_df.sort_values(by=objective_metric, ascending=False).reset_index(drop=True)
        } 