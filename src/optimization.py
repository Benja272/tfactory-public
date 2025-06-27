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
from .metrics import calculate_performance_metrics
from .preprocessing import compute_log_returns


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
        use_permutations: bool = True,
        confidence: float = 0.95,
        error: float = 0.01,
        periods_per_year: int = 365,
        ruin_threshold: float = 0.5
    ) -> Dict[str, Any]:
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
            Dict[str, Any]: A dictionary containing the best parameters, the best metric value,
                            a DataFrame of all results, and cached signals/trade_returns for the best result.
        """
        param_combinations = self._generate_param_combinations(param_grid)
        results = []
        
        # Cache best result details for optimization
        best_signals = None
        best_backtest_result = None
        best_log_returns = None

        print(f"Optimizing {self.strategy_class.__name__} over {len(param_combinations)} parameter sets...")
        if use_permutations:
            print(f"Using permutation-based metrics (confidence={confidence:.0%})")

        for params in param_combinations:
            try:
                # 1. Initialize strategy with current parameter set
                strategy = self.strategy_class(params)
                
                # 2. Generate signals using the full dataset
                signals = strategy.generate_signals(self.data)

                # 3. Run backtest using log returns (not close prices)
                log_returns = compute_log_returns(self.data['Close'])
                backtest_result = self.backtester.run_backtest(signals, log_returns)
                best_metric = -np.inf
                # 4. Check for trades and calculate objective metric
                trade_returns = backtest_result.get('trade_returns')
                if trade_returns is None or len(trade_returns) == 0:
                    # No trades generated
                    metrics = {'romad': -np.inf, 'total_return': -np.inf, 'sharpe': -np.inf, 'n_trades': 0}
                else:
                    # Calculate metrics using centralized functions from metrics.py with permutations
                    trade_returns = np.array(trade_returns)
                    
                    # Calculate all metrics using the unified function with permutation support
                    romad = calculate_performance_metrics(
                        trade_returns, 'romad', 'log',
                        use_permutations=use_permutations,
                        confidence=confidence,
                        error=error,
                        periods_per_year=periods_per_year,
                        ruin_threshold=ruin_threshold
                    )
                    total_return = calculate_performance_metrics(trade_returns, 'total_return', 'log')
                    sharpe = calculate_performance_metrics(trade_returns, 'sharpe', 'log')
                    max_drawdown = calculate_performance_metrics(
                        trade_returns, 'max_drawdown', 'log',
                        use_permutations=use_permutations,
                        confidence=confidence,
                        error=error,
                        periods_per_year=periods_per_year,
                        ruin_threshold=ruin_threshold
                    )
                    
                    metrics = {
                        'romad': float(romad),
                        'total_return': float(total_return),
                        'sharpe': float(sharpe),
                        'max_drawdown': float(max_drawdown),
                        'n_trades': len(trade_returns)
                    }
                
                result_entry = {'params': params, **metrics}
                results.append(result_entry)
                
                # Cache the best result details (OPTIMIZATION: avoid recomputation)
                if (metrics[objective_metric] > best_metric):
                    best_metric = metrics[objective_metric]
                    best_signals = signals.copy()
                    best_backtest_result = backtest_result.copy()
                    best_log_returns = log_returns.copy()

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
            'all_results': results_df.sort_values(by=objective_metric, ascending=False).reset_index(drop=True),
            'best_signals': best_signals,
            'best_backtest_result': best_backtest_result,
            'best_log_returns': best_log_returns,
            'use_permutations': use_permutations,
            'confidence': confidence
        } 