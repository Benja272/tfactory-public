"""
Optimization Result Objects

This module defines proper typed result objects to replace dictionary returns
from optimization functions, providing type safety and clear interfaces.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Union
import numpy as np
import pandas as pd
from .backtest_results import BacktestResult


@dataclass
class OptimizationResult:
    """
    Unified result object returned by all optimizers.
    
    Replaces GridSearchResult to provide a cleaner interface that works
    with any optimization method (grid search, random search, Bayesian, etc.).
    """
    # Core optimization results
    best_params: Dict[str, Any]
    best_metric_value: float
    best_signals: Optional[pd.Series]  # For signal visualization in charts
    best_backtest_result: Optional[BacktestResult]
    best_strategy_returns: Optional[pd.Series]  # Pre-filtered strategy returns
    
    # Optimization metadata
    optimization_success: bool
    n_evaluations: int  # Number of parameter combinations/evaluations tried
    objective_metric: str
    error: Optional[str] = None
    
    # Optional detailed results (primarily for grid search)
    all_results: Optional[pd.DataFrame] = None
    
    @property
    def is_successful(self) -> bool:
        """Check if the optimization was successful."""
        return self.optimization_success and self.error is None
    
    @property
    def performance_summary(self) -> Dict[str, Any]:
        """Summary of optimization results."""
        if not self.is_successful:
            return {'error': self.error}
        
        return {
            'best_metric_value': self.best_metric_value,
            'best_params': self.best_params,
            'n_evaluations': self.n_evaluations,
            'objective_metric': self.objective_metric,
            'optimization_success': self.optimization_success
        }
    
    def copy(self):
        """Create a copy of the optimization result."""
        return OptimizationResult(
            best_params=self.best_params.copy(),
            best_metric_value=self.best_metric_value,
            best_signals=self.best_signals.copy() if self.best_signals is not None else None,
            best_backtest_result=self.best_backtest_result,  # Note: not deep copied
            best_strategy_returns=self.best_strategy_returns.copy() if self.best_strategy_returns is not None else None,
            optimization_success=self.optimization_success,
            n_evaluations=self.n_evaluations,
            objective_metric=self.objective_metric,
            error=self.error,
            all_results=self.all_results.copy() if self.all_results is not None else None
        )


@dataclass
class OptimizationLayerResult:
    """Result object returned by the optimization validation layer (Layer 1)."""
    best_params: Dict[str, Any]
    best_performance: float
    optimization_success: bool
    n_parameter_combinations: int
    metric_used: str
    optimization_result: OptimizationResult
    detailed_report_path: Optional[str] = None


# Backward compatibility alias
GridSearchResult = OptimizationResult