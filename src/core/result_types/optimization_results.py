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
class GridSearchResult:
    """Results from grid search optimization."""
    
    # Best results
    best_params: Dict[str, Any]
    best_metric_value: float
    best_signals: Optional[pd.Series]
    best_backtest_result: Optional[BacktestResult]
    best_log_returns: Optional[pd.Series]
    
    # All results
    all_results: pd.DataFrame
    
    # Configuration metadata
    use_permutations: bool
    confidence: float
    objective_metric: str
    
    # Error handling
    error: Optional[str] = None
    
    def __post_init__(self):
        """Validate result fields after initialization."""
        if self.error is None:
            # Only validate if no error occurred
            if not isinstance(self.best_params, dict):
                raise ValueError("best_params must be a dictionary")
            if not isinstance(self.all_results, pd.DataFrame):
                raise ValueError("all_results must be a pandas DataFrame")
            if not (0 < self.confidence < 1):
                raise ValueError("confidence must be between 0 and 1")
            if self.objective_metric not in self.all_results.columns:
                raise ValueError(f"objective_metric '{self.objective_metric}' not found in all_results")
    
    @property
    def is_successful(self) -> bool:
        """Check if the optimization was successful."""
        return self.error is None and not self.all_results.empty
    
    @property
    def n_parameter_sets(self) -> int:
        """Number of parameter sets tested."""
        return len(self.all_results) if self.is_successful else 0
    
    @property
    def performance_summary(self) -> Dict[str, Any]:
        """Summary of optimization results."""
        if not self.is_successful:
            return {'error': self.error}
        
        return {
            'best_metric_value': self.best_metric_value,
            'best_params': self.best_params,
            'n_parameter_sets_tested': self.n_parameter_sets,
            'objective_metric': self.objective_metric,
            'use_permutations': self.use_permutations
        } 