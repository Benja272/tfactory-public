"""
Matrix Backtest Cache Result Object

Stores intermediate matrix calculations for efficient trade extraction reuse.
"""
from dataclasses import dataclass
from typing import Optional
import pandas as pd
import numpy as np


@dataclass
class MatrixBacktestCache:
    """
    Stores matrix backtest results for efficient trade extraction.
    
    This object caches the computed matrices and metadata from a matrix backtest
    run, allowing trade extraction to reuse calculations instead of recomputing
    everything from scratch.
    """
    
    # Core matrix results
    net_returns_matrix: np.ndarray      # (n_periods, n_strategies) - returns after costs
    signals_matrix: np.ndarray          # (n_periods, n_strategies) - entry/exit signals
    
    # Metadata for trade extraction
    aligned_index: pd.Index             # Date index aligned between signals and returns  
    slippage: float                     # Slippage cost per trade
    commission_cost_pct: float          # Commission cost as percentage
    commission_type: str                # 'percentage' or 'fixed'
    
    def __post_init__(self):
        """Validate dimensions and compute derived properties"""
        if self.net_returns_matrix.shape != self.signals_matrix.shape:
            raise ValueError("net_returns_matrix and signals_matrix must have same shape")
        
        if len(self.aligned_index) != self.net_returns_matrix.shape[0]:
            raise ValueError("aligned_index length must match matrix rows")
    
    @property
    def n_periods(self) -> int:
        """Number of time periods"""
        return self.net_returns_matrix.shape[0]
    
    @property  
    def n_strategies(self) -> int:
        """Number of strategies"""
        return self.net_returns_matrix.shape[1]
    
    def get_strategy_net_returns(self, strategy_idx: int) -> np.ndarray:
        """Get net returns for a specific strategy"""
        if strategy_idx >= self.n_strategies:
            raise IndexError(f"Strategy index {strategy_idx} >= {self.n_strategies}")
        return self.net_returns_matrix[:, strategy_idx]
    
    def get_strategy_signals(self, strategy_idx: int) -> np.ndarray:
        """Get signals for a specific strategy"""
        if strategy_idx >= self.n_strategies:
            raise IndexError(f"Strategy index {strategy_idx} >= {self.n_strategies}")
        return self.signals_matrix[:, strategy_idx]
    
    def get_multiple_strategies_data(self, strategy_indices: list) -> tuple[np.ndarray, np.ndarray]:
        """
        Get net returns and signals for multiple strategies efficiently.
        
        Args:
            strategy_indices: List of strategy column indices
            
        Returns:
            tuple: (net_returns_subset, signals_subset) both (n_periods, len(indices))
        """
        assert all(idx < self.n_strategies for idx in strategy_indices), "Strategy index out of bounds"
        
        net_returns_subset = self.net_returns_matrix[:, strategy_indices]
        signals_subset = self.signals_matrix[:, strategy_indices]
        
        return net_returns_subset, signals_subset
    
    def get_date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Get start and end dates of the backtest period"""
        return self.aligned_index[0], self.aligned_index[-1]
    
    def is_valid_for_extraction(self) -> bool:
        """Check if cache contains valid data for trade extraction"""
        return (
            self.net_returns_matrix.size > 0 and
            self.signals_matrix.size > 0 and
            len(self.aligned_index) > 0
        )
    
    def summary(self) -> str:
        """Get a summary string of the cached results"""
        start_date, end_date = self.get_date_range()
        return (
            f"MatrixBacktestCache: {self.n_periods} periods × {self.n_strategies} strategies\n"
            f"Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}\n"
            f"Costs: {self.slippage:.1%} slippage, {self.commission_cost_pct:.1%} commission ({self.commission_type})"
        )