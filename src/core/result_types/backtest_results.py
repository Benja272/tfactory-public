"""
Backtest Result Objects

This module defines proper typed result objects to replace dictionary returns
from backtest functions, providing type safety and clear interfaces.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Union
import numpy as np
import pandas as pd
from datetime import datetime, date
import copy


@dataclass
class DataInfo:
    """Information about the data period used in backtesting."""
    start_date: Optional[pd.Timestamp]
    end_date: Optional[pd.Timestamp]
    total_periods: int
    frequency: str
    
    def __post_init__(self):
        """Validate data info fields."""
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("Start date must be before end date")
        if self.total_periods < 0:
            raise ValueError("Total periods must be non-negative")


@dataclass
class Trade:
    """Individual trade result with entry and exit details."""
    
    # Trade timing - Support timestamp-convertible types
    entry_date: Union[pd.Timestamp, str, datetime, date, int, float]
    exit_date: Union[pd.Timestamp, str, datetime, date, int, float]
    
    # Trade performance
    gross_trade_return: float
    net_trade_return: float
    
    # Cost breakdown
    commission_cost_pct: float
    slippage_cost: float
    
    def __post_init__(self):
        """Validate trade fields after initialization."""
        # Convert dates to pd.Timestamp if they aren't already
        if not isinstance(self.entry_date, pd.Timestamp):
            try:
                self.entry_date = pd.Timestamp(self.entry_date)
            except (ValueError, TypeError) as e:
                raise ValueError(f"Could not convert entry_date to pd.Timestamp: {e}")
        
        if not isinstance(self.exit_date, pd.Timestamp):
            try:
                self.exit_date = pd.Timestamp(self.exit_date)
            except (ValueError, TypeError) as e:
                raise ValueError(f"Could not convert exit_date to pd.Timestamp: {e}")
            
        if self.exit_date < self.entry_date:
            raise ValueError("Exit date must be after entry date")
        if self.commission_cost_pct < 0:
            raise ValueError("Commission cost must be non-negative")
        if self.slippage_cost < 0:
            raise ValueError("Slippage cost must be non-negative")
    
    @property
    def duration_days(self) -> int:
        """Trade duration in days."""
        # After __post_init__, these are guaranteed to be pd.Timestamp
        entry_ts = self.entry_date if isinstance(self.entry_date, pd.Timestamp) else pd.Timestamp(self.entry_date)
        exit_ts = self.exit_date if isinstance(self.exit_date, pd.Timestamp) else pd.Timestamp(self.exit_date)
        return (exit_ts - entry_ts).days
    
    @property
    def total_costs(self) -> float:
        """Total trading costs (commission + slippage)."""
        return self.commission_cost_pct + self.slippage_cost
    
    @property
    def is_profitable(self) -> bool:
        """Check if the trade was profitable."""
        return self.net_trade_return > 0


@dataclass
class BacktestResult:
    """Results from backtesting execution."""
    
    # Performance metrics
    total_return: float
    trade_returns: np.ndarray
    cumulative_returns: np.ndarray
    
    # Trade details
    trades: List[Trade]
    num_trades: int
    
    # Cost analysis
    total_commission_costs: float
    total_slippage_costs: float
    commission_cost_per_trade_pct: float
    slippage_cost_per_trade: float
    
    # Configuration metadata
    commission_type: str
    dynamic_stepping_used: bool
    
    # Legacy compatibility
    pl_array: np.ndarray  # For LSM compatibility
    
    def __post_init__(self):
        """Validate result fields after initialization."""
        if self.num_trades != len(self.trades):
            raise ValueError("num_trades must match length of trades list")
        if len(self.trade_returns) != len(self.trades):
            raise ValueError("trade_returns length must match number of trades")
        if self.num_trades > 0 and len(self.cumulative_returns) != len(self.trades):
            raise ValueError("cumulative_returns length must match number of trades")
        if self.total_commission_costs < 0:
            raise ValueError("total_commission_costs must be non-negative")
        if self.total_slippage_costs < 0:
            raise ValueError("total_slippage_costs must be non-negative")
        if self.commission_type not in ['percentage', 'fixed']:
            raise ValueError("commission_type must be 'percentage' or 'fixed'")
    
    @property
    def winning_trades(self) -> List[Trade]:
        """List of profitable trades."""
        return [trade for trade in self.trades if trade.is_profitable]
    
    @property
    def losing_trades(self) -> List[Trade]:
        """List of unprofitable trades."""
        return [trade for trade in self.trades if not trade.is_profitable]
    
    @property
    def win_rate(self) -> float:
        """Percentage of winning trades."""
        if self.num_trades == 0:
            return 0.0
        return len(self.winning_trades) / self.num_trades
    
    @property
    def average_trade_return(self) -> float:
        """Average return per trade."""
        if self.num_trades == 0:
            return 0.0
        return float(np.mean(self.trade_returns))
    
    @property
    def best_trade_return(self) -> float:
        """Best single trade return."""
        if self.num_trades == 0:
            return 0.0
        return float(np.max(self.trade_returns))
    
    @property
    def worst_trade_return(self) -> float:
        """Worst single trade return."""
        if self.num_trades == 0:
            return 0.0
        return float(np.min(self.trade_returns))
    
    @property
    def total_costs(self) -> float:
        """Total trading costs (commission + slippage)."""
        return self.total_commission_costs + self.total_slippage_costs
    
    @property
    def performance_summary(self) -> Dict[str, Union[float, int]]:
        """Summary of key performance metrics."""
        return {
            'total_return': self.total_return,
            'num_trades': self.num_trades,
            'win_rate': self.win_rate,
            'average_trade_return': self.average_trade_return,
            'best_trade': self.best_trade_return,
            'worst_trade': self.worst_trade_return,
            'total_costs': self.total_costs,
            'net_return_after_costs': self.total_return - self.total_costs
        }
    
    def copy(self) -> 'BacktestResult':
        """Create a deep copy of the BacktestResult."""
        return copy.deepcopy(self)
    
    def to_series(self) -> pd.Series:
        """Convert cumulative returns to pandas Series with timestamps for plotting."""
        if len(self.cumulative_returns) == 0:
            return pd.Series(dtype=float)
        
        # Create timestamps based on trade dates
        if self.trades and len(self.trades) > 0:
            # Use trade exit dates as timestamps
            timestamps = [trade.exit_date for trade in self.trades]
            
            # Validate that lengths match - this should never happen in a correct backtest
            if len(timestamps) != len(self.cumulative_returns):
                raise ValueError(
                    f"BacktestResult data inconsistency: {len(self.trades)} trades "
                    f"but {len(self.cumulative_returns)} cumulative returns. "
                    f"This indicates a bug in the backtest logic."
                )
            
            return pd.Series(self.cumulative_returns, index=timestamps, name='cumulative_returns')
        else:
            # Fallback to integer index if no trades
            return pd.Series(self.cumulative_returns, name='cumulative_returns')
    
    def get_trade_timestamps(self) -> pd.Series:
        """Get trade entry/exit timestamps for overlay plotting."""
        if not self.trades:
            return pd.Series(dtype='datetime64[ns]')
        
        trade_data = []
        for i, trade in enumerate(self.trades):
            trade_data.append({
                'entry_date': trade.entry_date,
                'exit_date': trade.exit_date,
                'return': trade.net_trade_return,
                'trade_id': i
            })
        
        df = pd.DataFrame(trade_data)
        return df
    
    def filter_by_dates(self, start_date: pd.Timestamp, end_date: pd.Timestamp) -> 'BacktestResult':
        """Return subset of backtest result for date range."""
        if not self.trades:
            return self.copy()
        
        # Filter trades within date range
        filtered_trades = [
            trade for trade in self.trades 
            if start_date <= trade.exit_date <= end_date
        ]
        
        if not filtered_trades:
            # Return empty result
            empty_result = self.copy()
            empty_result.trades = []
            empty_result.num_trades = 0
            empty_result.trade_returns = np.array([])
            empty_result.cumulative_returns = np.array([])
            return empty_result
        
        # Recalculate metrics for filtered period
        filtered_returns = np.array([trade.net_trade_return for trade in filtered_trades])
        filtered_cumulative = np.cumprod(1 + filtered_returns) - 1
        
        result = self.copy()
        result.trades = filtered_trades
        result.num_trades = len(filtered_trades)
        result.trade_returns = filtered_returns
        result.cumulative_returns = filtered_cumulative
        result.total_return = filtered_cumulative[-1] if len(filtered_cumulative) > 0 else 0.0
        
        return result 