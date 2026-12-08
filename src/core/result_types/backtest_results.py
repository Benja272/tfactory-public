"""
Backtest Result Objects

This module defines proper typed result objects to replace dictionary returns
from backtest functions, providing type safety and clear interfaces.
"""

import copy
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Dict, List, NewType, Optional, Union

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.core.backtest import Backtester

# Type aliases for return format clarity (zero runtime cost)
LogReturn = NewType("LogReturn", float)
SimpleReturn = NewType("SimpleReturn", float)
LogReturnArray = NewType("LogReturnArray", np.ndarray)
SimpleReturnArray = NewType("SimpleReturnArray", np.ndarray)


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
    """Results from matrix-based backtesting execution - simplified and fast."""

    # Core performance metrics (log return: sum of per-period log returns)
    total_return: LogReturn

    # Cost analysis
    total_commission_costs: float
    total_slippage_costs: float
    commission_cost_per_trade_pct: float
    slippage_cost_per_trade: float

    # Configuration metadata
    commission_type: str

    # Legacy compatibility - minimal for position sizing
    pl_array: np.ndarray  # For LSM compatibility - contains [total_return] or []

    def __post_init__(self):
        """Validate result fields after initialization."""
        if self.total_commission_costs < 0:
            raise ValueError("total_commission_costs must be non-negative")
        if self.total_slippage_costs < 0:
            raise ValueError("total_slippage_costs must be non-negative")
        if self.commission_type not in ["percentage", "fixed"]:
            raise ValueError("commission_type must be 'percentage' or 'fixed'")

    @property
    def total_costs(self) -> float:
        """Total trading costs (commission + slippage)."""
        return self.total_commission_costs + self.total_slippage_costs

    @property
    def net_return_after_costs(self) -> float:
        """Net return after all costs."""
        return self.total_return - self.total_costs

    def copy(self) -> "BacktestResult":
        """Create a deep copy of the BacktestResult."""
        return copy.deepcopy(self)


@dataclass
class DetailedTradeAnalysis:
    """Detailed trade analysis result from extract_trades() method."""

    # Trade details
    trades: List[Trade]
    trade_returns: LogReturnArray  # Per-trade net log returns
    cumulative_returns: LogReturnArray  # Cumulative sum of trade log returns

    # Performance metrics (log return)
    total_return: LogReturn
    num_trades: int

    def __post_init__(self):
        """Validate fields after initialization."""
        if self.num_trades != len(self.trades):
            raise ValueError("num_trades must match length of trades list")
        if len(self.trade_returns) != len(self.trades):
            raise ValueError("trade_returns length must match number of trades")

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


@dataclass(frozen=True)
class DetailedBacktestResult:
    """Matrix aggregate metrics joined with the per-trade analysis of one strategy.

    `Backtester.run_backtest` returns the aggregate `BacktestResult` and
    `Backtester.extract_trades` the per-trade `DetailedTradeAnalysis`; report
    generators need both, flat.
    """

    total_return: LogReturn
    total_commission_costs: float
    total_slippage_costs: float
    num_trades: int
    trades: List[Trade]
    trade_returns: LogReturnArray
    cumulative_returns: LogReturnArray

    @classmethod
    def from_parts(cls, matrix: BacktestResult, analysis: DetailedTradeAnalysis) -> "DetailedBacktestResult":
        """Join one strategy's aggregate result with its trade analysis."""
        return cls(
            total_return=matrix.total_return,
            total_commission_costs=matrix.total_commission_costs,
            total_slippage_costs=matrix.total_slippage_costs,
            num_trades=analysis.num_trades,
            trades=analysis.trades,
            trade_returns=analysis.trade_returns,
            cumulative_returns=analysis.cumulative_returns,
        )


@dataclass
class PanelPositions:
    """Per-asset held positions {-1, 0, 1}, produced by
    ``Strategy.resolve_universe_positions()`` (SE1). Keyed by symbol; every
    series is aligned to the universe's shared calendar (alignment is
    enforced upstream by ``MultiMarketOHLC``/``require_aligned_universe``).
    """

    symbols: List[str]
    positions_by_symbol: Dict[str, pd.Series]

    def __post_init__(self):
        if set(self.positions_by_symbol.keys()) != set(self.symbols):
            raise ValueError("positions_by_symbol keys must match symbols exactly")

    def __getitem__(self, symbol: str) -> pd.Series:
        try:
            return self.positions_by_symbol[symbol]
        except KeyError:
            raise KeyError(
                f"No positions declared for symbol {symbol!r} — available symbols are "
                f"{sorted(self.positions_by_symbol)}"
            ) from None


@dataclass
class PortfolioBacktestResult:
    """Result of ``Backtester.run_portfolio_backtest`` (SE2/SE3).

    N INDEPENDENT per-asset matrix backtests, each produced by the EXISTING
    ``_matrix_backtest_core`` on its own ``Backtester`` clone so each asset
    keeps its own ``_matrix_cache`` (required so ``ReturnSeriesProducer`` and
    ``PortfolioReturnSeriesProducer`` can read per-asset state independently).
    No new P&L math is introduced here (design §1).
    """

    symbols: List[str]
    as_of_date: pd.Timestamp
    per_asset_backtesters: Dict[str, "Backtester"]
    per_asset_results: Dict[str, BacktestResult]

    def __post_init__(self):
        if set(self.per_asset_backtesters.keys()) != set(self.symbols):
            raise ValueError("per_asset_backtesters keys must match symbols exactly")
        if set(self.per_asset_results.keys()) != set(self.symbols):
            raise ValueError("per_asset_results keys must match symbols exactly")
