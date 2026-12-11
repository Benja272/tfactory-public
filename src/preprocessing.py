"""
Preprocessing Module

Data preprocessing functions including logarithmic returns calculation and signal alignment.
All backtesting works with logarithmic differences, not raw prices.

NEW: Enhanced with OHLCData types that default to log space for optimal performance.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


class MetricType(Enum):
    """Performance metrics for optimization and validation"""

    ROMAD = "romad"  # Return over Maximum Drawdown (total log-return / max_dd)
    ROMAD_CAR = "romad_car"  # CAGR divided by CAR (Compound Annual Growth Rate / Conditional Account Risk)
    SHARPE_RATIO = "sharpe_ratio"  # Sharpe Ratio (fast calculation)
    TOTAL_RETURN = "total_return"  # Total return (fast calculation)
    MAX_DRAWDOWN = "max_drawdown"  # Maximum Drawdown (requires drawdown calculation)

    @property
    def higher_is_better(self) -> bool:
        """False for the metrics where a SMALLER value is the better outcome (drawdown)."""
        return self is not MetricType.MAX_DRAWDOWN

    @property
    def worst_value(self) -> float:
        """Sentinel ranking last under this metric (invalid or filtered parameter sets)."""
        return -np.inf if self.higher_is_better else np.inf

    def best_index(self, values: pd.Series):
        """Index label of the best entry of ``values`` (NaN skipped) under this metric's direction."""
        return values.idxmax() if self.higher_is_better else values.idxmin()

    def improvement(self, new: float, old: float) -> float:
        """Signed gain of ``new`` over ``old``: positive when ``new`` is the better value for this metric."""
        return new - old if self.higher_is_better else old - new


@dataclass(frozen=True, eq=False)
class RelativeMovements:
    """Log-space bar movements used by bar permutation (see `OHLCData.compute_relative_movements`)."""

    gap: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


@dataclass
class OHLCData:
    """
    Enhanced OHLC data container with automatic log space handling.

    Defaults to log space for optimal performance in:
    - Permutation testing (100x faster)
    - Strategy calculations (better numerical stability)
    - GPU operations (simpler vectorization)

    Volume data is never transformed (stays in original units).
    """

    data: pd.DataFrame
    symbol: str
    timeframe: str
    is_log_space: bool = True  # Default to log space for performance!

    # Core OHLC columns (Volume stays untouched)
    _OHLC_COLS = ["Open", "High", "Low", "Close"]

    def __post_init__(self):
        """Validate data structure and ensure proper format"""
        # Check for required OHLC columns
        missing_cols = [col for col in self._OHLC_COLS if col not in self.data.columns]
        if missing_cols:
            raise ValueError(f"Missing required OHLC columns: {missing_cols}")

        # Ensure datetime index
        if not isinstance(self.data.index, pd.DatetimeIndex):
            try:
                self.data.index = pd.to_datetime(self.data.index)
            except Exception as e:
                raise ValueError(f"Could not convert index to datetime: {e}") from e

        # Validate that OHLC data is numeric and positive (for log space conversion)
        for col in self._OHLC_COLS:
            if not pd.api.types.is_numeric_dtype(self.data[col]):
                raise ValueError(f"Column {col} must be numeric")
            if not self.is_log_space and (self.data[col] <= 0).any():
                raise ValueError(f"Column {col} contains non-positive values, cannot convert to log space")

    def to_log_space(self) -> "OHLCData":
        """
        Convert to log space if not already.

        Returns:
            OHLCData object in log space (Volume unchanged)
        """
        if self.is_log_space:
            return self

        log_data = self.data.copy()

        # Only transform OHLC columns - Volume stays untouched!
        try:
            log_data[self._OHLC_COLS] = np.log(log_data[self._OHLC_COLS])
        except Exception as e:
            raise ValueError(f"Failed to convert to log space: {e}") from e

        return OHLCData(log_data, self.symbol, self.timeframe, is_log_space=True)

    def to_price_space(self) -> "OHLCData":
        """
        Convert to price space (only when needed for output/display).

        Returns:
            OHLCData object in price space (Volume unchanged)
        """
        if not self.is_log_space:
            return self

        price_data = self.data.copy()

        # Only transform OHLC columns - Volume stays untouched!
        try:
            price_data[self._OHLC_COLS] = np.exp(price_data[self._OHLC_COLS])
        except Exception as e:
            raise ValueError(f"Failed to convert to price space: {e}") from e

        return OHLCData(price_data, self.symbol, self.timeframe, is_log_space=False)

    def compute_relative_movements(self, start_index: int = 0) -> RelativeMovements:
        """
        Calculate relative movements for efficient permutation testing.

        This method calculates the movements used in bar permutation:
        - Gap movements: open[i] - close[i-1] (overnight gaps)
        - Intrabar movements: high/low/close relative to open

        All calculations are done in log space for numerical stability,
        representing percentage changes in price space.

        Args:
            start_index: Index to start calculating movements from

        Returns:
            RelativeMovements with:
            - gap: Gap movements for opens (length: n_bars - 1 - start_index)
            - high: High movements relative to open (length: n_bars - start_index)
            - low: Low movements relative to open (length: n_bars - start_index)
            - close: Close movements relative to open (length: n_bars - start_index)
        """
        # Ensure we work in log space for calculations
        if not self.is_log_space:
            log_bars = np.log(self.data[self._OHLC_COLS].values)
        else:
            log_bars = self.data[self._OHLC_COLS].values

        n_bars = len(log_bars)

        if start_index >= n_bars - 1:
            raise ValueError("start_index must be less than n_bars - 1")

        # Calculate permutation index and length
        perm_index = start_index + 1
        perm_n = n_bars - perm_index

        if perm_n <= 0:
            raise ValueError("No bars available for permutation after start_index")

        # Calculate movements efficiently
        return RelativeMovements(
            # Gap movements: open[i] - close[i-1] (for bars from perm_index onward)
            gap=log_bars[perm_index:, 0] - log_bars[perm_index - 1 : -1, 3],
            # Intrabar movements relative to open (for bars from perm_index onward)
            high=log_bars[perm_index:, 1] - log_bars[perm_index:, 0],
            low=log_bars[perm_index:, 2] - log_bars[perm_index:, 0],
            close=log_bars[perm_index:, 3] - log_bars[perm_index:, 0],
        )

    def compute_log_returns(self, price_col: str = "Close") -> pd.Series:
        """
        Compute log returns efficiently.

        If already in log space, this is just a simple diff operation.
        If in price space, converts to log space first.

        Args:
            price_col: Column to compute returns for (default 'Close')

        Returns:
            Series of log returns
        """
        if price_col not in self._OHLC_COLS:
            raise ValueError(f"Column {price_col} not in OHLC columns")

        if self.is_log_space:
            # Already in log space - just take differences (super fast!)
            return self.data[price_col].diff().dropna()
        else:
            # Convert to log space first, then take differences
            log_data = self.to_log_space()
            return log_data.data[price_col].diff().dropna()

    # Backward compatibility methods
    @property
    def dataframe(self) -> pd.DataFrame:
        """Access underlying DataFrame for backward compatibility"""
        return self.data

    def __getitem__(self, key):
        """Allow direct column access like df['Close']"""
        return self.data[key]

    def __len__(self):
        """Return number of rows"""
        return len(self.data)

    @property
    def index(self):
        """Access the index"""
        return self.data.index

    @property
    def columns(self):
        """Access the columns"""
        return self.data.columns

    def copy(self) -> "OHLCData":
        """Create a deep copy"""
        return OHLCData(self.data.copy(), self.symbol, self.timeframe, self.is_log_space)

    def slice_by_index(self, start_idx: int, end_idx: int) -> "OHLCData":
        """
        Create a new OHLCData object from a slice of the current data using integer indices.

        This method provides a clean way to extract data ranges while preserving
        all metadata (symbol, timeframe, log_space status) from the original object.

        Args:
            start_idx: Starting index (inclusive)
            end_idx: Ending index (exclusive)

        Returns:
            New OHLCData object containing the sliced data with preserved metadata

        Raises:
            ValueError: If indices are invalid or out of bounds

        Example:
            >>> # Instead of:
            >>> sliced_df = ohlc_data.data.iloc[100:200].copy()
            >>> new_ohlc = OHLCData(sliced_df, ohlc_data.symbol, ohlc_data.timeframe, ohlc_data.is_log_space)
            >>>
            >>> # Use:
            >>> new_ohlc = ohlc_data.slice_by_index(100, 200)
        """
        # Validate indices
        n_rows = len(self.data)
        if start_idx < 0:
            start_idx = max(0, n_rows + start_idx)  # Support negative indexing
        if end_idx < 0:
            end_idx = max(0, n_rows + end_idx)  # Support negative indexing

        if start_idx >= n_rows:
            raise ValueError(f"start_idx {start_idx} >= data length {n_rows}")
        if end_idx > n_rows:
            raise ValueError(f"end_idx {end_idx} > data length {n_rows}")
        if start_idx >= end_idx:
            raise ValueError(f"start_idx {start_idx} must be < end_idx {end_idx}")

        # Create slice and new OHLCData object
        sliced_df = self.data.iloc[start_idx:end_idx].copy()

        return OHLCData(data=sliced_df, symbol=self.symbol, timeframe=self.timeframe, is_log_space=self.is_log_space)


@dataclass
class MultiMarketOHLC:
    """
    Container for multi-market operations with automatic alignment validation.

    Used for:
    - Multi-market permutation testing (correlation preservation)
    - Portfolio strategy development
    - Cross-market analysis
    """

    markets: List[OHLCData]

    def __post_init__(self):
        """Validate that all markets are properly aligned"""
        if not self.markets:
            raise ValueError("At least one market must be provided")

        if not self.validate_alignment():
            raise ValueError("Market data indexes are not aligned")

    def validate_alignment(self) -> bool:
        """
        Ensure all markets have matching time indexes.

        Returns:
            True if all markets are aligned, False otherwise
        """
        if len(self.markets) <= 1:
            return True

        base_index = self.markets[0].data.index
        return all(market.data.index.equals(base_index) for market in self.markets[1:])

    @staticmethod
    def require_aligned_universe(markets: List["OHLCData"]) -> None:
        """Pre-construction alignment check with a diagnostic message (C4).

        `__post_init__`/`validate_alignment` stay the gate for actually
        constructing a `MultiMarketOHLC` and keep their existing generic
        "indexes are not aligned" error unchanged (non-regression). This
        static method is the additive, explicit diagnostic a real 26-equity
        universe run should call FIRST: it names the offending symbols and
        the first divergent timestamp, rather than dying inside the
        dataclass with an unnamed alignment failure — decisions of record
        reject ragged calendars outright, never a silent intersection.

        Raises:
            ValueError: naming the base symbol, the offending symbol, and the
                first timestamp at which their calendars diverge.
        """
        if len(markets) <= 1:
            return

        base_symbol = markets[0].symbol
        base_index = markets[0].data.index
        for market in markets[1:]:
            if market.data.index.equals(base_index):
                continue
            diverging = base_index.symmetric_difference(market.data.index)
            first_divergent = diverging.min() if len(diverging) else None
            raise ValueError(
                f"Universe calendars are not aligned: {base_symbol!r} vs {market.symbol!r} "
                f"first diverge at {first_divergent}"
            )

    def to_log_space(self) -> "MultiMarketOHLC":
        """Convert all markets to log space"""
        return MultiMarketOHLC([market.to_log_space() for market in self.markets])

    def to_price_space(self) -> "MultiMarketOHLC":
        """Convert all markets to price space (when needed for output)"""
        return MultiMarketOHLC([market.to_price_space() for market in self.markets])

    def __len__(self):
        """Return number of markets"""
        return len(self.markets)

    def __getitem__(self, index) -> OHLCData:
        """Allow indexing to access individual markets"""
        return self.markets[index]

    def __iter__(self):
        """Allow iteration over markets"""
        return iter(self.markets)

    @property
    def symbols(self) -> List[str]:
        """Get list of all symbols"""
        return [market.symbol for market in self.markets]

    @property
    def index(self) -> pd.DatetimeIndex:
        """The shared time index across every market (alignment is enforced)."""
        return self.markets[0].data.index

    @property
    def n_markets(self) -> int:
        """Number of markets in this universe (same as `len(self)`)."""
        return len(self.markets)

    def slice_by_index(self, start_idx: int, end_idx: int) -> "MultiMarketOHLC":
        """Slice every market by the same integer index range, preserving alignment."""
        return MultiMarketOHLC([market.slice_by_index(start_idx, end_idx) for market in self.markets])


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """
    Calculates logarithmic price differences (LEGACY FUNCTION)

    Note: For new code, use OHLCData.compute_log_returns() which is more efficient
    especially when data is already in log space.

    Args:
        prices: Series of price data

    Returns:
        Series of logarithmic returns (log differences)

    Example:
        >>> prices = pd.Series([100, 110, 105, 115])
        >>> returns = compute_log_returns(prices)
        >>> # Returns log(110/100), log(105/110), log(115/105)
    """
    if prices.empty:
        return pd.Series(dtype=float)

    log_returns = (prices / prices.shift(1)).apply(np.log)

    return log_returns.dropna()


def align_signals_and_prices(signals: pd.Series, log_returns: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """
    Synchronizes signals and log returns series temporally

    Note: Despite the function name mentioning 'prices', this function
    now works with log returns as the second parameter for backtesting.

    Args:
        signals: Series of trading signals
        log_returns: Series of logarithmic returns (not raw prices)

    Returns:
        Tuple of (aligned_signals, aligned_log_returns)

    Example:
        >>> signals = pd.Series([1, 0, -1], index=['2023-01-01', '2023-01-02', '2023-01-03'])
        >>> log_returns = pd.Series([0.095, -0.048, 0.091], index=['2023-01-01', '2023-01-02', '2023-01-03'])
        >>> aligned_signals, aligned_returns = align_signals_and_prices(signals, log_returns)
    """
    # Ensure both series have datetime index
    if not isinstance(signals.index, pd.DatetimeIndex):
        signals.index = pd.to_datetime(signals.index)

    if not isinstance(log_returns.index, pd.DatetimeIndex):
        log_returns.index = pd.to_datetime(log_returns.index)

    # Find common dates
    common_dates = signals.index.intersection(log_returns.index)

    if len(common_dates) == 0:
        raise ValueError("No common dates found between signals and log returns")

    # Align both series to common dates
    aligned_signals = signals.loc[common_dates].sort_index()
    aligned_log_returns = log_returns.loc[common_dates].sort_index()

    return aligned_signals, aligned_log_returns


@dataclass(frozen=True)
class DataQualityReport:
    """Data-quality findings of an OHLCV frame."""

    total_rows: int
    # Missing-value count per column, keyed by column name.
    missing_values: Dict[str, int]
    duplicate_dates: int
    date_gaps: Optional[int]
    price_anomalies: Optional[int]
    is_log_space: bool


def validate_data_quality(data: Union[pd.DataFrame, OHLCData]) -> DataQualityReport:
    """
    Validates data quality and reports issues

    Args:
        data: DataFrame with OHLCV data or OHLCData object

    Returns:
        DataQualityReport with the validation findings
    """
    # Handle both DataFrame and OHLCData input
    if isinstance(data, OHLCData):
        df = data.data
        is_log_space = data.is_log_space
    else:
        df = data
        is_log_space = False

    date_gaps: Optional[int] = None
    price_anomalies: Optional[int] = None

    # Check for date gaps (more than 1 day for daily data)
    if len(df) > 1:
        date_diff = df.index.to_series().diff()
        expected_freq = pd.Timedelta(days=1)  # Assuming daily data
        gaps = (date_diff > expected_freq * 1.5).sum()  # Allow for weekends
        date_gaps = int(gaps)

    # Check for price anomalies (extreme price movements)
    close_col = None
    if "Close" in df.columns:
        close_col = "Close"
    elif "close" in df.columns:
        close_col = "close"

    if close_col:
        if is_log_space:
            # In log space, check for extreme log differences
            log_changes = pd.to_numeric(df[close_col], errors="coerce").diff().abs()
            log_changes = log_changes.dropna().astype(float)  # Ensure numeric dtype
            extreme_moves = int((log_changes > 0.4).sum())  # >40% daily moves in log space
        else:
            # In price space, check for extreme percentage changes
            price_changes = pd.to_numeric(df[close_col], errors="coerce").pct_change().abs()
            price_changes = price_changes.dropna().astype(float)  # Ensure numeric dtype
            extreme_moves = int((price_changes > 0.5).sum())  # >50% daily moves

        price_anomalies = extreme_moves

    return DataQualityReport(
        total_rows=len(df),
        missing_values=df.isnull().sum().to_dict(),
        duplicate_dates=int(df.index.duplicated().sum()),
        date_gaps=date_gaps,
        price_anomalies=price_anomalies,
        is_log_space=is_log_space,
    )


def fill_missing_data(
    data: Union[pd.DataFrame, OHLCData], method: str = "forward_fill"
) -> Union[pd.DataFrame, OHLCData]:
    """
    Fills missing data using specified method

    Args:
        data: DataFrame with potential missing values or OHLCData object
        method: Method to use ('forward_fill', 'interpolate', 'drop')

    Returns:
        Same type as input with missing data handled
    """
    if isinstance(data, OHLCData):
        # Handle OHLCData objects
        data_filled = data.copy()

        if method == "forward_fill":
            data_filled.data = data_filled.data.ffill()
        elif method == "interpolate":
            data_filled.data = data_filled.data.interpolate(method="linear")
        elif method == "drop":
            data_filled.data = data_filled.data.dropna()
        else:
            raise ValueError(f"Unknown method: {method}")

        return data_filled
    else:
        # Handle DataFrame objects (legacy)
        data_filled = data.copy()

        if method == "forward_fill":
            data_filled = data_filled.ffill()
        elif method == "interpolate":
            data_filled = data_filled.interpolate(method="linear")
        elif method == "drop":
            data_filled = data_filled.dropna()
        else:
            raise ValueError(f"Unknown method: {method}")

        return data_filled


# =============================================================================
# UTILITY FUNCTIONS FOR OHLC DATA
# =============================================================================


def create_ohlc_data(dataframe: pd.DataFrame, symbol: str, timeframe: str = "1d", log_space: bool = True) -> OHLCData:
    """
    Convenience function to create OHLCData from DataFrame.

    Args:
        dataframe: OHLC DataFrame
        symbol: Symbol name
        timeframe: Data timeframe
        log_space: Whether to convert to log space (default True)

    Returns:
        OHLCData object
    """
    ohlc_data = OHLCData(dataframe, symbol, timeframe, is_log_space=False)
    return ohlc_data.to_log_space() if log_space else ohlc_data


def create_multi_market_ohlc(
    dataframes: List[pd.DataFrame], symbols: List[str], timeframe: str = "1d", log_space: bool = True
) -> MultiMarketOHLC:
    """
    Convenience function to create MultiMarketOHLC from DataFrames.

    Args:
        dataframes: List of OHLC DataFrames
        symbols: List of symbol names
        timeframe: Data timeframe
        log_space: Whether to convert to log space (default True)

    Returns:
        MultiMarketOHLC object
    """
    if len(dataframes) != len(symbols):
        raise ValueError("Number of dataframes must match number of symbols")

    markets = []
    for df, symbol in zip(dataframes, symbols):
        ohlc_data = create_ohlc_data(df, symbol, timeframe, log_space)
        markets.append(ohlc_data)

    return MultiMarketOHLC(markets)
