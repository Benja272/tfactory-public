"""Daily dirty price series, the price-source port and the admission guard.

A series is admitted up to an explicit ``admitted_until`` date chosen by the caller (e.g. the research development
end); constructing one with a later row raises ``HeldOutError``, so a held-out row cannot enter a computation.
"""

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.ar_bonds.errors import HeldOutError, PriceSeriesError


def assert_admitted(dates: pd.DatetimeIndex, admitted_until: pd.Timestamp) -> None:
    if len(dates) and dates.max() > admitted_until:
        raise HeldOutError(f"row dated {dates.max().date()} is after the admission end {admitted_until.date()}")


@dataclass(frozen=True)
class DirtyPriceSeries:
    """Daily bar of one ticker: open, high, low and close (dirty, per 100 original face, accrued interest included)
    and traded volume. High and low are stored as the vendor gives them (they may not contain open and close)."""

    ticker: str
    dates: pd.DatetimeIndex
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]
    volume: NDArray[np.float64]
    admitted_until: pd.Timestamp

    def __post_init__(self) -> None:
        if not isinstance(self.dates, pd.DatetimeIndex) or self.dates.tz is not None:
            raise PriceSeriesError(f"{self.ticker}: dates must be a tz-naive DatetimeIndex")
        if not (self.dates.is_monotonic_increasing and self.dates.is_unique):
            raise PriceSeriesError(f"{self.ticker}: dates must be sorted and unique")
        assert_admitted(self.dates, self.admitted_until)
        n = len(self.dates)
        for name in ("open", "high", "low", "close", "volume"):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if array.shape != (n,):
                raise PriceSeriesError(f"{self.ticker}: {name} must have {n} entries, got shape {array.shape}")
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        for name in ("open", "high", "low", "close"):
            prices = getattr(self, name)
            if not np.all(np.isfinite(prices) & (prices > 0)):
                raise PriceSeriesError(f"{self.ticker}: {name} must be finite and positive")
        if not np.all(np.isfinite(self.volume) & (self.volume >= 0)):
            raise PriceSeriesError(f"{self.ticker}: volume must be finite and non-negative")

    def traded(self) -> "DirtyPriceSeries":
        """Days with positive volume."""
        keep = self.volume > 0
        return DirtyPriceSeries(
            self.ticker,
            self.dates[keep],
            self.open[keep],
            self.high[keep],
            self.low[keep],
            self.close[keep],
            self.volume[keep],
            self.admitted_until,
        )


@runtime_checkable
class PriceSource(Protocol):
    def load(self, ticker: str, admitted_until: pd.Timestamp) -> DirtyPriceSeries:
        """Every row of ``ticker`` dated on or before ``admitted_until``."""
        ...


def union_calendar(series: Sequence[DirtyPriceSeries]) -> pd.DatetimeIndex:
    """Market calendar: every date on which any of the series has a row (volume zero included)."""
    days = pd.DatetimeIndex([])
    for s in series:
        days = days.union(s.dates)
    return days.sort_values()
