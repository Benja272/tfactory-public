"""Typed carry series, fee schedules, spread provenance and markets.

Funding is stored per settlement with its covered hours; a positive rate means longs pay. Every array is copied
and made read-only at construction, and every index must be sorted and unique.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.carry.errors import FeeScheduleError, MissingSpreadError, SeriesFormatError
from src.carry.window import DataWindow


class SpreadProvenance(Enum):
    """Where a half-spread comes from. ASSUMED is a value the caller asserts and must say so."""

    ESTIMATED = "estimated"
    RECORDED = "recorded"
    ASSUMED = "assumed"


def as_of_positions(index: pd.DatetimeIndex, query: pd.DatetimeIndex) -> NDArray[np.int64]:
    """Position of the last ``index`` entry at or before each ``query`` entry, ``-1`` when none."""
    return np.searchsorted(index.values, query.values, side="right") - 1


def _frozen(values: NDArray, name: str, length: int) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64, copy=True)
    if array.shape != (length,):
        raise SeriesFormatError(f"{name} must have {length} entries, got shape {array.shape}")
    array.flags.writeable = False
    return array


def _check_index(index: pd.DatetimeIndex, name: str, utc: bool) -> None:
    if not isinstance(index, pd.DatetimeIndex) or not (index.is_monotonic_increasing and index.is_unique):
        raise SeriesFormatError(f"{name} must be a sorted, unique DatetimeIndex")
    is_utc = index.tz is not None and str(index.tz) == "UTC"
    if utc != is_utc or (not utc and index.tz is not None):
        raise SeriesFormatError(f"{name} must be {'tz-aware UTC' if utc else 'tz-naive'}")


@dataclass(frozen=True)
class FundingSettlements:
    """Per-settlement funding rates, positive = longs pay, each covering ``covered_hours`` in ``(0, 24]``."""

    stamps: pd.DatetimeIndex
    rates: NDArray[np.float64]
    covered_hours: NDArray[np.float64]

    def __post_init__(self) -> None:
        _check_index(self.stamps, "funding stamps", utc=True)
        object.__setattr__(self, "rates", _frozen(self.rates, "rates", len(self.stamps)))
        object.__setattr__(self, "covered_hours", _frozen(self.covered_hours, "covered_hours", len(self.stamps)))
        if not (np.all(np.isfinite(self.rates)) and np.all((self.covered_hours > 0) & (self.covered_hours <= 24))):
            raise SeriesFormatError("funding rates must be finite and covered_hours must lie in (0, 24]")


@dataclass(frozen=True)
class PriceObservations:
    """Prices stamped at the instant they refer to (candle close time)."""

    stamps: pd.DatetimeIndex
    prices: NDArray[np.float64]

    def __post_init__(self) -> None:
        _check_index(self.stamps, "price stamps", utc=True)
        object.__setattr__(self, "prices", _frozen(self.prices, "prices", len(self.stamps)))
        if not np.all(np.isfinite(self.prices) & (self.prices > 0)):
            raise SeriesFormatError("prices must be finite and positive")


@dataclass(frozen=True)
class SpreadLookup:
    """As-of half-spreads (NaN before the first observation) and the age in days of each observation used."""

    half_spreads: NDArray[np.float64]
    age_days: NDArray[np.float64]


@dataclass(frozen=True)
class SpreadSeries:
    """Half-spread observations per day with a mandatory provenance tag, read as-of."""

    days: pd.DatetimeIndex
    half_spreads: NDArray[np.float64]
    provenance: SpreadProvenance

    def __post_init__(self) -> None:
        _check_index(self.days, "spread days", utc=False)
        object.__setattr__(self, "half_spreads", _frozen(self.half_spreads, "half_spreads", len(self.days)))
        if not isinstance(self.provenance, SpreadProvenance):
            raise SeriesFormatError("spread provenance must be a SpreadProvenance tag")
        if not np.all(np.isfinite(self.half_spreads) & (self.half_spreads >= 0)):
            raise SeriesFormatError("half-spreads must be finite and at least 0")

    def as_of(self, days: pd.DatetimeIndex) -> SpreadLookup:
        positions = as_of_positions(self.days, days)
        found = positions >= 0
        safe = np.maximum(positions, 0)
        age = (days.values - self.days.values[safe]) / np.timedelta64(1, "D")
        return SpreadLookup(
            half_spreads=np.where(found, self.half_spreads[safe], np.nan),
            age_days=np.where(found, age, np.nan),
        )


@dataclass(frozen=True)
class FeeSchedule:
    """Step function of taker rates: the rate in force on day ``D`` is the last effective day ``<= D``."""

    effective_days: pd.DatetimeIndex
    taker_rates: NDArray[np.float64]

    def __post_init__(self) -> None:
        _check_index(self.effective_days, "fee effective_days", utc=False)
        object.__setattr__(self, "taker_rates", _frozen(self.taker_rates, "taker_rates", len(self.effective_days)))
        if len(self.effective_days) == 0 or not np.all(np.isfinite(self.taker_rates) & (self.taker_rates >= 0)):
            raise FeeScheduleError("a fee schedule needs at least one finite rate that is at least 0")

    def rate_on(self, days: pd.DatetimeIndex) -> NDArray[np.float64]:
        """Rate in force on each day, NaN before the first effective day."""
        positions = as_of_positions(self.effective_days, days)
        return np.where(positions >= 0, self.taker_rates[np.maximum(positions, 0)], np.nan)


@dataclass(frozen=True)
class MarketSpec:
    """A market's identity, fees, mandatory spread series and inclusive ``first_day..end_day`` span."""

    key: str
    fees: FeeSchedule
    spread: SpreadSeries
    first_day: pd.Timestamp
    end_day: pd.Timestamp

    def __post_init__(self) -> None:
        if not isinstance(self.spread, SpreadSeries):
            raise MissingSpreadError(f"{self.key}: a spread series is mandatory")
        if self.first_day > self.end_day:
            raise SeriesFormatError(f"{self.key}: first_day is after end_day")


@dataclass(frozen=True)
class Market:
    """Raw per-settlement funding and prices of one market, on its own calendar."""

    spec: MarketSpec
    funding: FundingSettlements
    prices: PriceObservations


@dataclass(frozen=True)
class DailyMarket:
    """One market aggregated to window-days. NaN marks an invalid day, never zero."""

    spec: MarketSpec
    window: DataWindow
    days: pd.DatetimeIndex
    funding: NDArray[np.float64]
    close: NDArray[np.float64]

    def __post_init__(self) -> None:
        _check_index(self.days, "daily days", utc=False)
        object.__setattr__(self, "funding", _frozen(self.funding, "funding", len(self.days)))
        object.__setattr__(self, "close", _frozen(self.close, "close", len(self.days)))
