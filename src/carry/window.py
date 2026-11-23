"""Frozen data window, per-market exclusions and the window-day map.

A window-day ``D`` holds the stamps in ``(D 00:00, D+1 00:00]``, so a stamp at ``D 00:00`` belongs to day ``D-1``.
Admission never filters: a leaking stamp or day raises, and the edge must drop excluded rows itself.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple, Union

import pandas as pd

from src.carry.errors import SeriesFormatError, WindowLeakError

_ONE_DAY = pd.Timedelta(days=1)


class WindowRole(Enum):
    """Why the window exists: development look or held-out look."""

    DEVELOPMENT = "development"
    HELD_OUT = "held_out"


def window_day(stamps: Union[pd.Timestamp, pd.DatetimeIndex]) -> Union[pd.Timestamp, pd.DatetimeIndex]:
    """Map tz-aware UTC stamps to their tz-naive window-day: ``ceil(stamp, "D") - 1 day``."""
    if stamps.tz is None or str(stamps.tz) != "UTC":
        raise SeriesFormatError("stamps must be tz-aware UTC")
    return (stamps.ceil("D") - _ONE_DAY).tz_localize(None)


@dataclass(frozen=True)
class ExclusionWindow:
    """Window-days ``first_day..last_day`` (inclusive) in which one market's data must not be admitted."""

    market_key: str
    first_day: pd.Timestamp
    last_day: pd.Timestamp

    def __post_init__(self) -> None:
        if self.first_day > self.last_day:
            raise SeriesFormatError("exclusion first_day is after last_day")


@dataclass(frozen=True)
class DataWindow:
    """Closed ``[first_stamp, last_stamp]`` window with per-market exclusions. Series enter only through it."""

    first_stamp: pd.Timestamp
    last_stamp: pd.Timestamp
    role: WindowRole
    exclusions: Tuple[ExclusionWindow, ...]

    def __post_init__(self) -> None:
        for stamp in (self.first_stamp, self.last_stamp):
            window_day(stamp)  # validates tz-aware UTC
        if self.first_stamp > self.last_stamp:
            raise SeriesFormatError("window first_stamp is after last_stamp")

    @property
    def first_day(self) -> pd.Timestamp:
        return window_day(self.first_stamp)

    @property
    def last_day(self) -> pd.Timestamp:
        return window_day(self.last_stamp)

    def admit_stamps(self, market_key: str, stamps: pd.DatetimeIndex) -> None:
        """Raise ``WindowLeakError`` for a stamp outside the window or inside the market's exclusion."""
        if len(stamps) == 0:
            return
        if stamps.min() < self.first_stamp or stamps.max() > self.last_stamp:
            raise WindowLeakError(f"{market_key}: stamp outside [{self.first_stamp}, {self.last_stamp}]")
        self._check_exclusions(market_key, window_day(stamps))

    def admit_days(self, market_key: str, days: pd.DatetimeIndex) -> None:
        """Raise ``WindowLeakError`` for a window-day outside the window or inside the market's exclusion."""
        if len(days) == 0:
            return
        if days.min() < self.first_day or days.max() > self.last_day:
            raise WindowLeakError(f"{market_key}: day outside [{self.first_day}, {self.last_day}]")
        self._check_exclusions(market_key, days)

    def _check_exclusions(self, market_key: str, days: pd.DatetimeIndex) -> None:
        for exclusion in self.exclusions:
            if (
                exclusion.market_key == market_key
                and ((days >= exclusion.first_day) & (days <= exclusion.last_day)).any()
            ):
                raise WindowLeakError(
                    f"{market_key}: data inside exclusion {exclusion.first_day}..{exclusion.last_day}"
                )
