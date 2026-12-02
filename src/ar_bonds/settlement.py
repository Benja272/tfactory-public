"""Settlement regime as data, payment days and ex-dates on a market calendar.

A regime is an ordered tuple of ``SettlementLag(effective_from, lag)``: a trade dated ``d`` settles ``lag(d)``
trading days later, where ``lag(d)`` is the lag of the last entry with ``effective_from <= d``.

Ex-date definition. Let ``k`` be the calendar position of the payment day. A trade on ``calendar[i]`` settles on
``calendar[i + lag(calendar[i])]``. The ex-date is the first trading day ``calendar[i]`` whose trades settle on or
after the payment day (``i + lag(calendar[i]) >= k``): the buyer no longer settles by the record date, the trading
day before payment. With a constant lag ``L`` this is ``calendar[k - L]``; a single-entry regime with lag 1 is the
former rule ``calendar[k - 1]``. Across a switch the lag of the trade date applies, so a payment two days after a
T+2 to T+1 switch keeps the T+2 ex-date. The ex-date is unknown (``None``) when it lies before the calendar.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.ar_bonds.errors import CalendarError, ExDateCollisionError, SettlementRegimeError
from src.ar_bonds.instruments import CashFlowSchedule, SeriesCode


@dataclass(frozen=True)
class SettlementLag:
    effective_from: pd.Timestamp
    lag: int


@dataclass(frozen=True)
class SettlementRegime:
    entries: Tuple[SettlementLag, ...]

    def __post_init__(self) -> None:
        if not self.entries:
            raise SettlementRegimeError("a settlement regime needs at least one entry")
        starts = pd.DatetimeIndex([e.effective_from for e in self.entries])
        if not (starts.is_monotonic_increasing and starts.is_unique):
            raise SettlementRegimeError("regime entries must be sorted by a unique effective_from")
        if any(not isinstance(e.lag, int) or e.lag < 1 for e in self.entries):
            raise SettlementRegimeError("every settlement lag must be an integer >= 1")

    @property
    def max_lag(self) -> int:
        return max(e.lag for e in self.entries)

    def lag_on(self, day: pd.Timestamp) -> int:
        lags = [e.lag for e in self.entries if e.effective_from <= day]
        if not lags:
            raise SettlementRegimeError(f"no settlement lag in force on {day.date()}")
        return lags[-1]


# BYMA contado normal: T+2 until CNV RG 1000 (2024-05-08) took effect at BYMA on 2024-05-27, T+1 since. Verified
# against the snapshot: the dirty price drops on the ex-date this regime gives (tests/unit/test_ar_bonds_exdate_data.py).
BYMA_T1_START = pd.Timestamp("2024-05-27")
BYMA_CONTADO_NORMAL = SettlementRegime(
    (SettlementLag(pd.Timestamp("2000-01-01"), 2), SettlementLag(BYMA_T1_START, 1)),
)


def check_calendar(calendar: pd.DatetimeIndex) -> None:
    if not isinstance(calendar, pd.DatetimeIndex) or calendar.tz is not None or len(calendar) == 0:
        raise CalendarError("a market calendar must be a non-empty tz-naive DatetimeIndex")
    if not (calendar.is_monotonic_increasing and calendar.is_unique):
        raise CalendarError("a market calendar must be sorted and unique")


def payment_day(nominal: pd.Timestamp, calendar: pd.DatetimeIndex) -> Optional[pd.Timestamp]:
    """First trading day on or after ``nominal``; ``None`` when it lies after the calendar."""
    check_calendar(calendar)
    if nominal < calendar[0]:
        raise CalendarError(f"payment day of {nominal.date()} is unknowable before the calendar start")
    k = int(calendar.searchsorted(nominal))
    return calendar[k] if k < len(calendar) else None


def ex_date(pay_day: pd.Timestamp, calendar: pd.DatetimeIndex, regime: SettlementRegime) -> Optional[pd.Timestamp]:
    """Ex-date of a payment made on trading day ``pay_day`` (module docstring); ``None`` before the calendar."""
    check_calendar(calendar)
    k = int(calendar.searchsorted(pay_day))
    if k >= len(calendar) or calendar[k] != pay_day:
        raise CalendarError(f"payment day {pay_day.date()} is not a trading day of the calendar")
    for i in range(max(0, k - regime.max_lag), k + 1):
        lag = regime.lag_on(calendar[i])
        if i + lag >= k:
            return None if (i == 0 and lag > k) else calendar[i]
    raise SettlementRegimeError(f"no ex-date found for payment day {pay_day.date()}")


@dataclass(frozen=True)
class FlowTable:
    """Flows of one series whose ex-date is on the calendar or after it (``NaT`` payment and ex-date)."""

    series: SeriesCode
    nominal_dates: pd.DatetimeIndex
    payment_days: pd.DatetimeIndex
    ex_dates: pd.DatetimeIndex
    amounts: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = len(self.nominal_dates)
        if len(self.payment_days) != n or len(self.ex_dates) != n:
            raise CalendarError(f"series {self.series.value}: flow table columns must have {n} entries")
        known = self.ex_dates[~self.ex_dates.isna()]
        if not known.is_unique:
            raise ExDateCollisionError(f"series {self.series.value}: two payments share an ex-date")
        amounts = np.array(self.amounts, dtype=np.float64, copy=True)
        if amounts.shape != (n,):
            raise CalendarError(f"series {self.series.value}: amounts must have {n} entries")
        amounts.flags.writeable = False
        object.__setattr__(self, "amounts", amounts)


def flow_table(schedule: CashFlowSchedule, calendar: pd.DatetimeIndex, regime: SettlementRegime) -> FlowTable:
    """Payment day and ex-date of every flow. Flows whose ex-date precedes the calendar are dropped; flows paid
    after the calendar keep ``NaT`` payment day and ex-date (still attached to the price)."""
    check_calendar(calendar)
    rows = []
    for nominal, amount in zip(schedule.nominal_dates, schedule.amounts):
        if nominal > calendar[-1]:
            rows.append((nominal, pd.NaT, pd.NaT, amount))
            continue
        day = calendar[int(calendar.searchsorted(nominal))]
        ex = ex_date(day, calendar, regime)
        if ex is not None:
            rows.append((nominal, day, ex, amount))
    if not rows:
        raise CalendarError(f"series {schedule.series.value}: every flow precedes the calendar")
    nominal, pay, ex, amounts = zip(*rows)
    return FlowTable(
        schedule.series,
        pd.DatetimeIndex(nominal),
        pd.DatetimeIndex(pay),
        pd.DatetimeIndex(ex),
        np.array(amounts, dtype=np.float64),
    )
