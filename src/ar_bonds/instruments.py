"""The 2020-restructuring Bonares (AL/AE, local law) and Globales (GD, NY law) of series 29, 30, 35, 38 and 41.

Twins share one cash-flow schedule per 100 original face. Nominal payment dates are January 9 and July 9 from
2021-01-09; the payment day is the first trading day of the market calendar on or after the nominal date
(``src.ar_bonds.settlement``). A coupon step applies to periods starting on or after its date; the period coupon is
``outstanding * annual_rate_pct / 100 / 2``.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.ar_bonds.errors import ScheduleError, UnknownSeriesError

FIRST_NOMINAL = pd.Timestamp("2021-01-01")
LAST_NOMINAL = pd.Timestamp("2041-07-01")
PAYMENT_DAY_OFFSET = pd.Timedelta(days=8)  # first of the month + 8 days = the 9th
RUN_OFF_TOLERANCE = 1e-9


class SeriesCode(Enum):
    S29 = "29"
    S30 = "30"
    S35 = "35"
    S38 = "38"
    S41 = "41"


@dataclass(frozen=True)
class Amortization:
    """``installments`` semiannual installments of ``amount`` per 100 original face from ``first_date``."""

    first_date: pd.Timestamp
    installments: int
    amount: float


@dataclass(frozen=True)
class CouponStep:
    """Annual coupon rate in percent for periods starting on or after ``period_start``."""

    period_start: pd.Timestamp
    annual_rate_pct: float


@dataclass(frozen=True)
class CashFlowSchedule:
    """Per nominal payment date: coupon, amortization and the outstanding face before the payment (per 100)."""

    series: SeriesCode
    nominal_dates: pd.DatetimeIndex
    coupons: NDArray[np.float64]
    amortizations: NDArray[np.float64]
    outstanding: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = len(self.nominal_dates)
        if not (self.nominal_dates.is_monotonic_increasing and self.nominal_dates.is_unique):
            raise ScheduleError(f"series {self.series.value}: nominal dates must be sorted and unique")
        for name in ("coupons", "amortizations", "outstanding"):
            array = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if array.shape != (n,) or not np.all(np.isfinite(array)):
                raise ScheduleError(f"series {self.series.value}: {name} must hold {n} finite values")
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @property
    def amounts(self) -> NDArray[np.float64]:
        """Cash flow per nominal date: coupon + amortization."""
        return self.coupons + self.amortizations


@dataclass(frozen=True)
class BondSeries:
    code: SeriesCode
    amortizations: Tuple[Amortization, ...]
    coupon_steps: Tuple[CouponStep, ...]

    def annual_rate_pct(self, period_start: pd.Timestamp) -> float:
        rates = [s.annual_rate_pct for s in self.coupon_steps if s.period_start <= period_start]
        if not rates:
            raise UnknownSeriesError(f"series {self.code.value}: no coupon step on or before {period_start.date()}")
        return rates[-1]

    def schedule(self) -> CashFlowSchedule:
        """Nominal flows until the outstanding face runs off (below ``RUN_OFF_TOLERANCE``)."""
        amort_by_date = {}
        for a in self.amortizations:
            days = pd.date_range(a.first_date.replace(day=1), periods=a.installments, freq="6MS") + PAYMENT_DAY_OFFSET
            for d in days:
                amort_by_date[d] = amort_by_date.get(d, 0.0) + a.amount
        residual = 100.0
        dates, coupons, amorts, outstanding = [], [], [], []
        for d in pd.date_range(FIRST_NOMINAL, LAST_NOMINAL, freq="6MS") + PAYMENT_DAY_OFFSET:
            amort = amort_by_date.get(d, 0.0)
            dates.append(d)
            coupons.append(residual * self.annual_rate_pct(d - pd.DateOffset(months=6)) / 100 / 2)
            amorts.append(amort)
            outstanding.append(residual)
            residual -= amort
            if residual <= RUN_OFF_TOLERANCE:
                break
        return CashFlowSchedule(
            self.code, pd.DatetimeIndex(dates), np.array(coupons), np.array(amorts), np.array(outstanding)
        )


@dataclass(frozen=True)
class TwinPair:
    bonar: str
    globl: str
    series: SeriesCode


def _step(day: str, rate: float) -> CouponStep:
    return CouponStep(pd.Timestamp(day), rate)


def _amort(day: str, installments: int, amount: float) -> Amortization:
    return Amortization(pd.Timestamp(day), installments, amount)


SERIES: Tuple[BondSeries, ...] = (
    BondSeries(SeriesCode.S29, (_amort("2025-01-09", 10, 10.0),), (_step("2020-01-01", 1.0),)),
    BondSeries(
        SeriesCode.S30,
        (_amort("2024-07-09", 1, 4.0), _amort("2025-01-09", 12, 8.0)),
        (_step("2020-01-01", 0.125), _step("2021-07-09", 0.5), _step("2023-07-09", 0.75), _step("2027-07-09", 1.75)),
    ),
    BondSeries(
        SeriesCode.S35,
        (_amort("2031-01-09", 10, 10.0),),
        (
            _step("2020-01-01", 0.125),
            _step("2021-07-09", 1.125),
            _step("2022-07-09", 1.5),
            _step("2023-07-09", 3.625),
            _step("2024-07-09", 4.125),
            _step("2027-07-09", 4.75),
            _step("2028-07-09", 5.0),
        ),
    ),
    BondSeries(
        SeriesCode.S38,
        (_amort("2027-07-09", 22, 100 / 22),),
        (
            _step("2020-01-01", 0.125),
            _step("2021-07-09", 2.0),
            _step("2022-07-09", 3.875),
            _step("2023-07-09", 4.25),
            _step("2024-07-09", 5.0),
        ),
    ),
    BondSeries(
        SeriesCode.S41,
        (_amort("2028-01-09", 28, 100 / 28),),
        (_step("2020-01-01", 0.125), _step("2021-07-09", 2.5), _step("2022-07-09", 3.5), _step("2029-07-09", 4.875)),
    ),
)

TWIN_PAIRS: Tuple[TwinPair, ...] = (
    TwinPair("AL29", "GD29", SeriesCode.S29),
    TwinPair("AL30", "GD30", SeriesCode.S30),
    TwinPair("AL35", "GD35", SeriesCode.S35),
    TwinPair("AE38", "GD38", SeriesCode.S38),
    TwinPair("AL41", "GD41", SeriesCode.S41),
)


def bond_series(code: SeriesCode) -> BondSeries:
    return next(s for s in SERIES if s.code is code)


def series_of_ticker(ticker: str) -> SeriesCode:
    for pair in TWIN_PAIRS:
        if ticker in (pair.bonar, pair.globl):
            return pair.series
    raise UnknownSeriesError(f"{ticker} is not a 2020-restructuring Bonar/Global of series 29, 30, 35, 38 or 41")
