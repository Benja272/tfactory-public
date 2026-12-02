"""Total-return series crediting cash flows on ex-dates, and the twin-pair relative series.

The flow of an ex-date is credited on the first series day on or after it, unless that is the first series day
(no previous close to return from) or there is none. The daily log total return into day ``t`` is
``ln((p[t] + cf[t]) / p[t-1])``; ``log_return[0]`` is NaN.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.ar_bonds.errors import HeldOutError, PairMismatchError, PriceSeriesError
from src.ar_bonds.instruments import TwinPair
from src.ar_bonds.prices import DirtyPriceSeries, assert_admitted
from src.ar_bonds.settlement import FlowTable


def credited_flows(dates: pd.DatetimeIndex, flows: FlowTable) -> NDArray[np.float64]:
    """Cash flow per 100 original face credited on each day of ``dates``."""
    cf = np.zeros(len(dates))
    for day, amount in zip(flows.ex_dates, flows.amounts):
        if pd.isna(day):
            continue
        k = int(dates.searchsorted(day))
        if 0 < k < len(dates):
            cf[k] += amount
    return cf


@dataclass(frozen=True)
class TotalReturnSeries:
    ticker: str
    dates: pd.DatetimeIndex
    price: NDArray[np.float64]
    cash_flow: NDArray[np.float64]
    log_return: NDArray[np.float64]

    def index(self) -> NDArray[np.float64]:
        """Total-return index, 1 on the first day."""
        return np.exp(np.concatenate([[0.0], np.cumsum(self.log_return[1:])]))


def total_return(prices: DirtyPriceSeries, dates: pd.DatetimeIndex, flows: FlowTable) -> TotalReturnSeries:
    """Total-return series of ``prices`` on ``dates`` (each date must carry a price)."""
    assert_admitted(dates, prices.admitted_until)
    pos = prices.dates.get_indexer(dates)
    if (pos < 0).any():
        raise PriceSeriesError(f"{prices.ticker}: no price on {dates[pos < 0][0].date()}")
    price, cf = prices.close[pos], credited_flows(dates, flows)
    r = np.full(len(dates), np.nan)
    r[1:] = np.log((price[1:] + cf[1:]) / price[:-1])
    return TotalReturnSeries(prices.ticker, dates, price, cf, r)


@dataclass(frozen=True)
class PairTotalReturn:
    pair: TwinPair
    dates: pd.DatetimeIndex
    bonar: TotalReturnSeries
    globl: TotalReturnSeries

    @property
    def relative(self) -> NDArray[np.float64]:
        """Daily relative log total return ``ln TR_bonar - ln TR_global`` from the previous pair day."""
        return self.bonar.log_return - self.globl.log_return


def build_pair(pair: TwinPair, bonar: DirtyPriceSeries, globl: DirtyPriceSeries, flows: FlowTable) -> PairTotalReturn:
    """Pair days are the days both legs traded (volume > 0); both legs get the shared series flows."""
    if flows.series is not pair.series:
        raise PairMismatchError(f"flow table of series {flows.series.value} given for pair series {pair.series.value}")
    if (bonar.ticker, globl.ticker) != (pair.bonar, pair.globl):
        raise PairMismatchError(f"legs {bonar.ticker}/{globl.ticker} do not match pair {pair.bonar}/{pair.globl}")
    if bonar.admitted_until != globl.admitted_until:
        raise HeldOutError(f"{pair.bonar}/{pair.globl}: legs admitted until different dates")
    dates = bonar.traded().dates.intersection(globl.traded().dates).sort_values()
    return PairTotalReturn(pair, dates, total_return(bonar, dates, flows), total_return(globl, dates, flows))
