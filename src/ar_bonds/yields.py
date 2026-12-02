"""Yield to maturity of a dirty price per 100 original face.

Convention (kept from the research library it replaces): annual effective compounding, ``price = sum cf_i *
(1 + y) ** -tau_i`` with ``tau_i = ACT/365F`` years from the settlement date to the nominal payment date (not the
rolled payment day). The root is searched in ``[-0.5, 10]`` with Brent's method (``xtol = 1e-12``). Modified
duration is the Macaulay duration over ``1 + y``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import brentq

from src.ar_bonds.errors import RemainingFlowError, YieldNotBracketedError
from src.ar_bonds.settlement import FlowTable

YIELD_BRACKET = (-0.5, 10.0)
YIELD_XTOL = 1e-12
DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class YieldResult:
    ytm: float  # annual effective
    modified_duration: float  # years


@dataclass(frozen=True)
class RemainingFlows:
    """Flows still attached to a dirty price traded on ``trade_date`` and settled on ``settlement``."""

    trade_date: pd.Timestamp
    settlement: pd.Timestamp
    pay_dates: pd.DatetimeIndex
    amounts: NDArray[np.float64]


def year_fractions(settlement: pd.Timestamp, pay_dates: pd.DatetimeIndex) -> NDArray[np.float64]:
    return (pay_dates - settlement).days.to_numpy(np.float64) / DAYS_PER_YEAR


def _price_error(y: float, taus: NDArray[np.float64], amounts: NDArray[np.float64], price: float) -> float:
    return float(np.sum(amounts * (1 + y) ** (-taus)) - price)


def yield_to_maturity(
    price: float, settlement: pd.Timestamp, pay_dates: pd.DatetimeIndex, amounts: NDArray[np.float64]
) -> YieldResult:
    if len(pay_dates) == 0 or (pay_dates <= settlement).any():
        raise RemainingFlowError(f"flows must be non-empty and paid after settlement {settlement.date()}")
    taus = year_fractions(settlement, pay_dates)
    lo, hi = YIELD_BRACKET
    if _price_error(lo, taus, amounts, price) * _price_error(hi, taus, amounts, price) > 0:
        raise YieldNotBracketedError(f"price {price} has no yield in [{lo}, {hi}] on {settlement.date()}")
    y = brentq(_price_error, lo, hi, args=(taus, amounts, price), xtol=YIELD_XTOL)
    pv = amounts * (1 + y) ** (-taus)
    return YieldResult(float(y), float(np.sum(taus * pv) / np.sum(pv)) / (1 + y))


def remaining_flows(table: FlowTable, trade_date: pd.Timestamp, settlement: pd.Timestamp) -> RemainingFlows:
    """Flows whose ex-date is after ``trade_date`` or unknown (after the calendar)."""
    keep = table.ex_dates.isna() | (table.ex_dates > trade_date)
    pays = table.nominal_dates[keep]
    if (pays <= settlement).any():
        raise RemainingFlowError(f"remaining flow paid on or before settlement {settlement.date()}")
    return RemainingFlows(trade_date, settlement, pays, table.amounts[keep])
