"""Vectorised carry ledger in exact simple terms per unit notional.

Row ``j`` holds the book given by the path for window-day ``j``, so no shift is applied here. Fills on an invalid
row are carried forward to the next valid row, and costs with no later valid row land on a terminal flat row that
is always valid. Booking is forward only, which keeps rows up to ``D-1`` unchanged when data are cut at ``D 00:00``.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.carry.errors import FeeScheduleError, MarketSpanError, MissingSpreadError, SeriesFormatError, WindowLeakError
from src.carry.series import DailyMarket, SpreadProvenance

_ONE_DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class HoldingsPath:
    """Contiguous daily path of holdings in ``{-1, 0, +1}`` units of notional per leg, row ``k`` = ``universe[k]``."""

    days: pd.DatetimeIndex
    holdings: NDArray[np.int8]

    def __post_init__(self) -> None:
        if not isinstance(self.days, pd.DatetimeIndex) or self.days.tz is not None or len(self.days) == 0:
            raise SeriesFormatError("path days must be a non-empty tz-naive DatetimeIndex")
        if not (np.diff(self.days.values) == np.timedelta64(1, "D")).all():
            raise SeriesFormatError("path days must be contiguous daily")
        holdings = np.array(self.holdings, dtype=np.int8, copy=True)
        if holdings.ndim != 2 or holdings.shape[1] != len(self.days) or not np.isin(holdings, (-1, 0, 1)).all():
            raise SeriesFormatError("holdings must be a (K, N) array with values in {-1, 0, 1}")
        holdings.flags.writeable = False
        object.__setattr__(self, "holdings", holdings)


@dataclass(frozen=True)
class CarryLedgerResult:
    """Per-row terms (``N`` path days plus one terminal flat row). ``held`` is any non-zero position."""

    market_keys: Tuple[str, ...]
    days: pd.DatetimeIndex
    funding: NDArray[np.float64]
    basis: NDArray[np.float64]
    fees: NDArray[np.float64]
    spread: NDArray[np.float64]
    net: NDArray[np.float64]
    fills: NDArray[np.int64]
    valid: NDArray[np.bool_]
    held: NDArray[np.bool_]
    in_market: NDArray[np.bool_]
    spread_provenance: Tuple[SpreadProvenance, ...]
    max_spread_age_days: float


def compute_carry_ledger(universe: Tuple[DailyMarket, ...], path: HoldingsPath) -> CarryLedgerResult:
    """``net = funding + basis - fees - spread`` per row; funding is paid by longs, basis is exact simple."""
    k_count, n = len(universe), len(path.days)
    if k_count == 0 or path.holdings.shape[0] != k_count:
        raise SeriesFormatError("holdings must have one row per market in the universe")
    window = universe[0].window
    if any(market.window != window for market in universe):
        raise WindowLeakError("all markets must share one DataWindow")
    if path.days[0] < window.first_day or path.days[-1] > window.last_day:
        raise WindowLeakError("path days must lie inside the data window")

    days_ext = path.days.append(pd.DatetimeIndex([path.days[-1] + _ONE_DAY]))
    held_k = path.holdings != 0
    funding_k, return_k = np.zeros((k_count, n)), np.zeros((k_count, n))
    ok = np.zeros((k_count, n), dtype=bool)
    fee_rate, half_spread, spread_age = (np.zeros((k_count, n + 1)) for _ in range(3))
    for k, market in enumerate(universe):
        spec = market.spec
        if (held_k[k] & ((path.days < spec.first_day) | (path.days > spec.end_day))).any():
            raise MarketSpanError(f"{spec.key}: held outside {spec.first_day}..{spec.end_day}")
        close = pd.Series(market.close, index=market.days)
        funding_k[k] = pd.Series(market.funding, index=market.days).reindex(path.days).to_numpy()
        today, yesterday = close.reindex(path.days).to_numpy(), close.reindex(path.days - _ONE_DAY).to_numpy()
        return_k[k] = today / yesterday - 1.0
        excluded = np.zeros(n, dtype=bool)
        for exclusion in window.exclusions:
            if exclusion.market_key == spec.key:
                excluded |= (path.days >= exclusion.first_day) & (path.days <= exclusion.last_day)
        ok[k] = np.isfinite(funding_k[k]) & np.isfinite(return_k[k]) & ~excluded
        fee_rate[k] = spec.fees.rate_on(days_ext)
        lookup = spec.spread.as_of(days_ext)
        half_spread[k], spread_age[k] = lookup.half_spreads, lookup.age_days

    sides = path.holdings.astype(np.float64)
    funding = np.append(-np.where(held_k, sides * funding_k, 0.0).sum(axis=0), 0.0)
    basis = np.append(np.where(held_k, sides * return_k, 0.0).sum(axis=0), 0.0)
    valid = np.append((~held_k | ok).all(axis=0), True)
    on = np.append(held_k.any(axis=0), False)

    # Fills: a close into a flat day is booked on the last positioned day; open and switch fills on the new book.
    padded = np.concatenate(
        [np.zeros((k_count, 1), dtype=np.int8), path.holdings, np.zeros((k_count, 1), dtype=np.int8)], axis=1
    )
    delta = np.abs(np.diff(padded.astype(np.int64), axis=1))
    next_delta = np.concatenate([delta[:, 1:], np.zeros((k_count, 1), dtype=np.int64)], axis=1)
    fills_raw = delta * on + next_delta * ~np.append(on[1:], False)
    filled = fills_raw > 0
    if np.isnan(fee_rate[filled]).any():
        raise FeeScheduleError("a fill has no taker fee in force")
    if np.isnan(half_spread[filled]).any():
        raise MissingSpreadError("a fill has no spread observation at or before it")

    # Forward-only carry: each raw row books on the first valid row at or after it (the terminal row is valid).
    rows = np.arange(n + 1)
    target = np.minimum.accumulate(np.where(valid, rows, n)[::-1])[::-1]
    fees = np.bincount(target, weights=(fills_raw * np.where(filled, fee_rate, 0.0)).sum(axis=0), minlength=n + 1)
    spread = np.bincount(target, weights=(fills_raw * np.where(filled, half_spread, 0.0)).sum(axis=0), minlength=n + 1)
    fills = np.bincount(target, weights=fills_raw.sum(axis=0), minlength=n + 1).astype(np.int64)
    funding, basis = np.where(valid, funding, np.nan), np.where(valid, basis, np.nan)
    return CarryLedgerResult(
        market_keys=tuple(market.spec.key for market in universe),
        days=days_ext,
        funding=funding,
        basis=basis,
        fees=fees,
        spread=spread,
        net=funding + basis - fees - spread,
        fills=fills,
        valid=valid,
        held=on,
        in_market=on | (fills > 0),
        spread_provenance=tuple(market.spec.spread.provenance for market in universe),
        max_spread_age_days=float(spread_age[filled].max()) if filled.any() else 0.0,
    )
