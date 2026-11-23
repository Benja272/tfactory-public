"""Aggregation of raw funding and prices to window-days.

Window-day ``D`` reads only stamps in ``(D 00:00, D+1 00:00]``, so no shift is applied anywhere and cutting the
data at ``D 00:00`` leaves every row up to ``D-1`` unchanged.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.carry.errors import CoverageRuleError, SeriesFormatError
from src.carry.series import DailyMarket, Market
from src.carry.window import DataWindow, window_day


@dataclass(frozen=True)
class CoverageRule:
    """Minimum summed covered hours for a day's funding to be valid."""

    min_covered_hours: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.min_covered_hours) and 0 < self.min_covered_hours <= 24):
            raise CoverageRuleError(f"min_covered_hours must lie in (0, 24], got {self.min_covered_hours}")


def aggregate_market(
    window: DataWindow, market: Market, *, coverage: CoverageRule, price_staleness: pd.Timedelta
) -> DailyMarket:
    """Aggregate to contiguous window-days. A day below coverage, or without a fresh close, is NaN, never zero.

    Daily funding is ``24 * sum(rate) / sum(covered_hours)``. The close of ``D`` is the last price stamped within
    ``price_staleness`` before ``D+1 00:00``.
    """
    if price_staleness <= pd.Timedelta(0):
        raise SeriesFormatError("price_staleness must be positive")
    key, spec = market.spec.key, market.spec
    window.admit_stamps(key, market.funding.stamps)
    window.admit_stamps(key, market.prices.stamps)
    window.admit_days(key, spec.spread.days)

    funding_days = window_day(market.funding.stamps)
    price_days = window_day(market.prices.stamps)
    days = pd.date_range(min(funding_days.min(), price_days.min()), max(funding_days.max(), price_days.max()), freq="D")

    sums = (
        pd.DataFrame({"rate": market.funding.rates, "hours": market.funding.covered_hours}).groupby(funding_days).sum()
    )
    covered = sums["hours"].reindex(days).fillna(0.0).to_numpy()
    daily_rate = (24.0 * sums["rate"] / sums["hours"]).reindex(days).to_numpy()
    funding = np.where(covered >= coverage.min_covered_hours, daily_rate, np.nan)

    fresh = (market.prices.stamps.ceil("D") - market.prices.stamps) < price_staleness
    close = pd.Series(market.prices.prices[fresh], index=price_days[fresh]).groupby(level=0).last()
    return DailyMarket(spec=spec, window=window, days=days, funding=funding, close=close.reindex(days).to_numpy())
