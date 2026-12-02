"""Ex-date drop check shared by every price source: the dirty price must drop by the cash flow on the computed ex-date.

For every payment of at least ``MIN_FLOW`` per 100 original face, the close-to-close change on each trading day around
the computed ex-date is divided by the flow. Pooled over a period, the median ratio must be close to -1 on the ex-date
and close to 0 on the neighbouring days.
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd

from src.ar_bonds.instruments import bond_series, series_of_ticker
from src.ar_bonds.prices import DirtyPriceSeries
from src.ar_bonds.settlement import SettlementRegime, flow_table

MIN_FLOW = 1.0
OFFSETS = (-2, -1, 0, 1, 2)
EX_DATE_BAND = (-1.5, -0.5)
NEIGHBOUR_LIMIT = 0.5


@dataclass(frozen=True)
class DropProfile:
    n_events: int
    median_by_offset: List[float]


def drop_profile(
    prices: Sequence[DirtyPriceSeries],
    calendar: pd.DatetimeIndex,
    regime: SettlementRegime,
    first: pd.Timestamp,
    last: pd.Timestamp,
) -> DropProfile:
    """Median of (price change / flow) at each offset from the ex-date, over flows paid in [first, last]."""
    ratios = []
    for series in prices:
        schedule = bond_series(series_of_ticker(series.ticker)).schedule()
        flows = flow_table(schedule, calendar, regime)
        for pay, ex, amount in zip(flows.payment_days, flows.ex_dates, flows.amounts):
            if pd.isna(ex) or amount < MIN_FLOW or not (first <= pay <= last) or ex not in series.dates:
                continue
            k = series.dates.get_loc(ex)
            if k + min(OFFSETS) - 1 < 0 or k + max(OFFSETS) >= len(series.dates):
                continue
            ratios.append([(series.close[k + o] - series.close[k + o - 1]) / amount for o in OFFSETS])
    return DropProfile(len(ratios), list(np.median(np.array(ratios), axis=0)))


def regime_fits(profile: DropProfile) -> bool:
    ex_median = profile.median_by_offset[OFFSETS.index(0)]
    neighbours = [m for o, m in zip(OFFSETS, profile.median_by_offset) if o != 0]
    return EX_DATE_BAND[0] <= ex_median <= EX_DATE_BAND[1] and all(abs(m) < NEIGHBOUR_LIMIT for m in neighbours)
