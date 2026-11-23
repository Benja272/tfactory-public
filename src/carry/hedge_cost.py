"""Side-dependent hedge cost, a pure elementwise function of side and the sign of the hedge carry."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.carry.errors import SeriesFormatError


@dataclass(frozen=True)
class SideRates:
    """Decimal per-day cost of holding the long or the short hedge side."""

    long: float
    short: float

    def __post_init__(self) -> None:
        if not (self.long >= 0 and self.short >= 0):
            raise SeriesFormatError("hedge side rates must be at least 0")


@dataclass(frozen=True)
class HedgeCostModel:
    """Rates when the hedge pays carry, rates when it receives, and whether received carry is forfeited."""

    paying: SideRates
    receiving: SideRates
    forfeits_receiving_carry: bool


def hedge_cost(model: HedgeCostModel, side: NDArray[np.int64], hedge_carry: NDArray[np.float64]) -> NDArray[np.float64]:
    """Per-day cost for ``side`` in ``{-1, 0, +1}``. Carry exactly 0 counts as paying; a flat side costs 0."""
    if not np.isin(side, (-1, 0, 1)).all():
        raise SeriesFormatError("side must take values in {-1, 0, +1}")
    if not np.isfinite(hedge_carry[side != 0]).all():
        raise SeriesFormatError("a held side needs a finite hedge carry")
    receiving = hedge_carry > 0
    rate = np.where(
        side > 0,
        np.where(receiving, model.receiving.long, model.paying.long),
        np.where(receiving, model.receiving.short, model.paying.short),
    )
    forfeited = np.where(receiving & model.forfeits_receiving_carry, hedge_carry, 0.0)
    return np.where(side == 0, 0.0, rate + forfeited)
