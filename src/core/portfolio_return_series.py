"""Single portfolio-level aggregator over the three named return series (RS7, C2).

``PortfolioReturnSeriesProducer.from_panel`` NEVER builds a series inline: it
composes per-asset series obtained from the merged single producer,
``ReturnSeriesProducer.from_backtest`` (RS2). This module owns exactly one
formula, the cross-sectional aggregation rule for ``ALL_BARS`` (design §4,
C2): log returns are NOT additive across assets at the same bar, so the
portfolio bar return is computed in SIMPLE space and converted back —

    r_portfolio,t = log(1 + sum_i(w_i * (exp(r_i,t) - 1)))

with equal weights ``w_i = 1/N`` (equal notional per universe slot) in v1.
"""

from dataclasses import dataclass
from types import ModuleType
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.return_series import ReturnSeries, ReturnSeriesKind, ReturnSeriesProducer
from src.simulation.gpu_backend import ArrayLike

# D3: registers this primitive's cache token. Bumped v1->v2 when `_all_bars`
# switched from `@` to `aggregate_cross_sectional`'s ordered accumulation
# (design §2/§9): panel outputs may move by <=1 ULP once.
register_algo_token("portfolio_return_series", "v2")


def aggregate_cross_sectional(
    per_asset_log_returns: List[ArrayLike], weights: NDArray[np.float64], xp: ModuleType = np
) -> ArrayLike:
    """The ONE cross-sectional aggregation formula (design §1-2, Contradiction
    C2): ``log(1 + sum_i(w_i * (exp(r_i) - 1)))``, log returns are NOT
    additive across assets at the same bar, so the combination happens in
    SIMPLE space and is converted back.

    Pure and shape-agnostic: each element of ``per_asset_log_returns`` may be
    a (T,) array (today's single-column ALL_BARS caller, `_all_bars` below)
    or a (T,P) array (the batched panel grid path, `panel_grid_evaluator.py`)
    — both callers share this ONE function (C2's "one function for both
    callers").

    Uses an ORDERED accumulation over assets (a running sum in ``weights``'
    order), not ``per_asset_matrix @ weights``: at panel scale (many assets)
    this differs from the old ``@`` path by AT MOST 1 ULP per bar from
    floating-point summation order (verified empirically: identical to the
    bit for N=2, ~1e-18 absolute drift for N=26). The `portfolio_return_series`
    cache token is bumped for this reason (design §9).

    xp-generic (design §7): ``xp`` is ``numpy`` or ``cupy`` and every array in
    ``per_asset_log_returns`` lives on it, with any leading axes (e.g. a
    (C, T, P) chunk of permutation replicates). Inputs are cast to float64
    first and the accumulator is float64 (GP3), whatever dtype arrives.

    Args:
        per_asset_log_returns: one array per asset, in the SAME order as
            ``weights``, all the same shape.
        weights: one weight per asset (host array), same order as
            ``per_asset_log_returns``.
        xp: the array module the inputs live on.

    Returns:
        Array of the same shape as each input, in log space, on ``xp``.
    """
    if not per_asset_log_returns:
        raise ValueError("per_asset_log_returns must contain at least one asset")
    if len(per_asset_log_returns) != len(weights):
        raise ValueError(
            f"per_asset_log_returns has {len(per_asset_log_returns)} asset(s) but weights has {len(weights)}"
        )
    accumulator = xp.zeros_like(per_asset_log_returns[0], dtype=xp.float64)
    for asset_log_returns, weight in zip(per_asset_log_returns, weights):
        accumulator = accumulator + float(weight) * xp.expm1(asset_log_returns.astype(xp.float64, copy=False))
    return xp.log1p(accumulator)


@dataclass(frozen=True)
class PortfolioReturnSeries:
    """One produced portfolio-level return series (RS7).

    ``time_in_market`` is always the PORTFOLIO union-mask fraction (any asset
    holding a non-zero position), recorded separately from
    ``per_asset_time_in_market`` (design §4: "portfolio time_in_market
    recorded separately from per-asset values").
    """

    kind: ReturnSeriesKind
    values: NDArray[np.float64]
    index: pd.Index
    time_in_market: float
    per_asset_time_in_market: Dict[str, float]


def _per_asset_all_bars(backtesters: Dict[str, Backtester]) -> Dict[str, ReturnSeries]:
    """The single producer's ALL_BARS series for every asset (RS2: never inline)."""
    return {
        symbol: ReturnSeriesProducer.from_backtest(bt, 0, ReturnSeriesKind.ALL_BARS)
        for symbol, bt in backtesters.items()
    }


def _union_in_market_mask(backtesters: Dict[str, Backtester]) -> NDArray[np.bool_]:
    """Bars where ANY asset holds a non-zero position (design §4, IN_MARKET_BARS)."""
    masks = [bt._matrix_cache.signals_matrix[:, 0] != 0 for bt in backtesters.values()]
    return np.logical_or.reduce(masks)


class PortfolioReturnSeriesProducer:
    """The single producer of every portfolio-level named return series (RS7)."""

    @staticmethod
    def from_panel(
        backtesters: Dict[str, Backtester],
        weights: Optional[Dict[str, float]] = None,
        kind: ReturnSeriesKind = ReturnSeriesKind.ALL_BARS,
    ) -> PortfolioReturnSeries:
        if not backtesters:
            raise ValueError("backtesters must contain at least one asset")
        if weights is not None:
            missing_symbols = sorted(set(backtesters) - set(weights))
            if missing_symbols:
                raise ValueError(
                    f"weights is missing required symbol(s): {missing_symbols} "
                    f"(backtesters declares {sorted(backtesters)})"
                )
            weights_sum = sum(weights.values())
            if abs(weights_sum - 1.0) > 1e-9:
                raise ValueError(f"weights must sum to 1.0 (within 1e-9) — actual sum is {weights_sum}")
        resolved_weights = (
            weights if weights is not None else {symbol: 1.0 / len(backtesters) for symbol in backtesters}
        )

        if kind is ReturnSeriesKind.ALL_BARS:
            return PortfolioReturnSeriesProducer._all_bars(backtesters, resolved_weights)
        if kind is ReturnSeriesKind.IN_MARKET_BARS:
            return PortfolioReturnSeriesProducer._in_market_bars(backtesters, resolved_weights)
        if kind is ReturnSeriesKind.PER_TRADE:
            return PortfolioReturnSeriesProducer._per_trade(backtesters)
        raise ValueError(f"Unknown ReturnSeriesKind: {kind}")

    @staticmethod
    def _all_bars(backtesters: Dict[str, Backtester], weights: Dict[str, float]) -> PortfolioReturnSeries:
        per_asset = _per_asset_all_bars(backtesters)
        symbols = list(per_asset.keys())
        base_index = per_asset[symbols[0]].index
        for symbol in symbols:
            if not per_asset[symbol].index.equals(base_index):
                raise ValueError(f"ALL_BARS series for {symbol!r} is not aligned to the panel index")

        # C2: log returns are NOT additive across assets — aggregate in simple
        # space via the single shared formula, then convert back to log space.
        weight_vector = np.array([weights[s] for s in symbols])
        portfolio_log_returns = aggregate_cross_sectional([per_asset[s].values for s in symbols], weight_vector)

        union_mask = _union_in_market_mask(backtesters)
        return PortfolioReturnSeries(
            kind=ReturnSeriesKind.ALL_BARS,
            values=portfolio_log_returns,
            index=base_index,
            time_in_market=float(np.mean(union_mask)) if len(union_mask) else 0.0,
            per_asset_time_in_market={s: per_asset[s].time_in_market for s in symbols},
        )

    @staticmethod
    def _in_market_bars(backtesters: Dict[str, Backtester], weights: Dict[str, float]) -> PortfolioReturnSeries:
        all_bars = PortfolioReturnSeriesProducer._all_bars(backtesters, weights)
        union_mask = _union_in_market_mask(backtesters)
        return PortfolioReturnSeries(
            kind=ReturnSeriesKind.IN_MARKET_BARS,
            values=all_bars.values[union_mask],
            index=all_bars.index[union_mask],
            time_in_market=all_bars.time_in_market,
            per_asset_time_in_market=all_bars.per_asset_time_in_market,
        )

    @staticmethod
    def _per_trade(backtesters: Dict[str, Backtester]) -> PortfolioReturnSeries:
        symbols = list(backtesters.keys())
        per_asset = {
            s: ReturnSeriesProducer.from_backtest(backtesters[s], 0, ReturnSeriesKind.PER_TRADE) for s in symbols
        }

        # Assets with zero closed trades contribute an empty series — excluded
        # here so an all-flat asset never touches the concatenation/append
        # (avoids both a pandas empty-entry dtype warning and a spurious
        # length mismatch), matching PV1's "no NaN propagation" requirement.
        non_empty_symbols = [s for s in symbols if len(per_asset[s].values) > 0]
        all_values = (
            np.concatenate([per_asset[s].values for s in non_empty_symbols]) if non_empty_symbols else np.array([])
        )
        if not non_empty_symbols:
            all_index = pd.Index([])
        elif len(non_empty_symbols) == 1:
            all_index = per_asset[non_empty_symbols[0]].index
        else:
            all_index = per_asset[non_empty_symbols[0]].index.append(
                [per_asset[s].index for s in non_empty_symbols[1:]]
            )
        # Multiset UNION of every asset's closed trades, ORDERED by exit date.
        order = np.argsort(all_index.values, kind="stable") if len(all_index) else np.array([], dtype=int)
        ordered_values = all_values[order]
        ordered_index = all_index[order]

        union_mask = _union_in_market_mask(backtesters)
        return PortfolioReturnSeries(
            kind=ReturnSeriesKind.PER_TRADE,
            values=ordered_values,
            index=ordered_index,
            time_in_market=float(np.mean(union_mask)) if len(union_mask) else 0.0,
            per_asset_time_in_market={s: per_asset[s].time_in_market for s in symbols},
        )
