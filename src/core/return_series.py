"""Three named, typed return series with a single producer (P2, registry item 20).

``ALL_BARS`` (calendar time, flat bars included as 0.0), ``IN_MARKET_BARS``
(exposure time, flat bars excluded) and ``PER_TRADE`` (decision time, one
summed log return per closed trade) are the ONLY three return-series
conventions in the codebase. Untyped or ad-hoc series construction MUST NOT
be introduced (RS1, RS2) — every consumer obtains a series from the single
producer: ``ReturnSeriesProducer.from_backtest`` (bar backtests, every row valid)
or ``ReturnSeriesProducer.from_carry_ledger`` (carry pair ledgers: one
``log1p(net / capital)`` conversion, invalid window-days carried as NaN under the
required ``valid`` mask).

Default assignment by test family (RS4): equity curve, drawdown and
time-under-water consume ``ALL_BARS``; mean tests, autocorrelation,
resampling and resampling-method selection consume ``IN_MARKET_BARS``; win
rate, expectancy and position sizing (Vince HPRs) consume ``PER_TRADE``.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.carry.errors import CarryCapitalError, CarryRuinError, UnsupportedSeriesKindError
from src.carry.ledger import CarryLedgerResult
from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token

# D3: registers this primitive's cache token.
register_algo_token("return_series", "v1")


class ReturnSeriesKind(Enum):
    """The three named return series. No other convention is registered."""

    ALL_BARS = "all_bars"
    IN_MARKET_BARS = "in_market_bars"
    PER_TRADE = "per_trade"


@dataclass(frozen=True)
class ReturnSeries:
    """One produced return series.

    ``index`` carries bar timestamps for ``ALL_BARS``/``IN_MARKET_BARS`` and
    trade exit dates for ``PER_TRADE``. ``time_in_market`` is always the
    fraction of ``ALL_BARS`` with a non-zero position, regardless of which
    ``kind`` was requested, so a caller can label a scale-sensitive metric
    (e.g. "in-market Sharpe") without re-deriving it (RS5).

    ``valid`` marks rows that carry a real return. Rows where it is False hold
    NaN, so a consumer unaware of the mask fails loudly instead of counting a
    zero. Backtest series are fully valid.
    """

    kind: ReturnSeriesKind
    values: NDArray[np.float64]
    index: pd.Index
    time_in_market: float
    valid: NDArray[np.bool_]


class ReturnSeriesProducer:
    """The single producer of all three named return series (RS2).

    Layers, metrics and simulation code MUST obtain series from this
    producer and MUST NOT construct their own return series inline.
    """

    @staticmethod
    def from_backtest(backtester: Backtester, strategy_idx: int, kind: ReturnSeriesKind) -> ReturnSeries:
        """Produce one named return series from the last ``run_backtest()`` call.

        ``ALL_BARS`` delegates to ``Backtester.net_bar_returns()`` (D2) —
        it is NEVER recomputed here (C2). The other two kinds are derived
        from the same cached matrix-backtest state so all three series stay
        mutually consistent with the engine's Contract A execution.
        """
        all_bar_returns = backtester.net_bar_returns(strategy_idx)  # D2 accessor — raises if not run yet
        # Positions and the aligned index are not exposed by any public Backtester
        # accessor (only net_bar_returns() is, per D2) and backtest.py is P1's
        # exclusive file, out of this module's manifest — so IN_MARKET_BARS reads
        # the SAME cached state net_bar_returns() itself reads internally, rather
        # than recomputing the position mask independently (which would violate
        # RS2's "single producer" contract by giving IN_MARKET_BARS its own,
        # potentially-diverging notion of "in market").
        cache = backtester._matrix_cache
        aligned_index = cache.aligned_index
        positions = cache.signals_matrix[:, strategy_idx]
        in_market_mask = positions != 0
        time_in_market = float(np.mean(in_market_mask)) if len(in_market_mask) > 0 else 0.0

        if kind is ReturnSeriesKind.ALL_BARS:
            return ReturnSeries(
                kind=kind,
                values=all_bar_returns,
                index=aligned_index,
                time_in_market=time_in_market,
                valid=np.ones(len(all_bar_returns), dtype=bool),
            )
        if kind is ReturnSeriesKind.IN_MARKET_BARS:
            return ReturnSeries(
                kind=kind,
                values=all_bar_returns[in_market_mask],
                index=aligned_index[in_market_mask],
                time_in_market=time_in_market,
                valid=np.ones(int(in_market_mask.sum()), dtype=bool),
            )
        if kind is ReturnSeriesKind.PER_TRADE:
            detailed = backtester.extract_trades([strategy_idx])[strategy_idx]
            if detailed.trade_returns is None:
                # extract_trades()'s own contract never returns None (always at
                # least an empty array) — a None here means some caller violated
                # that contract. Fail loudly rather than silently treating it as
                # "zero trades", which would misrepresent invalid data as a real,
                # if uneventful, PER_TRADE series.
                raise ValueError(
                    f"DetailedTradeAnalysis.trade_returns is None for strategy_idx={strategy_idx}; "
                    "extract_trades() should never return None here"
                )
            trade_exit_dates = pd.Index([trade.exit_date for trade in detailed.trades])
            return ReturnSeries(
                kind=kind,
                values=detailed.trade_returns,
                index=trade_exit_dates,
                time_in_market=time_in_market,
                valid=np.ones(len(detailed.trade_returns), dtype=bool),
            )
        raise ValueError(f"Unknown ReturnSeriesKind: {kind}")

    @staticmethod
    def from_carry_ledger(
        ledger: CarryLedgerResult, capital_per_unit_notional: float, kind: ReturnSeriesKind
    ) -> ReturnSeries:
        """Bridge a carry ledger to a series: ``ln(1 + net / c)`` applied once, with an explicit ``valid`` mask.

        Invalid rows hold NaN with ``valid=False``. A valid row with ``net / c <= -1`` raises ``CarryRuinError``.
        ``PER_TRADE`` needs an episode definition and is unsupported in this slice.
        """
        capital = capital_per_unit_notional
        if not (np.isfinite(capital) and capital > 0):
            raise CarryCapitalError(f"capital per unit notional must be finite and positive, got {capital}")
        if kind is ReturnSeriesKind.PER_TRADE:
            raise UnsupportedSeriesKindError("PER_TRADE is not supported for carry ledgers in this slice")
        if np.any(ledger.net[ledger.valid] <= -capital):
            raise CarryRuinError(f"a daily net return is at or below -{capital} (ruin)")
        values = np.where(ledger.valid, np.log1p(np.where(ledger.valid, ledger.net, 0.0) / capital), np.nan)
        mask = np.ones(len(values), dtype=bool) if kind is ReturnSeriesKind.ALL_BARS else ledger.in_market
        return ReturnSeries(
            kind=kind,
            values=values[mask],
            index=ledger.days[mask],
            time_in_market=float(np.mean(ledger.held)),
            valid=ledger.valid[mask],
        )
