"""
Trend RSI Reversal Strategy (long-only)

Buys a short pullback inside an uptrend, on a short-period RSI:
- Trend filter: Close_t > SMA200_t, the simple mean of the last 200 closes including bar t.
  No entry while the SMA is still NaN (the first 199 bars).
- Entry: while flat, RSI(p) crosses UP through the oversold level L at bar t:
  RSI_{t-1} < L <= RSI_t, with the trend filter holding at t.
- Exit: the first later bar where RSI(p) >= 50. With this simple-mean RSI that is
  Close_t >= Close_{t-p} (except windows with no price change, where RSI is NaN).
  The exit is never gated by the trend filter.

The RSI is ``rolling_mean_rsi`` from the RSI Range strategy, imported rather than copied,
so both strategies share one pinned implementation (decision D-013). The SMA length is a
fixed class constant, not a parameter.
"""

import os
import sys
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, "..", "..", "..")
sys.path.insert(0, project_root)

from src.core.signal_conversion import SignalCode
from src.core.strategies import ParameterCombinationError, Strategy
from src.preprocessing import OHLCData
from strategies.cvx_rsi_range.strategy.rsi_range_strategy import rolling_mean_rsi

TREND_SMA_LENGTH = 200
RSI_MIDLINE = 50.0
DEFAULT_PARAMETERS: Dict[str, Union[int, float]] = {
    "rsi_period": 3,
    "oversold_level": 15,
}


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _next_index_where(mask: np.ndarray) -> np.ndarray:
    """``out[i]`` = the smallest ``j >= i`` with ``mask[j]``, or ``len(mask)`` when none."""
    n = len(mask)
    candidates = np.where(mask, np.arange(n), n)
    return np.minimum.accumulate(candidates[::-1])[::-1]


def _reversal_events(entries: np.ndarray, next_exit: np.ndarray) -> np.ndarray:
    """The ONE position state machine shared by every signal path.

    Flat: take the first eligible entry. Holding: close on the first bar AFTER the entry
    where the exit condition holds; no entry is evaluated on the exit bar. Iterates over
    entry candidates only, jumping straight to each trade's exit bar.

    Args:
        entries: boolean (T,) entry candidates, already gated by the trend filter.
        next_exit: ``_next_index_where`` of the exit condition.

    Returns:
        (T,) int64 SignalCode events: GO_LONG, CLOSE or NO_ACTION.
    """
    n = len(next_exit)
    events = np.zeros(n, dtype=np.int64)
    next_free_bar = 0
    for entry in np.flatnonzero(entries):
        if entry < next_free_bar:
            continue
        events[entry] = SignalCode.GO_LONG
        if entry + 1 >= n:
            break
        exit_bar = int(next_exit[entry + 1])
        if exit_bar >= n:
            break
        events[exit_bar] = SignalCode.CLOSE
        next_free_bar = exit_bar + 1
    return events


def _held_positions(events: np.ndarray) -> np.ndarray:
    """Dense held positions {0, 1} of a consistent event column (vectorised carry-forward)."""
    marks = np.full(len(events), np.nan)
    marks[events == SignalCode.GO_LONG] = 1.0
    marks[events == SignalCode.CLOSE] = 0.0
    return pd.Series(marks).ffill().fillna(0.0).to_numpy(dtype=np.int64)


def _up_crosses(rsi: np.ndarray, level: float) -> np.ndarray:
    """``RSI_{t-1} < level <= RSI_t``; NaN RSI never crosses."""
    previous = np.concatenate(([np.nan], rsi[:-1]))
    return (previous < level) & (rsi >= level)


class TrendRSIReversalStrategy(Strategy):
    """
    Long-only RSI pullback strategy that buys only above the 200-bar simple moving average.

    Parameters:
    - rsi_period: RSI window, integer >= 2 (default: 3)
    - oversold_level: RSI level whose up-cross triggers the entry, a number in (0, 50) (default: 15)

    Defaults are the mid-grid combo of the declared 4 x 4 grid. The exit level (50, the RSI
    midline) and the trend SMA length (200) are fixed, not parameters.
    """

    TREND_SMA_LENGTH: int = TREND_SMA_LENGTH

    def _validate_parameters(self) -> None:
        unknown = sorted(set(self.parameters) - set(DEFAULT_PARAMETERS))
        if unknown:
            raise ValueError(
                f"Unknown TrendRSIReversalStrategy parameter(s) {unknown}; expected only {sorted(DEFAULT_PARAMETERS)}"
            )
        for name, default in DEFAULT_PARAMETERS.items():
            self.parameters.setdefault(name, default)

        rsi_period = self.parameters["rsi_period"]
        oversold_level = self.parameters["oversold_level"]

        if not _is_int(rsi_period) or rsi_period < 2:
            raise ValueError(f"rsi_period must be an integer >= 2, got {rsi_period!r}")
        if (
            isinstance(oversold_level, bool)
            or not isinstance(oversold_level, (int, float, np.integer, np.floating))
            or not np.isfinite(oversold_level)
            or not 0 < oversold_level < RSI_MIDLINE
        ):
            raise ValueError(f"oversold_level must be a number in (0, {RSI_MIDLINE:g}), got {oversold_level!r}")

    def _calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Simple-mean RSI indicator (shared with RSIRangeStrategy)."""
        return rolling_mean_rsi(prices, period)

    def _event_matrix(self, close_prices: pd.Series, combos: List[Dict[str, Any]]) -> np.ndarray:
        """(T, P) int64 events for already-validated combos, sharing the trend filter across all
        combos and the RSI and its exit index per period."""
        close = close_prices.to_numpy(dtype=np.float64)
        sma = close_prices.rolling(TREND_SMA_LENGTH).mean().to_numpy(dtype=np.float64)
        in_uptrend = close > sma
        rsi_cache: Dict[int, tuple] = {}
        events = np.zeros((len(close_prices), len(combos)), dtype=np.int64)

        for column, params in enumerate(combos):
            period = params["rsi_period"]
            if period not in rsi_cache:
                rsi = self._calculate_rsi(close_prices, period).to_numpy(dtype=np.float64)
                rsi_cache[period] = (rsi, _next_index_where(rsi >= RSI_MIDLINE))
            rsi, next_exit = rsi_cache[period]
            entries = _up_crosses(rsi, params["oversold_level"]) & in_uptrend & self.ALLOW_LONG
            events[:, column] = _reversal_events(entries, next_exit)
        return events

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """Sparse SignalCode events: GO_LONG on a trend-filtered oversold up-cross, CLOSE at the
        first later bar with RSI >= 50."""
        close_prices = self._ensure_ohlc_data(data)["Close"]
        events = self._event_matrix(close_prices, [self.parameters])[:, 0]
        return pd.Series(events, index=close_prices.index, dtype=np.int64)

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """Dense held positions {0, 1} from the same state machine as generate_signals."""
        close_prices = self._ensure_ohlc_data(data)["Close"]
        events = self._event_matrix(close_prices, [self.parameters])[:, 0]
        return pd.DataFrame({"holding_signals": _held_positions(events)}, index=close_prices.index)

    def generate_signals_batch(
        self, data: Union[OHLCData, pd.DataFrame], param_combinations: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """Events for every combo; column i equals ``generate_signals`` of combo i bit-for-bit.

        Raises:
            ParameterCombinationError: for the first combo that fails validation (PEC1).
        """
        close_prices = self._ensure_ohlc_data(data)["Close"]
        validated = []
        for index, params in enumerate(param_combinations):
            try:
                validated.append(self.__class__(dict(params), color=self.color).parameters)
            except ValueError as error:
                raise ParameterCombinationError(index, params, error) from error

        return pd.DataFrame(
            self._event_matrix(close_prices, validated),
            index=close_prices.index,
            columns=[f"strategy_{i}" for i in range(len(validated))],
        )

    def signal_legend(self) -> Dict[int, str]:
        period = self.parameters["rsi_period"]
        level = self.parameters["oversold_level"]
        return {
            SignalCode.GO_LONG: (
                f"Enter long: RSI({period}) crosses up through {level:g} while Close is above its "
                f"{TREND_SMA_LENGTH}-bar SMA"
            ),
            SignalCode.GO_SHORT: "Short-side trigger (disabled: long-only)",
            SignalCode.CLOSE: f"Close: RSI({period}) reaches the {RSI_MIDLINE:g} midline",
            SignalCode.NO_ACTION: "No action: hold current position",
        }
