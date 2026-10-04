"""
RSI Range Trading Strategy

Mean reversion inside a detected range, on the RSI oscillator:
- Range filter: at least ``min_frequency`` extreme-threshold crosses (oversold up-crosses
  plus overbought down-crosses) in the previous ``frequency_lookback`` bars.
- Entry: RSI crosses UP through the oversold threshold (30 - openness) while the range
  filter holds -> long. The mirror entry (RSI crosses DOWN through 70 + openness) opens a
  short only when ``ALLOW_SHORT`` is enabled.
- Exit: the first later bar where RSI has reverted to its midline (RSI >= 50 for a long,
  RSI <= 50 for a short). The exit is never gated by the range filter.

Exiting at the midline instead of at the opposite extreme makes each trade span the
reversion leg only (extreme -> mean), which is what a range strategy trades, and frees the
position for the next excursion instead of waiting half an RSI cycle for the opposite cross.
"""

import os
import sys
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import pandas as pd

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, "..", "..", "..")
sys.path.insert(0, project_root)

from src.core.signal_conversion import SignalCode
from src.core.strategies import ParameterCombinationError, Strategy
from src.preprocessing import OHLCData

RSI_MIDLINE = 50.0
BASE_OVERSOLD = 30.0
BASE_OVERBOUGHT = 70.0
DEFAULT_PARAMETERS: Dict[str, Union[int, float]] = {
    "rsi_period": 10,
    "openness": 3,
    "frequency_lookback": 60,
    "min_frequency": 2,
}


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over ``window`` bars, NaN until the window holds ``window`` finite values.

    Uses the running-cumsum arithmetic of the VectorBT indicator this replaces, so results
    are bit-identical to it (a pandas ``rolling().mean()`` associates the sums differently).
    """
    missing = np.isnan(values)
    missing_count = np.cumsum(missing)
    running_sum = np.cumsum(np.where(missing, 0.0, values))
    window_sum = running_sum.copy()
    window_sum[window:] -= running_sum[:-window]
    window_len = np.arange(1, len(values) + 1) - missing_count
    window_len[window:] = window - (missing_count[window:] - missing_count[:-window])
    mean = np.full(len(values), np.nan)
    complete = window_len >= window
    mean[complete] = window_sum[complete] / window_len[complete]
    return mean


def rolling_mean_rsi(prices: pd.Series, window: int) -> pd.Series:
    """RSI from simple trailing means of gains and losses (not Wilder smoothing).

    Same values as ``vectorbt.RSI.run(prices, window=window).rsi`` with its default
    ``ewm=False``: the first ``window`` bars are NaN, a zero-loss window is 100, and a window
    with neither gains nor losses is NaN.
    """
    delta = np.diff(prices.to_numpy(dtype=np.float64), prepend=np.nan)
    gains = np.where(delta < 0, 0.0, delta)
    losses = np.abs(np.where(delta > 0, 0.0, delta))
    with np.errstate(divide="ignore", invalid="ignore"):
        relative_strength = _rolling_mean(gains, window) / _rolling_mean(losses, window)
        rsi = 100 - 100 / (1 + relative_strength)
    return pd.Series(rsi, index=prices.index, name=prices.name)


def _next_index_where(mask: np.ndarray) -> np.ndarray:
    """``out[i]`` = the smallest ``j >= i`` with ``mask[j]``, or ``len(mask)`` when none."""
    n = len(mask)
    candidates = np.where(mask, np.arange(n), n)
    return np.minimum.accumulate(candidates[::-1])[::-1]


def _range_events(
    long_entries: np.ndarray,
    short_entries: np.ndarray,
    next_long_exit: np.ndarray,
    next_short_exit: np.ndarray,
) -> np.ndarray:
    """The ONE position state machine shared by every signal path.

    Flat: take the first eligible entry. Holding: close on the first bar AFTER the entry
    where the exit condition holds; no entry is evaluated on the exit bar. Iterates over
    entry candidates only, jumping straight to each trade's exit bar.

    Args:
        long_entries / short_entries: boolean (T,) entry candidates, already gated by the
            range filter and the capability flags (never both true on one bar).
        next_long_exit / next_short_exit: ``_next_index_where`` of each exit condition.

    Returns:
        (T,) int64 SignalCode events: GO_LONG, GO_SHORT, CLOSE or NO_ACTION.
    """
    n = len(next_long_exit)
    events = np.zeros(n, dtype=np.int64)
    next_free_bar = 0
    for entry in np.flatnonzero(long_entries | short_entries):
        if entry < next_free_bar:
            continue
        is_long = bool(long_entries[entry])
        events[entry] = SignalCode.GO_LONG if is_long else SignalCode.GO_SHORT
        if entry + 1 >= n:
            break
        exit_bar = int((next_long_exit if is_long else next_short_exit)[entry + 1])
        if exit_bar >= n:
            break
        events[exit_bar] = SignalCode.CLOSE
        next_free_bar = exit_bar + 1
    return events


def _held_positions(events: np.ndarray) -> np.ndarray:
    """Dense held positions {-1, 0, 1} of a consistent event column (vectorised carry-forward)."""
    marks = np.full(len(events), np.nan)
    marks[events == SignalCode.GO_LONG] = 1.0
    marks[events == SignalCode.GO_SHORT] = -1.0
    marks[events == SignalCode.CLOSE] = 0.0
    return pd.Series(marks).ffill().fillna(0.0).to_numpy(dtype=np.int64)


def _threshold_crosses(rsi: np.ndarray, oversold: float, overbought: float) -> Tuple[np.ndarray, np.ndarray]:
    """(oversold up-crosses, overbought down-crosses); NaN RSI never crosses."""
    previous = np.concatenate(([np.nan], rsi[:-1]))
    up = (previous <= oversold) & (rsi > oversold)
    down = (previous >= overbought) & (rsi < overbought)
    return up, down


def _crosses_in_previous_bars(crosses: np.ndarray, lookback: int) -> np.ndarray:
    """``out[i]`` = crosses in bars ``[i - lookback, i)``, 0 until a full window exists."""
    cumulative = np.concatenate(([0], np.cumsum(crosses, dtype=np.int64)))
    counts = np.zeros(len(crosses), dtype=np.int64)
    counts[lookback:] = cumulative[lookback:-1] - cumulative[: len(crosses) - lookback]
    return counts


class RSIRangeStrategy(Strategy):
    """
    RSI mean-reversion strategy that trades only inside a detected range.

    Parameters:
    - rsi_period: RSI window, integer >= 2 (default: 10)
    - openness: widens the extremes; oversold = 30 - openness, overbought = 70 + openness (default: 3)
    - frequency_lookback: bars over which the range filter counts extreme crosses (default: 60)
    - min_frequency: extreme crosses required in that window to call the market a range (default: 2)

    Exits at the RSI midline (50); the level is fixed, not a parameter: it is the
    oscillator's neutral point, i.e. the mean a range trade reverts to.
    """

    def _validate_parameters(self) -> None:
        unknown = sorted(set(self.parameters) - set(DEFAULT_PARAMETERS))
        if unknown:
            raise ValueError(
                f"Unknown RSIRangeStrategy parameter(s) {unknown}; expected only {sorted(DEFAULT_PARAMETERS)}"
            )
        for name, default in DEFAULT_PARAMETERS.items():
            self.parameters.setdefault(name, default)

        rsi_period = self.parameters["rsi_period"]
        openness = self.parameters["openness"]
        frequency_lookback = self.parameters["frequency_lookback"]
        min_frequency = self.parameters["min_frequency"]

        if not _is_int(rsi_period) or rsi_period < 2:
            raise ValueError(f"rsi_period must be an integer >= 2, got {rsi_period!r}")
        if (
            isinstance(openness, bool)
            or not isinstance(openness, (int, float))
            or not np.isfinite(openness)
            or openness < 0
        ):
            raise ValueError(f"openness must be a non-negative number, got {openness!r}")
        if BASE_OVERSOLD - openness <= 0:
            raise ValueError(
                f"openness too large: oversold threshold ({BASE_OVERSOLD - openness}) must be positive "
                f"and overbought threshold ({BASE_OVERBOUGHT + openness}) below 100"
            )
        if not _is_int(frequency_lookback) or frequency_lookback <= 0:
            raise ValueError(f"frequency_lookback must be a positive integer, got {frequency_lookback!r}")
        if not _is_int(min_frequency) or min_frequency < 0:
            raise ValueError(f"min_frequency must be a non-negative integer, got {min_frequency!r}")

    def _calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Simple-mean RSI indicator."""
        return rolling_mean_rsi(prices, period)

    def _event_matrix(self, close_prices: pd.Series, combos: List[Dict[str, Any]]) -> np.ndarray:
        """(T, P) int64 events for already-validated combos, sharing every intermediate
        (RSI per period, crosses per period/openness, filter counts per window) across combos."""
        rsi_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        cross_cache: Dict[Tuple[int, float], Tuple[np.ndarray, np.ndarray]] = {}
        count_cache: Dict[Tuple[int, float, int], np.ndarray] = {}
        events = np.zeros((len(close_prices), len(combos)), dtype=np.int64)

        for column, params in enumerate(combos):
            period, openness = params["rsi_period"], params["openness"]
            lookback, min_frequency = params["frequency_lookback"], params["min_frequency"]

            if period not in rsi_cache:
                rsi = self._calculate_rsi(close_prices, period).to_numpy(dtype=np.float64)
                rsi_cache[period] = (rsi, _next_index_where(rsi >= RSI_MIDLINE), _next_index_where(rsi <= RSI_MIDLINE))
            rsi, next_long_exit, next_short_exit = rsi_cache[period]

            if (period, openness) not in cross_cache:
                cross_cache[(period, openness)] = _threshold_crosses(
                    rsi, BASE_OVERSOLD - openness, BASE_OVERBOUGHT + openness
                )
            up, down = cross_cache[(period, openness)]

            if (period, openness, lookback) not in count_cache:
                count_cache[(period, openness, lookback)] = _crosses_in_previous_bars(up | down, lookback)
            in_range = count_cache[(period, openness, lookback)] >= min_frequency

            events[:, column] = _range_events(
                up & in_range & self.ALLOW_LONG,
                down & in_range & self.ALLOW_SHORT,
                next_long_exit,
                next_short_exit,
            )
        return events

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """Sparse SignalCode events: GO_LONG on a filtered oversold up-cross, GO_SHORT on a
        filtered overbought down-cross (only when ALLOW_SHORT), CLOSE at the midline."""
        close_prices = self._ensure_ohlc_data(data)["Close"]
        events = self._event_matrix(close_prices, [self.parameters])[:, 0]
        return pd.Series(events, index=close_prices.index, dtype=np.int64)

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """Dense held positions {-1, 0, 1} from the same state machine as generate_signals."""
        close_prices = self._ensure_ohlc_data(data)["Close"]
        events = self._event_matrix(close_prices, [self.parameters])[:, 0]
        return pd.DataFrame({"holding_signals": _held_positions(events)}, index=close_prices.index)

    def generate_signals_batch(
        self, data: Union[OHLCData, pd.DataFrame], param_combinations: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """Events for every combo; column i equals ``generate_signals`` of combo i bit-for-bit.

        Raises:
            ParameterCombinationError: for the first combo that fails validation (Slice A, PEC1).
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
        oversold = BASE_OVERSOLD - self.parameters["openness"]
        overbought = BASE_OVERBOUGHT + self.parameters["openness"]
        short = (
            f"Enter short: RSI crosses below {overbought:g} inside a range"
            if self.ALLOW_SHORT
            else "Short-side trigger (disabled: long-only)"
        )
        return {
            SignalCode.GO_LONG: f"Enter long: RSI crosses above {oversold:g} inside a range",
            SignalCode.GO_SHORT: short,
            SignalCode.CLOSE: f"Close: RSI reverts to the {RSI_MIDLINE:g} midline",
            SignalCode.NO_ACTION: "No action: hold current position",
        }
