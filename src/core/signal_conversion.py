"""
Signal vocabulary and stateful event-to-position interpreter.

This module is intentionally free of imports from src.core.strategies or any
other module that imports it, preventing circular dependencies.

Usage
-----
from src.core.signal_conversion import SignalCode, events_to_positions

# Generate sparse event signals from a strategy, then resolve to held positions:
events   = strategy.generate_signals(data)          # sparse: 1 / -1 / 2 / 0
positions = events_to_positions(events, allow_long=True, allow_short=False)
# positions: dense {-1, 0, 1} ready for run_backtest
"""

from enum import IntEnum

import numpy as np
import pandas as pd


class SignalCode(IntEnum):
    """
    Universal signal vocabulary. Values emitted by generate_signals() are intents —
    they describe what the strategy wants to do, not what position to hold.

    The interpreter (events_to_positions) converts intents into held positions
    {-1, 0, 1} taking into account the ALLOW_LONG / ALLOW_SHORT capability flags.

    GO_LONG  =  1  : enter long  (or reverse from short to long, if allow_long)
    GO_SHORT = -1  : enter short (or reverse from long to short, if allow_short)
    CLOSE    =  2  : explicit exit to flat, regardless of side or allow flags
    NO_ACTION=  0  : hold current position unchanged
    """

    GO_LONG = 1
    GO_SHORT = -1
    CLOSE = 2
    NO_ACTION = 0


def _process_column(codes: np.ndarray, allow_long: bool, allow_short: bool) -> np.ndarray:
    """
    Core stateful interpreter for a single column of signal codes.

    Processes one bar at a time, carrying position state forward.

    Truth table
    -----------
    position | signal    | allow_short | result
    ---------|-----------|-------------|-------
    flat (0) | GO_LONG   | -           | 1  if allow_long  else 0
    flat (0) | GO_SHORT  | True        | -1
    flat (0) | GO_SHORT  | False       | 0
    long (1) | GO_SHORT  | True        | -1  (reverse)
    long (1) | GO_SHORT  | False       | 0   (close; no short allowed)
    short(-1)| GO_LONG   | -           | 1   if allow_long else 0  (reverse or close)
    any      | CLOSE     | -           | 0
    any      | NO_ACTION | -           | hold

    Parameters
    ----------
    codes : np.ndarray, dtype int, shape (n,)
    allow_long : bool
    allow_short : bool

    Returns
    -------
    np.ndarray, dtype int, shape (n,)  — values in {-1, 0, 1}
    """
    n = len(codes)
    positions = np.zeros(n, dtype=np.intp)
    current = 0  # start flat

    for i in range(n):
        code = int(codes[i])

        if code == SignalCode.GO_LONG:
            if current == -1:
                # Currently short: reverse to long if allowed, else close
                current = 1 if allow_long else 0
            else:
                # Flat or already long: enter long if allowed
                if current == 0 and allow_long:
                    current = 1
                # if already long → stay long (no-op re-entry)

        elif code == SignalCode.GO_SHORT:
            if current == 1:
                # Currently long: reverse to short if allowed, else close to flat
                current = -1 if allow_short else 0
            else:
                # Flat or already short: enter short if allowed
                if current == 0 and allow_short:
                    current = -1
                # if already short → stay short (no-op re-entry)

        elif code == SignalCode.CLOSE:
            current = 0

        # else NO_ACTION (0): hold current unchanged

        positions[i] = current

    return positions


def events_to_positions(
    signals: "pd.Series | pd.DataFrame",
    allow_long: bool,
    allow_short: bool,
) -> "pd.Series | pd.DataFrame":
    """
    Stateful interpreter: converts sparse event signals to dense held positions.

    Each column is processed independently (no state bleeds between columns).
    Output positions are restricted to {-1, 0, 1}.

    Parameters
    ----------
    signals : pd.Series or pd.DataFrame
        Signal codes (SignalCode values) per bar.  Integer dtype expected;
        float NaN values are treated as NO_ACTION (0).
    allow_long : bool
        When True, GO_LONG events can open/reverse to a long position.
        When False, GO_LONG events are ignored.
    allow_short : bool
        When True, GO_SHORT events can open/reverse to a short position.
        When False, GO_SHORT events when flat are ignored; when long they
        close the position to flat instead of reversing.

    Returns
    -------
    pd.Series if input is pd.Series, pd.DataFrame if input is pd.DataFrame.
    Same index (and columns for DataFrame) as the input. dtype int.
    """
    if isinstance(signals, pd.Series):
        codes = signals.fillna(0).values.astype(np.intp)
        positions = _process_column(codes, allow_long, allow_short)
        return pd.Series(positions, index=signals.index, dtype=int)

    if isinstance(signals, pd.DataFrame):
        result = {}
        for col in signals.columns:
            codes = signals[col].fillna(0).values.astype(np.intp)
            result[col] = _process_column(codes, allow_long, allow_short)
        return pd.DataFrame(result, index=signals.index, dtype=int)

    raise TypeError(f"signals must be pd.Series or pd.DataFrame, got {type(signals).__name__}")
