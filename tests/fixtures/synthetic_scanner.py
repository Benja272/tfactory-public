"""Synthetic, test-only scanner fixtures (SE4).

One known-edge and one known-no-edge scanner over a 10y, 26-asset universe at
~5 triggers/yr/asset, so the portfolio-wide min-trades gate (DG22) is
genuinely exercised (no single asset individually clears the single-asset
floor) without any research claim riding on either fixture.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.core.strategies import Strategy
from src.preprocessing import OHLCData, create_ohlc_data

N_YEARS = 10
N_BARS = N_YEARS * 365
N_ASSETS = 26
TRIGGER_INTERVAL_DAYS = 73  # ~365/5 -> ~5 triggers/yr/asset
FIRST_TRIGGER_OFFSET = 40  # lets the z-score lookback window fill first

DAILY_SIGMA = 0.01
SPIKE_SIGMA_MULTIPLE = 4.0
HOLDING_PERIOD = 5
DRIFT_PER_DAY = 0.006  # >> round-trip transaction cost, so the injected edge dominates noise

SCANNER_STRATEGY_PARAMS = {
    "zscore_lookback": 20,
    # 3.0 (not the more common 2.5): keeps the spurious false-positive rate
    # from plain Gaussian noise low enough (~0.13%/day) that the OBSERVED
    # trigger density stays close to the SCHEDULED ~5/yr/asset injection
    # rate, rather than being diluted by noise-driven false triggers.
    "zscore_threshold": 3.0,
    "holding_period": HOLDING_PERIOD,
}

# `PortfolioValidationConfig.param_grid` (design §3, Slice B2) is a
# Dict[str, List[Any]] -- this is SCANNER_STRATEGY_PARAMS reshaped into a
# single-value grid per key, for every panel test that still declares one
# fixed, known parameter set rather than exercising a real search.
SCANNER_STRATEGY_GRID = {key: [value] for key, value in SCANNER_STRATEGY_PARAMS.items()}


class ThresholdContinuationScanner(Strategy):
    """Test-only scanner (SE4): detects a large single-day return (a z-score
    over a TRAILING, non-overlapping lookback that excludes the current bar)
    and holds a long position for a fixed number of bars afterward.

    Deliberately simple: the fixture's known-edge / known-no-edge property
    comes from how the underlying price data was generated (see
    ``_build_market``), never from strategy sophistication.
    """

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        for name in ("zscore_lookback", "zscore_threshold", "holding_period"):
            if name not in self.parameters:
                raise ValueError(f"Missing required parameter: {name}")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        lookback = self.parameters["zscore_lookback"]
        threshold = self.parameters["zscore_threshold"]
        holding_period = self.parameters["holding_period"]

        close = ohlc["Close"]
        returns = close.pct_change()
        # Trailing window EXCLUDING the current bar (shift(1) first), so a
        # spike never inflates its own baseline and suppresses its own z-score.
        shifted = returns.shift(1)
        rolling_mean = shifted.rolling(lookback, min_periods=lookback).mean()
        rolling_std = shifted.rolling(lookback, min_periods=lookback).std()
        z = (returns - rolling_mean) / rolling_std
        triggered = z.fillna(0.0) > threshold

        position = np.zeros(len(close), dtype=int)
        bars_remaining = 0
        triggered_values = triggered.values
        for i in range(len(close)):
            if triggered_values[i]:
                bars_remaining = holding_period
            if bars_remaining > 0:
                position[i] = 1
                bars_remaining -= 1

        holding = pd.DataFrame(index=close.index)
        holding["position"] = position
        return holding


def _trigger_indices(n_bars: int) -> List[int]:
    return list(range(FIRST_TRIGGER_OFFSET, n_bars, TRIGGER_INTERVAL_DAYS))


def _build_market(symbol: str, seed: int, inject_edge: bool) -> OHLCData:
    """One synthetic asset: seeded daily noise plus deterministic spike days.

    ``inject_edge=True`` adds a positive drift into the EXACT bars this
    strategy will hold a position after each spike (the executed exposure
    window is one bar after the decided trigger, per the engine's Contract A
    execution shift); ``inject_edge=False`` leaves those bars as plain,
    mean-zero noise. A mean-zero process alone does not mechanically produce
    a negative pooled return -- with zero transaction costs its sign would
    be seed luck. The known-no-edge fixture's pooled return is expected to
    land negative because the DEFAULT ``Backtester`` costs (slippage,
    commission, fixed cost per trade) are charged on every one of the
    universe's ~900 triggers and drag a mean-zero process below zero, not
    because "no edge" implies negative expectation by itself.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=N_BARS, freq="D")
    returns = rng.normal(0.0, DAILY_SIGMA, N_BARS)

    for trigger_idx in _trigger_indices(N_BARS):
        returns[trigger_idx] = SPIKE_SIGMA_MULTIPLE * DAILY_SIGMA
        if inject_edge:
            exposure_start = trigger_idx + 1
            exposure_end = min(N_BARS, trigger_idx + 1 + HOLDING_PERIOD)
            returns[exposure_start:exposure_end] += DRIFT_PER_DAY

    closes = 100.0 * np.cumprod(1.0 + returns)
    df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


def build_known_edge_universe(base_seed: int = 1000) -> List[OHLCData]:
    """26-asset, 10y universe with a real, exploitable post-spike continuation."""
    return [_build_market(f"EDGE{i:02d}", base_seed + i, inject_edge=True) for i in range(N_ASSETS)]


def build_known_no_edge_universe(base_seed: int = 2000) -> List[OHLCData]:
    """26-asset, 10y universe: same trigger mechanism, no injected drift."""
    return [_build_market(f"NOEDGE{i:02d}", base_seed + i, inject_edge=False) for i in range(N_ASSETS)]


def count_triggers_per_asset_per_year(markets: List[OHLCData]) -> Dict[str, float]:
    """Observed trigger density (SE4), measured through the SAME detection
    rule the strategy itself applies to the real position stream -- not
    merely asserted from the injection schedule.
    """
    strategy = ThresholdContinuationScanner(SCANNER_STRATEGY_PARAMS)
    years = N_BARS / 365.0
    density = {}
    for market in markets:
        positions = strategy.resolve_positions(market, allow_long=True, allow_short=False)
        entries = int(((positions != 0) & (positions.shift(1).fillna(0) == 0)).sum())
        density[market.symbol] = entries / years
    return density
