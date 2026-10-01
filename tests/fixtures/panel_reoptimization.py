"""Test-only fixtures for panel per-window re-optimization (Slice D).

A small no-edge N6 panel searched over a real multi-value grid, so every
walk-forward window genuinely re-selects its parameters, plus a handful of
hand-built strategies that each isolate one contract: a strategy that never
trades (every window gated out), one that only starts trading after a fixed
date (the first window gated out, later ones admitted), one whose positions
depend on the whole slice (breaks prefix reuse), and a one-bar-lookahead
strategy with its causal counterpart (the 1-bar extension guard).
"""

import dataclasses
from typing import Dict, List, Optional, Type

import numpy as np
import pandas as pd

from src.core.strategies import Strategy
from src.core.validation.base.config_classes import PortfolioValidationConfig, WalkForwardLayerConfig, WindowType
from src.core.validation.base.execution_context import LayerExecutionContext
from src.preprocessing import MultiMarketOHLC
from src.simulation.calibration.null_generators import NullSample, n6_asset_panel
from src.simulation.calibration.panel_adapter import N6PanelOHLCAdapter

N6_START_DATE = "2020-01-01"
N6_N_ASSETS = 4
N6_N_OBS = 320

REOPT_GRID: Dict[str, List[float]] = {
    "lookback": [2, 5, 13],
    "threshold": [-0.005, 0.0, 0.005],
}
"""3 x 3 = 9 combinations of `PanelMomentumCalibrationStrategy`: small enough
for the fast suite, large enough that windows pick different winners."""

LATE_START = pd.Timestamp(N6_START_DATE) + pd.Timedelta(days=130)
"""`LateStarterStrategy` holds no position before this date: with
`reopt_wf_config()`'s first training span `[0, 120)` the first window has no
trade at all, while the second span `[0, 170)` holds 40 tradeable days."""


def n6_sample(seed: int, rho: float = 0.5, n_assets: int = N6_N_ASSETS, n_obs: int = N6_N_OBS) -> NullSample:
    return n6_asset_panel(rho=rho, n_assets=n_assets, n_obs=n_obs, seed=seed)


def n6_universe(sample: NullSample) -> MultiMarketOHLC:
    return N6PanelOHLCAdapter(start_date=N6_START_DATE).build(sample)


def perturb_from(sample: NullSample, first_bar: int, seed: int) -> NullSample:
    """The same sample with every return at bar >= `first_bar` redrawn:
    bars before `first_bar` stay bit-identical."""
    values = sample.values.copy()
    rng = np.random.default_rng(seed)
    values[first_bar:] = rng.normal(0.0, 0.01, size=values[first_bar:].shape)
    return dataclasses.replace(sample, values=values)


def reopt_wf_config(
    window_type: WindowType = WindowType.INCREMENTAL,
    warmup_bars: int = 25,
    enable_causality_check: bool = True,
) -> WalkForwardLayerConfig:
    """Four windows over `N6_N_OBS` bars: OOS starts at 120, 170, 220, 270;
    the last window ends at the series end (no bar to extend by)."""
    return WalkForwardLayerConfig(
        train_size=120,
        step_size=50,
        min_oos_size=40,
        warmup_bars=warmup_bars,
        window_type=window_type,
        enable_bootstrap_test=False,
        enable_causality_check=enable_causality_check,
    )


def panel_context(
    universe: MultiMarketOHLC,
    strategy_class: Type[Strategy],
    param_grid: Dict[str, list],
    random_state: int = 7,
    data_boundaries: Optional[Dict[str, int]] = None,
) -> LayerExecutionContext:
    return LayerExecutionContext(
        data=universe.markets[0],
        strategy_class=strategy_class,
        optimizer=None,
        memory_cache={},
        random_state=random_state,
        universe=universe,
        portfolio_config=PortfolioValidationConfig(param_grid=param_grid),
        data_boundaries=data_boundaries,
    )


class _HoldingStrategy(Strategy):
    """Shared plumbing: subclasses define `_held(close) -> np.ndarray`."""

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        return None

    def _held(self, close: pd.Series) -> np.ndarray:
        raise NotImplementedError

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        ohlc = self._ensure_ohlc_data(data)
        close = ohlc["Close"]
        return pd.Series(self._held(close), index=close.index, dtype=int).to_frame(name="position")


class NeverTradesStrategy(_HoldingStrategy):
    """Always flat: every grid column is gated out in every window."""

    def _held(self, close):
        return np.zeros(len(close), dtype=int)


class LateStarterStrategy(_HoldingStrategy):
    """Flat before `LATE_START`; afterwards long on alternating blocks of
    `period` calendar days. Date-based, so a bar's position never depends on
    where the slice starts or ends (causal and slice-invariant)."""

    def _held(self, close):
        period = int(self.parameters["period"])
        day_blocks = (close.index.dayofyear // period) % 2 == 0
        return np.where((close.index >= LATE_START) & day_blocks, 1, 0)


class FullSeriesDemeanStrategy(_HoldingStrategy):
    """NOT prefix-stable: long while the close sits above the mean of the
    WHOLE slice it was given, so the same bar gets a different position on a
    shorter slice."""

    def _held(self, close):
        return np.where(close.to_numpy() > close.to_numpy().mean() + self.parameters["offset"], 1, 0)


class PeekNextBarStrategy(_HoldingStrategy):
    """One-bar lookahead: long at bar t when bar t+1 closes higher."""

    def _held(self, close):
        return np.where(close.shift(-1).to_numpy() > close.to_numpy() + self.parameters["offset"], 1, 0)


class PriorBarStrategy(_HoldingStrategy):
    """`PeekNextBarStrategy` with the offending shift removed: long at bar t
    when bar t closed higher than bar t-1."""

    def _held(self, close):
        return np.where(close.to_numpy() > close.shift(1).to_numpy() + self.parameters["offset"], 1, 0)


class TogglesThenHoldsStrategy(_HoldingStrategy):
    """Date-based: flips long/flat every two calendar days until
    `switch_day` days after `N6_START_DATE`, then holds long forever. With
    `reopt_wf_config()` every TRAIN span holds enough pooled trades to be
    admitted, while every warm-up and OOS span (from bar 95 on) is constant
    long -- no trade inside any scored window."""

    def _held(self, close):
        switch = pd.Timestamp(N6_START_DATE) + pd.Timedelta(days=int(self.parameters["switch_day"]))
        return np.where(close.index < switch, (close.index.dayofyear // 2) % 2, 1)


EARLY_ONLY_END = pd.Timestamp(N6_START_DATE) + pd.Timedelta(days=100)
"""`EarlyOnlyStrategy` is flat from this date on, i.e. across every OOS span of
`reopt_wf_config()` (the first OOS starts at bar 120)."""


class EarlyOnlyStrategy(_HoldingStrategy):
    """Trades in alternating `period`-day blocks before `EARLY_ONLY_END`, then
    stays flat: admissible on every TRAIN span (DG22 counts TRAIN trades
    only), but its pooled OOS stream is identically zero."""

    def _held(self, close):
        period = int(self.parameters["period"])
        day_blocks = (close.index.dayofyear // period) % 2 == 0
        return np.where((close.index < EARLY_ONLY_END) & day_blocks, 1, 0)
