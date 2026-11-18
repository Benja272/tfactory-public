"""Test-only bars whose volume belongs to the bar: a synthetic no-edge series
with the volume/range coupling real equities show, plus a strategy that
conditions on a per-bar volume feature.

Why it exists: a permutation null is exact only if the data law is invariant
under the permutation applied. A bar and its volume are jointly distributed, so
the unit that may be permuted is the whole bar record. These fixtures make that
checkable: every bar carries its own calendar position inside `Volume` and its
own observed range in `observed_range`, so any frame handed to a strategy can be
audited for "does each row still describe one observed bar?".
"""

from typing import List, NamedTuple

import numpy as np
import pandas as pd

from src.core.strategies import Strategy
from src.preprocessing import OHLCData

BAR_ID_MODULUS = 10_000
"""`Volume % BAR_ID_MODULUS` is the bar's calendar position in the observed
series: every volume is unique and names its source bar exactly."""

RELATIVE_VOLUME_WINDOW = 20
OHLC_COLUMNS = ["Open", "High", "Low", "Close"]


def coupled_volume_frame(
    n_bars: int, seed: int, level_volatility: float = 0.0, activity_volatility: float = 0.6
) -> pd.DataFrame:
    """Price-space OHLCV with no edge and a volume that is coupled to the bar.

    - No edge: each bar's gap and close move are independent mean-zero draws,
      independent of every earlier bar, so no causal rule has an expected return.
    - Coupling: one latent `activity` factor per bar (log-sd
      `activity_volatility`) scales the bar's intrabar moves AND its volume (the
      observed same-bar volume/range dependence).
    - `level_volatility` > 0 adds a slow multiplicative volume level (a random
      walk in logs) that touches nothing else: raw volume becomes persistent and
      non-stationary while the bars' price moves stay i.i.d.
    """
    rng = np.random.default_rng(seed)
    activity = np.exp(rng.normal(0.0, activity_volatility, n_bars))
    close_move = rng.normal(0.0, 0.008, n_bars) * activity
    gap = rng.normal(0.0, 0.003, n_bars)
    upper_wick = rng.exponential(0.003, n_bars) * activity
    lower_wick = rng.exponential(0.003, n_bars) * activity
    level = np.exp(np.cumsum(rng.normal(0.0, level_volatility, n_bars)))
    volume_noise = np.exp(rng.normal(0.0, 0.2, n_bars))

    log_close = np.log(100.0) + np.cumsum(gap + close_move)
    log_open = log_close - close_move
    log_high = np.maximum(log_open, log_close) + upper_wick
    log_low = np.minimum(log_open, log_close) - lower_wick
    base_volume = (100_000.0 * level * activity**1.5 * volume_noise).astype(np.int64)

    return pd.DataFrame(
        {
            "Open": np.exp(log_open),
            "High": np.exp(log_high),
            "Low": np.exp(log_low),
            "Close": np.exp(log_close),
            "Volume": base_volume * BAR_ID_MODULUS + np.arange(n_bars, dtype=np.int64),
        },
        index=pd.date_range("2021-01-04", periods=n_bars, freq="B"),
    )


def relative_volume(volume: pd.Series, window: int = RELATIVE_VOLUME_WINDOW) -> pd.Series:
    """Volume over the mean of the `window` bars BEFORE it (causal). The first
    `window` bars have no full history and get the neutral value 1.0."""
    trailing_mean = volume.rolling(window).mean().shift(1)
    return (volume / trailing_mean).fillna(1.0)


def with_bar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """The observed frame plus per-bar features computed ONCE, before any
    permutation: `rel_volume` (the conditioning variable a volume rule reads),
    `observed_range` (the bar's own log High-Low, the audit key) and a boolean
    `half_day` flag (a non-numeric companion column)."""
    featured = frame.copy()
    featured["rel_volume"] = relative_volume(frame["Volume"])
    featured["observed_range"] = np.log(frame["High"]) - np.log(frame["Low"])
    featured["half_day"] = (np.arange(len(frame)) % 11) == 0
    return featured


def featured_market(
    n_bars: int, seed: int, symbol: str = "AAA", level_volatility: float = 0.0, activity_volatility: float = 0.6
) -> OHLCData:
    frame = with_bar_features(coupled_volume_frame(n_bars, seed, level_volatility, activity_volatility))
    return OHLCData(frame, symbol, "1d", is_log_space=False)


def source_bar_positions(frame: pd.DataFrame) -> np.ndarray:
    """Calendar position, in the observed series, of the bar each row carries."""
    return (frame["Volume"].to_numpy() % BAR_ID_MODULUS).astype(int)


class FrameAudit(NamedTuple):
    """What one frame handed to a strategy looked like."""

    max_range_error: float
    reordered: bool


class VolumeBreakStrategy(Strategy):
    """Test-only: long for the bar after a big-bodied bar on high volume.

    `volume_column` names the per-bar feature the rule conditions on; the frame
    must already carry it. Pointwise in every column it reads, so it is causal
    and its position on a bar never depends on where a slice starts or ends.
    """

    ALLOW_LONG = True
    ALLOW_SHORT = False
    SIGNALS_ARE_EVENTS = False

    def _validate_parameters(self) -> None:
        for name in ("min_body", "min_volume"):
            if not isinstance(self.parameters.get(name), (int, float)):
                raise ValueError(f"{name} must be a number, got {self.parameters.get(name)!r}")
        if not isinstance(self.parameters.get("volume_column"), str):
            raise ValueError("volume_column must name a column")

    def generate_signals(self, data):
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data):
        frame = self._ensure_ohlc_data(data).data
        body = np.abs(np.log(frame["Close"].to_numpy()) - np.log(frame["Open"].to_numpy()))
        volume_feature = frame[self.parameters["volume_column"]].to_numpy()
        held = (body >= self.parameters["min_body"]) & (volume_feature >= self.parameters["min_volume"])
        return pd.DataFrame({"position": held.astype(int)}, index=frame.index)


class AuditingVolumeBreakStrategy(VolumeBreakStrategy):
    """`VolumeBreakStrategy` that records, for every frame the framework hands
    it, whether each row still carries one observed bar's own range."""

    audits: List[FrameAudit] = []

    def generate_holding_signals(self, data):
        frame = self._ensure_ohlc_data(data).data
        own_range = np.log(frame["High"].to_numpy()) - np.log(frame["Low"].to_numpy())
        positions = source_bar_positions(frame)
        type(self).audits.append(
            FrameAudit(
                max_range_error=float(np.max(np.abs(own_range - frame["observed_range"].to_numpy()))),
                reordered=bool(np.any(np.diff(positions) < 0)),
            )
        )
        return super().generate_holding_signals(data)
