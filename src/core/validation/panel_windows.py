"""Calendar-aligned panel walk-forward windows (design §3, PV2).

`PanelWindowPlanner` emits `DateWindow`s from the panel's shared
`DatetimeIndex`, resolved to positional offsets via `index.get_indexer` ONCE
per asset. Because `MultiMarketOHLC` alignment is enforced upstream, those
offsets are identical across assets today; the calendar origin is what keeps
the arithmetic correct if a future change relaxes alignment. The single-asset
Layer 3 loop is NOT migrated here -- same window arithmetic, different origin,
a separate code path (dispatch lock, design §1).
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence

import pandas as pd

from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
from src.core.validation.results.wf_permutation_results import OOSWindowArtifact
from src.preprocessing import MultiMarketOHLC

TRANSITION_BAR_EXCLUSION_REASON = (
    "Contract A's D1 execution shift forces bar 0 of any array reaching the backtest engine to "
    "be flat (no prior position decided yet), so a PER-WINDOW panel backtest that has no real "
    "prior decided-position bar to carry always scores its own oos_start bar as a deterministic "
    "zero return -- an engine artifact, not a real observation. Slice 3b (task 3.33) ports the "
    "single-asset Contract-A boundary-carry shift to every window where it is possible (see "
    "`BOUNDARY_CARRY_PORTED_REASON`); this reason applies only to the remaining windows -- "
    "warm-up disabled, or the true series origin -- where no prior decided position exists to "
    "carry. For those windows, the deterministic-zero oos_start bar is still dropped from every "
    "observed AND null series (Layer 3's cache, Layer 4's null replicates) before it reaches a "
    "pooled or resampled stream, exactly as Slice 3a's containment did. Layer 5 inherits whichever "
    "declaration Layer 3 recorded transitively through its cache; its own single continuous "
    "calibration backtest never manufactures a per-window artifact in the first place (D1 only "
    "zeroes ITS bar 0, which the IN_MARKET_BARS mask already excludes)."
)
"""Judgment Day round 1, Block 2 (Slice 3a), updated by Slice 3b (task 3.33):
the shared declaration a panel result object carries alongside a
`transition_bar_excluded=True` flag, for the windows the boundary-carry port
still cannot reach. See `BOUNDARY_CARRY_PORTED_REASON` for the ported case."""

BOUNDARY_CARRY_PORTED_REASON = (
    "Contract-A boundary carry (Slice 3b, task 3.33) is active for every window in this run: the "
    "position decided at each window's last training/warm-up bar (oos_start - 1) carries into the "
    "window's own oos_start bar, which then scores a REAL return instead of Contract A's D1 shift "
    "forcing it flat. No bar is excluded from the observed, null, or pooled streams. Verified scope: "
    "the permutation basis sits at oos_start (not oos_start - 1), so the carried transition bar is an "
    "identical real value on the observed side and on every null replicate rather than a resampled "
    "observation -- this recovers real evidence for Layer 3's descriptive statistics and Layer 5's "
    "pooled stream and cannot bias Layer 4's rank-based verdict, but it does not give the panel path "
    "the single-asset layer's DG5 property of permuting and scoring the transition bar itself."
)
"""Slice 3b (task 3.33): the declaration a panel result object carries when
`transition_bar_excluded=False` -- the carry recovered every window's own
oos_start bar, so nothing needed dropping. Scope verified empirically across 6
seeds: the carried bar is real and identical on both the observed and every
null side (verdict-inert, benefits L3/L5 only), not full single-asset DG5
parity -- see `docs/STATISTICAL_FRAMEWORK.md` §6.3."""


@dataclass(frozen=True)
class DateWindow:
    """One panel walk-forward window, calendar-indexed (PV2).

    `*_ts` fields are the calendar anchors; `*_start`/`*_end` are the
    positional offsets `index.get_indexer` resolved them to -- both are kept
    so downstream slicing can use either without re-deriving one from the
    other.
    """

    train_start_ts: pd.Timestamp
    train_end_ts: pd.Timestamp
    oos_start_ts: pd.Timestamp
    oos_end_ts: pd.Timestamp
    train_start: int
    train_end: int
    oos_start: int
    oos_end: int

    @property
    def oos_size(self) -> int:
        return self.oos_end - self.oos_start


class PanelWindowPlanner:
    """Emits `DateWindow`s over a panel's shared calendar index (PV2)."""

    @staticmethod
    def plan(universe: MultiMarketOHLC, config: WalkForwardLayerConfig) -> List[DateWindow]:
        """Same increment loop as the single-asset Layer 3 (`train_size`,
        `step_size`, `window_type`, `min_oos_size`), but resolved from the
        panel's own calendar index via `get_indexer` -- not migrated, a
        parallel calendar-anchored implementation (design §3).
        """
        index = universe.index
        n_data = len(index)
        windows: List[DateWindow] = []
        current_pos = config.train_size
        while current_pos + config.min_oos_size <= n_data:
            train_start = 0 if config.window_type == WindowType.INCREMENTAL else current_pos - config.train_size
            train_end = current_pos
            oos_start = current_pos
            oos_end = min(current_pos + config.step_size, n_data)

            anchors = [index[train_start], index[train_end - 1], index[oos_start], index[oos_end - 1]]
            resolved = index.get_indexer(anchors)
            windows.append(
                DateWindow(
                    train_start_ts=anchors[0],
                    train_end_ts=anchors[1],
                    oos_start_ts=anchors[2],
                    oos_end_ts=anchors[3],
                    train_start=int(resolved[0]),
                    train_end=int(resolved[1]) + 1,
                    oos_start=int(resolved[2]),
                    oos_end=int(resolved[3]) + 1,
                )
            )
            current_pos += config.step_size
        return windows

    @staticmethod
    def purge_bars(per_asset_lookbacks: Sequence[int], embargo: int) -> int:
        """Panel purge = max per-asset lookback + embargo (design §3, PV2)."""
        if not per_asset_lookbacks:
            raise ValueError("per_asset_lookbacks must be non-empty")
        return max(per_asset_lookbacks) + embargo


@dataclass(frozen=True)
class PanelOOSWindowArtifact:
    """One panel walk-forward OOS window: the shared `DateWindow` plus one
    EXISTING `OOSWindowArtifact` per asset (design §3) -- reused unchanged
    rather than a new per-asset window type.
    """

    window: DateWindow
    per_asset: Dict[str, OOSWindowArtifact]

    @property
    def has_boundary_carry(self) -> bool:
        """Per-asset `has_boundary_carry` MUST be uniform across the panel: a
        shared calendar index makes non-uniformity a bug, not data (design §3,
        task 3.6)."""
        values = {artifact.has_boundary_carry for artifact in self.per_asset.values()}
        if len(values) > 1:
            raise ValueError(
                f"has_boundary_carry is non-uniform across the panel: {sorted(values)} -- "
                "a shared calendar index makes this a bug, never data"
            )
        return next(iter(values))
