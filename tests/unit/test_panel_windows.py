"""PanelWindowPlanner: calendar-aligned panel walk-forward windows (PV2)."""

import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic_scanner import build_known_no_edge_universe

from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
from src.core.validation.panel_windows import DateWindow, PanelOOSWindowArtifact, PanelWindowPlanner
from src.core.validation.results.wf_permutation_results import OOSWindowArtifact
from src.preprocessing import MultiMarketOHLC


def _small_universe(n_bars: int = 400):
    markets = [m.slice_by_index(0, n_bars) for m in build_known_no_edge_universe()[:3]]
    return MultiMarketOHLC(markets)


class TestPanelWindowPlanner:
    """PV2: windows are calendar-aligned and date-indexed, with fixed
    per-window parameters."""

    def test_windows_are_calendar_aligned_and_date_indexed(self):
        universe = _small_universe()
        config = WalkForwardLayerConfig(
            train_size=150, step_size=80, window_type=WindowType.INCREMENTAL, min_oos_size=60
        )
        windows = PanelWindowPlanner.plan(universe, config)

        assert len(windows) > 0
        for window in windows:
            assert isinstance(window, DateWindow)
            assert isinstance(window.oos_start_ts, pd.Timestamp)
            assert isinstance(window.oos_end_ts, pd.Timestamp)
            # Date-indexed: the timestamp at the resolved positional offset
            # matches the window's own calendar anchor.
            assert universe.index[window.oos_start] == window.oos_start_ts
            assert universe.index[window.oos_end - 1] == window.oos_end_ts
            # Fixed per-window params: oos_size never exceeds step_size.
            assert window.oos_size <= config.step_size

    def test_incremental_window_train_start_is_always_zero(self):
        universe = _small_universe()
        config = WalkForwardLayerConfig(
            train_size=150, step_size=80, window_type=WindowType.INCREMENTAL, min_oos_size=60
        )
        windows = PanelWindowPlanner.plan(universe, config)
        assert all(w.train_start == 0 for w in windows)

    def test_fixed_window_train_size_is_constant(self):
        universe = _small_universe()
        config = WalkForwardLayerConfig(train_size=150, step_size=80, window_type=WindowType.FIXED, min_oos_size=60)
        windows = PanelWindowPlanner.plan(universe, config)
        assert all((w.train_end - w.train_start) == config.train_size for w in windows)


class TestPanelPurge:
    """PV2: purge covers the max per-asset lookback plus embargo."""

    def test_purge_is_max_lookback_plus_embargo(self):
        assert PanelWindowPlanner.purge_bars([10, 20, 45], embargo=5) >= 50
        assert PanelWindowPlanner.purge_bars([10, 20, 45], embargo=5) == 50

    def test_purge_rejects_empty_lookbacks(self):
        with pytest.raises(ValueError):
            PanelWindowPlanner.purge_bars([], embargo=5)


class TestPanelOOSWindowArtifactBoundaryCarry:
    """Design §3 / task 3.6: has_boundary_carry computed per asset must be
    uniform across the panel -- a shared calendar index makes non-uniformity
    a bug, not data."""

    @staticmethod
    def _artifact(period, oos_start, oos_end, warmup_bars):
        return OOSWindowArtifact(
            period=period,
            train_start=0,
            train_end=oos_start,
            oos_start=oos_start,
            oos_end=oos_end,
            warmup_bars=warmup_bars,
            best_params={},
            allow_long=True,
            allow_short=False,
            observed_bar_returns=np.zeros(oos_end - oos_start, dtype=np.float64),
        )

    def test_uniform_boundary_carry_reads_cleanly(self):
        window = DateWindow(
            train_start_ts=pd.Timestamp("2020-01-01"),
            train_end_ts=pd.Timestamp("2020-06-01"),
            oos_start_ts=pd.Timestamp("2020-06-02"),
            oos_end_ts=pd.Timestamp("2020-08-01"),
            train_start=0,
            train_end=150,
            oos_start=150,
            oos_end=230,
        )
        per_asset = {
            "AAA": self._artifact(1, 150, 230, warmup_bars=50),
            "BBB": self._artifact(1, 150, 230, warmup_bars=50),
        }
        artifact = PanelOOSWindowArtifact(window=window, per_asset=per_asset)
        assert artifact.has_boundary_carry is True

    def test_non_uniform_boundary_carry_raises(self):
        window = DateWindow(
            train_start_ts=pd.Timestamp("2020-01-01"),
            train_end_ts=pd.Timestamp("2020-06-01"),
            oos_start_ts=pd.Timestamp("2020-06-02"),
            oos_end_ts=pd.Timestamp("2020-08-01"),
            train_start=0,
            train_end=150,
            oos_start=150,
            oos_end=230,
        )
        per_asset = {
            # warmup_bars=50 -> has_boundary_carry True (150-50-1=99>=0)
            "AAA": self._artifact(1, 150, 230, warmup_bars=50),
            # warmup_bars=0 -> has_boundary_carry False
            "BBB": self._artifact(1, 150, 230, warmup_bars=0),
        }
        artifact = PanelOOSWindowArtifact(window=window, per_asset=per_asset)
        with pytest.raises(ValueError, match="non-uniform"):
            _ = artifact.has_boundary_carry
