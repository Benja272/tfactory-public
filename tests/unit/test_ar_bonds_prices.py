"""Dirty price series, the admission guard, and the data912 snapshot adapter (real snapshot files)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ar_bonds.data912 import SNAPSHOT_DIR, Data912Snapshot, QuoteLine
from src.ar_bonds.errors import HeldOutError, PriceSeriesError, SnapshotFormatError
from src.ar_bonds.prices import DirtyPriceSeries, PriceSource, assert_admitted, union_calendar

T = pd.Timestamp
DEV_END = T("2025-10-31")
DAYS = pd.DatetimeIndex(["2025-10-29", "2025-10-30", "2025-10-31", "2025-11-03"])


def _series(dates, admitted_until=T("2025-11-03"), close=None, volume=None) -> DirtyPriceSeries:
    n = len(dates)
    px = np.linspace(60.0, 61.0, n) if close is None else np.asarray(close, float)
    return DirtyPriceSeries(
        ticker="AL30",
        dates=pd.DatetimeIndex(dates),
        open=px,
        high=px,
        low=px,
        close=px,
        volume=np.ones(n) if volume is None else np.asarray(volume, float),
        admitted_until=admitted_until,
    )


class TestAdmissionGuard:
    def test_late_row_raises(self):
        with pytest.raises(HeldOutError, match="2025-11-03"):
            _series(DAYS, admitted_until=DEV_END)

    def test_assert_admitted(self):
        assert_admitted(DAYS[:3], DEV_END)
        with pytest.raises(HeldOutError):
            assert_admitted(DAYS, DEV_END)

    def test_loader_never_admits_a_row_after_its_end(self):
        snap = Data912Snapshot(SNAPSHOT_DIR, QuoteLine.MEP)
        s = snap.load("AL30", DEV_END)
        assert s.dates.max() <= DEV_END and s.admitted_until == DEV_END
        assert len(snap.load("AL30", T("2026-11-16")).dates) > len(s.dates)


class TestDirtyPriceSeries:
    @pytest.mark.parametrize(
        "dates,close,volume",
        [
            (DAYS[[1, 0, 2, 3]], None, None),
            (DAYS[[0, 0, 2, 3]], None, None),
            (DAYS, [60.0, 0.0, 61.0, 61.0], None),
            (DAYS, [60.0, np.nan, 61.0, 61.0], None),
            (DAYS, None, [1.0, -1.0, 1.0, 1.0]),
            (DAYS, [60.0, 61.0], None),
        ],
        ids=["unsorted", "duplicate", "zero-price", "nan-price", "negative-volume", "misaligned"],
    )
    def test_malformed_raises(self, dates, close, volume):
        with pytest.raises(PriceSeriesError):
            _series(dates, close=close, volume=volume)

    def test_traded_keeps_positive_volume_days(self):
        s = _series(DAYS, volume=[1.0, 0.0, 2.0, 0.0]).traded()
        assert list(s.dates) == [DAYS[0], DAYS[2]]
        np.testing.assert_allclose(s.volume, [1.0, 2.0])

    def test_arrays_are_read_only(self):
        s = _series(DAYS)
        with pytest.raises(ValueError):
            s.close[0] = 1.0

    def test_union_calendar(self):
        a, b = _series(DAYS[:2]), _series(DAYS[1:])
        assert list(union_calendar([a, b])) == list(DAYS)


class TestData912Snapshot:
    def test_is_a_price_source(self):
        assert isinstance(Data912Snapshot(SNAPSHOT_DIR, QuoteLine.MEP), PriceSource)

    def test_loads_mep_line_dirty_close_and_volume(self):
        s = Data912Snapshot(SNAPSHOT_DIR, QuoteLine.MEP).load("AL30", DEV_END)
        assert s.ticker == "AL30" and s.dates[0] == T("2021-09-23")
        np.testing.assert_allclose([s.close[0], s.volume[0]], [37.64, 76658064.0], atol=0)

    def test_loads_open_high_low(self):
        s = Data912Snapshot(SNAPSHOT_DIR, QuoteLine.MEP).load("AL30", DEV_END)
        np.testing.assert_allclose([s.open[0], s.high[0], s.low[0]], [37.5, 37.65, 37.5], atol=0)

    def test_cable_line_with_data_loads(self):
        s = Data912Snapshot(SNAPSHOT_DIR, QuoteLine.CABLE).load("GD30", DEV_END)
        assert s.dates[0] == T("2021-10-04")

    def test_vendor_error_file_raises(self):
        with pytest.raises(SnapshotFormatError, match="AL29C"):
            Data912Snapshot(SNAPSHOT_DIR, QuoteLine.CABLE).load("AL29", DEV_END)

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(SnapshotFormatError):
            Data912Snapshot(tmp_path, QuoteLine.MEP).load("AL30", DEV_END)

    def test_missing_field_raises(self, tmp_path: Path):
        (tmp_path / "AL30D.json").write_text('[{"date": "2025-01-02", "c": 70.0}]')
        with pytest.raises(SnapshotFormatError, match="v"):
            Data912Snapshot(tmp_path, QuoteLine.MEP).load("AL30", DEV_END)
