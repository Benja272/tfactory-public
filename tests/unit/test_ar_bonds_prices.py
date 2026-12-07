"""Dirty price series, the admission guard, and the data912 snapshot adapter on synthetic files.

Tests against the real vendor snapshot live in ``test_ar_bonds_data912_snapshot_data.py``.
"""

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

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(SnapshotFormatError):
            Data912Snapshot(tmp_path, QuoteLine.MEP).load("AL30", DEV_END)

    def test_missing_field_raises(self, tmp_path: Path):
        (tmp_path / "AL30D.json").write_text('[{"date": "2025-01-02", "c": 70.0}]')
        with pytest.raises(SnapshotFormatError, match="v"):
            Data912Snapshot(tmp_path, QuoteLine.MEP).load("AL30", DEV_END)
