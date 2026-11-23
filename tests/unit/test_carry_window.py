"""Carry DataWindow: window-day map, admission guard, per-market exclusions, immutability."""

import dataclasses

import pandas as pd
import pytest

from src.carry.errors import SeriesFormatError, WindowLeakError
from src.carry.window import DataWindow, ExclusionWindow, WindowRole, window_day

FIRST = pd.Timestamp("2025-12-31 01:00", tz="UTC")
LAST = pd.Timestamp("2026-02-10 00:00", tz="UTC")


def _window(exclusions=()):
    return DataWindow(first_stamp=FIRST, last_stamp=LAST, role=WindowRole.DEVELOPMENT, exclusions=exclusions)


def _exclusion(key="M", first="2026-01-21", last="2026-01-26"):
    return ExclusionWindow(market_key=key, first_day=pd.Timestamp(first), last_day=pd.Timestamp(last))


class TestWindowDay:
    @pytest.mark.parametrize(
        "stamp,day",
        [
            ("2026-01-05 00:00", "2026-01-04"),  # midnight belongs to the previous day
            ("2026-01-05 00:00:01", "2026-01-05"),
            ("2026-01-05 12:34:56", "2026-01-05"),
            ("2026-01-05 23:59:59.999", "2026-01-05"),
            ("2026-01-06 00:00", "2026-01-05"),
        ],
    )
    def test_boundaries(self, stamp, day):
        assert window_day(pd.Timestamp(stamp, tz="UTC")) == pd.Timestamp(day)

    def test_result_is_tz_naive_and_works_on_indexes(self):
        stamps = pd.DatetimeIndex(["2026-01-05 00:00", "2026-01-05 01:00"], tz="UTC")
        days = window_day(stamps)
        assert days.tz is None
        assert list(days) == [pd.Timestamp("2026-01-04"), pd.Timestamp("2026-01-05")]

    def test_naive_stamp_rejected(self):
        with pytest.raises(SeriesFormatError):
            window_day(pd.Timestamp("2026-01-05 01:00"))

    def test_non_utc_stamp_rejected(self):
        with pytest.raises(SeriesFormatError):
            window_day(pd.Timestamp("2026-01-05 01:00", tz="America/New_York"))


class TestAdmission:
    def test_stamps_inside_are_admitted_including_both_edges(self):
        _window().admit_stamps("M", pd.DatetimeIndex([FIRST, LAST]))

    def test_stamp_after_last_raises(self):
        with pytest.raises(WindowLeakError):
            _window().admit_stamps("M", pd.DatetimeIndex([LAST + pd.Timedelta(seconds=1)]))

    def test_stamp_before_first_raises(self):
        with pytest.raises(WindowLeakError):
            _window().admit_stamps("M", pd.DatetimeIndex([FIRST - pd.Timedelta(seconds=1)]))

    def test_exclusion_applies_to_one_market_only(self):
        window = _window((_exclusion("M"),))
        stamps = pd.DatetimeIndex(["2026-01-23 12:00"], tz="UTC")
        with pytest.raises(WindowLeakError):
            window.admit_stamps("M", stamps)
        window.admit_stamps("OTHER", stamps)

    def test_exclusion_edges_are_inclusive_in_window_days(self):
        window = _window((_exclusion("M", "2026-01-21", "2026-01-26"),))
        window.admit_days("M", pd.DatetimeIndex(["2026-01-20", "2026-01-27"]))
        for day in ("2026-01-21", "2026-01-26"):
            with pytest.raises(WindowLeakError):
                window.admit_days("M", pd.DatetimeIndex([day]))

    def test_exclusion_boundary_stamp_uses_window_day(self):
        window = _window((_exclusion("M", "2026-01-21", "2026-01-26"),))
        window.admit_stamps("M", pd.DatetimeIndex(["2026-01-21 00:00"], tz="UTC"))  # day 2026-01-20
        with pytest.raises(WindowLeakError):
            window.admit_stamps("M", pd.DatetimeIndex(["2026-01-27 00:00"], tz="UTC"))  # day 2026-01-26

    def test_day_after_last_day_raises(self):
        with pytest.raises(WindowLeakError):
            _window().admit_days("M", pd.DatetimeIndex(["2026-02-10"]))

    def test_days_properties_follow_window_day_map(self):
        window = _window()
        assert window.first_day == pd.Timestamp("2025-12-31")
        assert window.last_day == pd.Timestamp("2026-02-09")


class TestImmutability:
    def test_assignment_raises(self):
        window = _window()
        with pytest.raises(dataclasses.FrozenInstanceError):
            window.role = WindowRole.HELD_OUT
        with pytest.raises(dataclasses.FrozenInstanceError):
            window.last_stamp = FIRST

    def test_exclusions_are_a_tuple(self):
        assert isinstance(_window((_exclusion(),)).exclusions, tuple)

    def test_inverted_window_rejected(self):
        with pytest.raises(SeriesFormatError):
            DataWindow(first_stamp=LAST, last_stamp=FIRST, role=WindowRole.DEVELOPMENT, exclusions=())

    def test_naive_window_stamp_rejected(self):
        with pytest.raises(SeriesFormatError):
            DataWindow(
                first_stamp=pd.Timestamp("2026-01-01"), last_stamp=LAST, role=WindowRole.DEVELOPMENT, exclusions=()
            )

    def test_inverted_exclusion_rejected(self):
        with pytest.raises(SeriesFormatError):
            _exclusion("M", "2026-01-26", "2026-01-21")
