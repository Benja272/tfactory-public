"""Carry chunk planner: boundary completeness under both endpoint semantics, dedupe, page integrity. Offline only."""

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import pytest

from src.carry.chunking import ChunkRequest, SettlementPage, SettlementTransport, fetch_planned, plan_chunks
from src.carry.errors import ChunkPlanError, ChunkTruncationError, ConflictingDuplicateError
from src.carry.window import DataWindow, WindowRole

FIRST = pd.Timestamp("2026-01-01 00:00", tz="UTC")


def _window(first: pd.Timestamp, last: pd.Timestamp) -> DataWindow:
    return DataWindow(first_stamp=first, last_stamp=last, role=WindowRole.DEVELOPMENT, exclusions=())


def _rate(stamps: pd.DatetimeIndex) -> np.ndarray:
    return (stamps.asi8 // 10**9 % 1000).astype(float) / 1e6


@dataclass
class FakeTransport:
    """Venue with one settlement per grid step. Truncates to the page limit like a real endpoint."""

    grid: pd.DatetimeIndex
    page_limit: int
    exclusive: bool
    requests: List[ChunkRequest]

    def fetch(self, request: ChunkRequest) -> SettlementPage:
        self.requests.append(request)
        if self.exclusive:
            keep = (self.grid > request.start) & (self.grid < request.end)
        else:
            keep = (self.grid >= request.start) & (self.grid <= request.end)
        stamps = self.grid[keep][: self.page_limit]
        return SettlementPage(stamps=stamps, rates=_rate(stamps))


class ConflictingTransport:
    """Reports a different rate for the same stamp depending on which chunk asks."""

    def fetch(self, request: ChunkRequest) -> SettlementPage:
        stamps = pd.date_range(request.start, request.end, freq="1h", inclusive="both")
        return SettlementPage(stamps=stamps, rates=np.full(len(stamps), (request.start.value // 10**9) % 100003 / 1e6))


class FullPageTransport:
    def fetch(self, request: ChunkRequest) -> SettlementPage:
        stamps = pd.date_range(request.start, periods=5, freq="1min")
        return SettlementPage(stamps=stamps, rates=np.zeros(5))


def _fake(window: DataWindow, step: pd.Timedelta, page_limit: int, exclusive: bool) -> FakeTransport:
    grid = pd.date_range(window.first_stamp - 3 * step, window.last_stamp + 3 * step, freq=step)
    return FakeTransport(grid=grid, page_limit=page_limit, exclusive=exclusive, requests=[])


CASES = [
    pytest.param(pd.Timedelta(hours=1), 750, pd.Timedelta(days=364, hours=23), 12, id="1h-year-750"),
    pytest.param(pd.Timedelta(hours=8), 6, pd.Timedelta(days=40), None, id="8h-page6"),
]


class TestBoundaryCompleteness:
    @pytest.mark.parametrize("exclusive", [True, False], ids=["exclusive", "inclusive"])
    @pytest.mark.parametrize("step,page_limit,length,n_chunks", CASES)
    def test_every_settlement_survives(self, step, page_limit, length, n_chunks, exclusive):
        window = _window(FIRST, FIRST + length)
        transport = _fake(window, step, page_limit, exclusive)
        plan = plan_chunks(window, step, page_limit)
        page = fetch_planned(transport, plan, page_limit)
        expected = pd.date_range(window.first_stamp, window.last_stamp, freq=step)
        assert page.stamps.equals(expected)
        assert np.array_equal(page.rates, _rate(expected))
        assert len(transport.requests) == len(plan.requests) >= 10
        if n_chunks is not None:
            assert len(plan.requests) == n_chunks

    @pytest.mark.parametrize("step,page_limit,length,n_chunks", CASES)
    def test_requests_stay_inside_fetch_range_and_overlap(self, step, page_limit, length, n_chunks):
        window = _window(FIRST, FIRST + length)
        plan = plan_chunks(window, step, page_limit)
        lo, hi = window.first_stamp - step, window.last_stamp + step / 2
        assert plan.requests[0].start == lo and plan.requests[-1].end == hi
        for req in plan.requests:
            assert lo <= req.start < req.end <= hi
            assert req.end - req.start <= (page_limit - 2) * step
        for prev, nxt in zip(plan.requests, plan.requests[1:]):
            assert nxt.start == prev.end - step

    def test_planner_satisfies_transport_port(self):
        assert isinstance(
            _fake(_window(FIRST, FIRST + pd.Timedelta(days=1)), pd.Timedelta(hours=1), 10, True), SettlementTransport
        )


class TestPlanValidation:
    @pytest.mark.parametrize("page_limit", [0, 3])
    def test_small_page_limit_raises(self, page_limit):
        with pytest.raises(ChunkPlanError):
            plan_chunks(_window(FIRST, FIRST + pd.Timedelta(days=1)), pd.Timedelta(hours=1), page_limit)

    def test_non_positive_step_raises(self):
        with pytest.raises(ChunkPlanError):
            plan_chunks(_window(FIRST, FIRST + pd.Timedelta(days=1)), pd.Timedelta(0), 10)

    def test_smallest_page_limit_plans(self):
        plan = plan_chunks(_window(FIRST, FIRST + pd.Timedelta(hours=10)), pd.Timedelta(hours=1), 4)
        assert len(plan.requests) > 1


class TestPageIntegrity:
    def test_full_page_raises(self):
        plan = plan_chunks(_window(FIRST, FIRST + pd.Timedelta(days=2)), pd.Timedelta(hours=1), 5)
        with pytest.raises(ChunkTruncationError):
            fetch_planned(FullPageTransport(), plan, 5)

    def test_conflicting_duplicate_raises(self):
        plan = plan_chunks(_window(FIRST, FIRST + pd.Timedelta(days=2)), pd.Timedelta(hours=1), 12)
        with pytest.raises(ConflictingDuplicateError):
            fetch_planned(ConflictingTransport(), plan, 12)

    def test_equal_duplicates_collapse_to_one_row_per_stamp(self):
        window = _window(FIRST, FIRST + pd.Timedelta(days=3))
        plan = plan_chunks(window, pd.Timedelta(hours=1), 12)
        transport = _fake(window, pd.Timedelta(hours=1), 12, False)
        page = fetch_planned(transport, plan, 12)
        assert sum(len(transport.fetch(r).stamps) for r in plan.requests) > len(page.stamps)
        assert page.stamps.is_unique and page.stamps.is_monotonic_increasing
        assert len(page.stamps) == 3 * 24 + 1
