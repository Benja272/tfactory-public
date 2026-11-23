"""Overlapping chunk planner and its transport port. Pure: no I/O, no sleep, no hard-coded dates.

Chunks are open-interval requests ``(start_i, end_i)`` that overlap by one step, so their union is the open interval
``(first - step, last + step / 2)`` under both exclusive and inclusive venue endpoints.
"""

from dataclasses import dataclass
from typing import Protocol, Tuple, runtime_checkable

import numpy as np
import pandas as pd

from src.carry.errors import ChunkPlanError, ChunkTruncationError, ConflictingDuplicateError
from src.carry.window import DataWindow

_MIN_PAGE_LIMIT = 4


@dataclass(frozen=True)
class ChunkRequest:
    start: pd.Timestamp
    end: pd.Timestamp


@dataclass(frozen=True)
class ChunkPlan:
    requests: Tuple[ChunkRequest, ...]
    first_stamp: pd.Timestamp
    last_stamp: pd.Timestamp


@dataclass(frozen=True)
class SettlementPage:
    """Settlement stamps and their funding rates, as one transport call returned them."""

    stamps: pd.DatetimeIndex
    rates: np.ndarray

    def __post_init__(self) -> None:
        if len(self.stamps) != len(self.rates):
            raise ChunkPlanError("page stamps and rates differ in length")


@runtime_checkable
class SettlementTransport(Protocol):
    """The only effect seam: adapters implement it, tests use a fake."""

    def fetch(self, request: ChunkRequest) -> SettlementPage: ...


def plan_chunks(window: DataWindow, step: pd.Timedelta, page_limit: int) -> ChunkPlan:
    """Plan chunks of ``(page_limit - 2) * step`` covering ``[first - step, last + step / 2]``, overlapping by a step."""
    if page_limit < _MIN_PAGE_LIMIT:
        raise ChunkPlanError(f"page_limit must be >= {_MIN_PAGE_LIMIT}, got {page_limit}")
    if step <= pd.Timedelta(0):
        raise ChunkPlanError("step must be positive")
    fetch_end = window.last_stamp + step / 2
    span = (page_limit - 2) * step
    start = window.first_stamp - step
    requests = []
    while True:
        end = min(start + span, fetch_end)
        requests.append(ChunkRequest(start=start, end=end))
        if end == fetch_end:
            break
        start = end - step
    return ChunkPlan(requests=tuple(requests), first_stamp=window.first_stamp, last_stamp=window.last_stamp)


def fetch_planned(transport: SettlementTransport, plan: ChunkPlan, page_limit: int) -> SettlementPage:
    """Fetch every chunk once, merge sorted and deduplicated by stamp, trim to the window."""
    pages = [transport.fetch(request) for request in plan.requests]
    for page in pages:
        if len(page.stamps) >= page_limit:
            raise ChunkTruncationError(f"page of {len(page.stamps)} rows reached the limit {page_limit}")
    stamps = pd.DatetimeIndex(np.concatenate([page.stamps.asi8 for page in pages])).tz_localize("UTC")
    rates = np.concatenate([page.rates for page in pages])
    order = np.argsort(stamps.asi8, kind="stable")
    stamps, rates = stamps[order], rates[order]
    repeated = stamps[1:] == stamps[:-1]
    if np.any(repeated & (rates[1:] != rates[:-1])):
        raise ConflictingDuplicateError("rows with the same stamp carry unequal rates")
    keep = np.concatenate([[True], ~repeated])
    stamps, rates = stamps[keep], rates[keep]
    inside = (stamps >= plan.first_stamp) & (stamps <= plan.last_stamp)
    return SettlementPage(stamps=stamps[inside], rates=rates[inside])
