"""data912 live quotes (top of book, last price, volume) of one ``/live/{endpoint}`` board, recorded as append-only
snapshots.

Every board shares the ``LiveQuote`` schema. A snapshot is validated against it and stored verbatim, so a field the
vendor adds is kept. Each snapshot is one JSONL line ``{"ts": <ISO time with offset>, "rows": [...]}`` in
``<out_dir>/<local date>.jsonl``, the format the 2026-11 bond recorder wrote. Recorded quotes cannot be fetched again:
the store is append-only.
"""

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from src.data912.client import Fetch, fetch_bytes
from src.data912.errors import QuotePayloadError, UnknownEndpointError

ENDPOINTS = ("arg_bonds", "arg_notes", "arg_corp", "arg_stocks", "arg_cedears", "arg_options")
URL_TEMPLATE = "https://data912.com/live/{endpoint}"
BOOK_FIELDS = ("q_bid", "px_bid", "px_ask", "q_ask")  # null when that side of the book is empty
TRADE_FIELDS = ("v", "q_op", "c", "pct_change")


@dataclass(frozen=True)
class LiveQuote:
    symbol: str
    q_bid: Optional[float]
    px_bid: Optional[float]
    px_ask: Optional[float]
    q_ask: Optional[float]
    v: float
    q_op: float
    c: float
    pct_change: float


@dataclass(frozen=True)
class QuoteSnapshot:
    taken_at: datetime
    quotes: Tuple[LiveQuote, ...]
    payload: str


def endpoint_url(endpoint: str) -> str:
    if endpoint not in ENDPOINTS:
        raise UnknownEndpointError(f"unknown data912 live endpoint {endpoint!r}; known: {ENDPOINTS}")
    return URL_TEMPLATE.format(endpoint=endpoint)


def _number(row: object, field: str, nullable: bool) -> Optional[float]:
    if not isinstance(row, dict) or field not in row:
        raise QuotePayloadError(f"row {row!r:.120} has no field {field!r}")
    value = row[field]
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise QuotePayloadError(f"field {field!r} of row {row!r:.120} is not a finite number")
    return float(value)


def _quote(row: object) -> LiveQuote:
    if not isinstance(row, dict) or not isinstance(row.get("symbol"), str) or not row["symbol"]:
        raise QuotePayloadError(f"row {row!r:.120} has no symbol")
    book = [_number(row, f, nullable=True) for f in BOOK_FIELDS]
    trade = [_number(row, f, nullable=False) for f in TRADE_FIELDS]
    return LiveQuote(row["symbol"], *book, *trade)


def parse_payload(text: str, taken_at: datetime) -> QuoteSnapshot:
    if taken_at.tzinfo is None:
        raise QuotePayloadError("a snapshot time needs a timezone offset")
    try:
        rows = json.loads(text)
    except json.JSONDecodeError as exc:
        raise QuotePayloadError(f"payload is not JSON: {text[:120]!r}") from exc
    if not isinstance(rows, list) or not rows:
        raise QuotePayloadError(f"payload is not a non-empty list: {text[:200]!r}")
    return QuoteSnapshot(taken_at, tuple(_quote(r) for r in rows), text)


def fetch_snapshot(endpoint: str, fetch: Fetch = fetch_bytes) -> QuoteSnapshot:
    text = fetch(endpoint_url(endpoint)).decode("utf-8")
    return parse_payload(text, datetime.now().astimezone())


def append_snapshot(snapshot: QuoteSnapshot, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{snapshot.taken_at:%Y-%m-%d}.jsonl"
    line = json.dumps({"ts": snapshot.taken_at.isoformat(timespec="seconds"), "rows": json.loads(snapshot.payload)})
    with open(path, "a") as handle:
        handle.write(line + "\n")
    return path
