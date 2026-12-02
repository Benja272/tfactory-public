"""data912 daily-history vintages: ``/historical/bonds/{ticker}`` (rows ``date, o, h, l, c, v, dr, sa``) fetched once a
day and stored byte for byte as received.

A vintage is ``<out_dir>/<local fetch date>/<ticker>.json``; the fetch time of each ticker is appended to
``<out_dir>/<local fetch date>/_fetched_at.txt`` as ``<ticker> <ISO time with offset>``. A vintage is never
overwritten: a past vintage cannot be fetched again, and a reader decides causality from the fetch day.
"""

import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from src.data912.client import Fetch, fetch_bytes
from src.data912.errors import HistoryPayloadError, TickerFormatError, VintageExistsError

URL_TEMPLATE = "https://data912.com/historical/bonds/{ticker}"
REQUIRED_FIELDS = ("date", "o", "h", "l", "c", "v", "dr", "sa")
TICKER_PATTERN = re.compile(r"[A-Z0-9]{2,12}")
FETCHED_AT_FILE = "_fetched_at.txt"


@dataclass(frozen=True)
class HistoryVintage:
    ticker: str
    fetched_at: datetime
    n_rows: int
    first_date: date
    last_date: date
    payload: bytes


def check_ticker(ticker: str) -> str:
    if not TICKER_PATTERN.fullmatch(ticker):
        raise TickerFormatError(f"ticker {ticker!r} is not 2-12 upper-case letters or digits")
    return ticker


def history_url(ticker: str) -> str:
    return URL_TEMPLATE.format(ticker=check_ticker(ticker))


def _row_date(row: object, ticker: str) -> date:
    if not isinstance(row, dict):
        raise HistoryPayloadError(f"{ticker}: row {row!r:.120} is not an object")
    missing = [f for f in REQUIRED_FIELDS if f not in row]
    if missing:
        raise HistoryPayloadError(f"{ticker}: row {row!r:.120} lacks field(s) {missing}")
    value = row["date"]
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise HistoryPayloadError(f"{ticker}: date {value!r} is not YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise HistoryPayloadError(f"{ticker}: date {value!r} is not a calendar date") from exc


def parse_history(ticker: str, payload: bytes, fetched_at: datetime) -> HistoryVintage:
    if fetched_at.tzinfo is None:
        raise HistoryPayloadError("a fetch time needs a timezone offset")
    try:
        rows = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HistoryPayloadError(f"{ticker}: payload is not JSON: {payload[:120]!r}") from exc
    if not isinstance(rows, list) or not rows:
        raise HistoryPayloadError(f"{ticker}: payload is not a non-empty list: {payload[:200]!r}")
    dates = [_row_date(r, ticker) for r in rows]
    return HistoryVintage(ticker, fetched_at, len(rows), min(dates), max(dates), payload)


def fetch_history(ticker: str, fetch: Fetch = fetch_bytes) -> HistoryVintage:
    payload = fetch(history_url(ticker))
    return parse_history(ticker, payload, datetime.now().astimezone())


def vintage_path(out_dir: Path, ticker: str, day: date) -> Path:
    return out_dir / day.isoformat() / f"{check_ticker(ticker)}.json"


def save_vintage(vintage: HistoryVintage, out_dir: Path) -> Path:
    path = vintage_path(out_dir, vintage.ticker, vintage.fetched_at.date())
    if path.exists():
        raise VintageExistsError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(vintage.payload)
    os.replace(partial, path)
    with open(path.parent / FETCHED_AT_FILE, "a") as handle:
        handle.write(f"{vintage.ticker} {vintage.fetched_at.isoformat(timespec='seconds')}\n")
    return path
