"""data912 daily-history vintages: payload validation, byte-for-byte day layout, no overwrite, record_history CLI."""

import json
import urllib.error
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.data912.errors import HistoryPayloadError, TickerFormatError, VintageExistsError
from src.data912.history import FETCHED_AT_FILE, fetch_history, history_url, parse_history, save_vintage
from src.data912.record_history import main

ART = timezone(timedelta(hours=-3))
FETCHED = datetime(2026, 12, 2, 16, 35, 2, tzinfo=ART)
ROWS = [
    {"date": "2026-11-28", "o": 51.68, "h": 51.68, "l": 51.21, "c": 51.42, "v": 115040338.0, "dr": -0.0025, "sa": 0.2},
    {"date": "2026-12-01", "o": 51.5, "h": 51.9, "l": 51.3, "c": 51.8, "v": 98000000.0, "dr": 0.0074, "sa": 0.19},
]
# Vendor spacing and key order kept on purpose: the store must hold these exact bytes, not a re-serialisation.
RAW = b'[{"date":"2026-11-28","o":51.68,"h":51.68,"l":51.21,"c":51.42,"v":115040338.0,"dr":-0.0025,"sa":0.2},\n {"date":"2026-12-01","sa":0.19,"o":51.5,"h":51.9,"l":51.3,"c":51.8,"v":98000000.0,"dr":0.0074}]'


class FakeFetch:
    """Answers each URL from a table: bytes are returned, an exception is raised."""

    def __init__(self, answers):
        self.answers = answers
        self.urls = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        answer = self.answers[url]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _url(ticker: str) -> str:
    return f"https://data912.com/historical/bonds/{ticker}"


class TestParseHistory:
    def test_summary_of_a_valid_payload(self):
        vintage = parse_history("AL30D", RAW, FETCHED)
        assert json.loads(RAW) == ROWS
        assert (vintage.n_rows, vintage.first_date, vintage.last_date) == (2, date(2026, 11, 28), date(2026, 12, 1))
        assert vintage.payload is RAW and vintage.fetched_at == FETCHED

    @pytest.mark.parametrize(
        "payload",
        [
            b"not json",
            b"\xff\xfe",
            json.dumps({"Error": "no data"}).encode(),
            b"[]",
            json.dumps([ROWS[0], "row"]).encode(),
            json.dumps([{k: v for k, v in ROWS[0].items() if k != "sa"}]).encode(),
            json.dumps([{k: v for k, v in ROWS[0].items() if k != "c"}]).encode(),
            json.dumps([{**ROWS[0], "date": "2026-11-28T00:00:00"}]).encode(),
            json.dumps([{**ROWS[0], "date": "2026-02-30"}]).encode(),
            json.dumps([{**ROWS[0], "date": None}]).encode(),
        ],
        ids=[
            "not-json",
            "not-utf8",
            "error-object",
            "empty",
            "non-object-row",
            "missing-sa",
            "missing-close",
            "datetime",
            "no-such-day",
            "null-date",
        ],
    )
    def test_malformed_payload_raises(self, payload):
        with pytest.raises(HistoryPayloadError):
            parse_history("AL30D", payload, FETCHED)

    def test_naive_fetch_time_raises(self):
        with pytest.raises(HistoryPayloadError, match="timezone"):
            parse_history("AL30D", RAW, FETCHED.replace(tzinfo=None))

    @pytest.mark.parametrize("ticker", ["al30d", "AL30D/../x", "", "A", "AL 30"])
    def test_bad_ticker_raises(self, ticker):
        with pytest.raises(TickerFormatError):
            history_url(ticker)

    def test_fetch_requests_the_ticker_url(self):
        fetch = FakeFetch({_url("GD30D"): RAW})
        vintage = fetch_history("GD30D", fetch)
        assert fetch.urls == [_url("GD30D")] and vintage.ticker == "GD30D" and vintage.fetched_at.tzinfo is not None


class TestSaveVintage:
    def test_bytes_and_fetch_time_under_the_local_fetch_day(self, tmp_path: Path):
        path = save_vintage(parse_history("AL30D", RAW, FETCHED), tmp_path)
        other = save_vintage(parse_history("GD30D", RAW, FETCHED + timedelta(seconds=1)), tmp_path)
        assert path == tmp_path / "2026-12-02" / "AL30D.json" and other.parent == path.parent
        assert path.read_bytes() == RAW
        assert (path.parent / FETCHED_AT_FILE).read_text(encoding="utf-8") == (
            "AL30D 2026-12-02T16:35:02-03:00\nGD30D 2026-12-02T16:35:03-03:00\n"
        )
        assert sorted(p.name for p in path.parent.iterdir()) == ["AL30D.json", "GD30D.json", FETCHED_AT_FILE]

    def test_day_folder_follows_the_fetch_offset_not_utc(self, tmp_path: Path):
        late = datetime(2026, 12, 2, 22, 30, tzinfo=ART)  # 2026-12-03 01:30 UTC
        assert save_vintage(parse_history("AL30D", RAW, late), tmp_path).parent.name == "2026-12-02"

    def test_a_stored_vintage_is_never_overwritten(self, tmp_path: Path):
        path = save_vintage(parse_history("AL30D", RAW, FETCHED), tmp_path)
        with pytest.raises(VintageExistsError):
            save_vintage(parse_history("AL30D", b"[" + RAW[1:], FETCHED + timedelta(hours=1)), tmp_path)
        assert path.read_bytes() == RAW
        assert len((path.parent / FETCHED_AT_FILE).read_text(encoding="utf-8").splitlines()) == 1


class TestRecordHistory:
    def test_each_ticker_stored_and_a_rerun_keeps_them(self, tmp_path: Path):
        fetch = FakeFetch({_url("AL30D"): RAW, _url("GD30D"): RAW})
        assert main(["--ticker", "AL30D", "GD30D", "--out-dir", str(tmp_path)], fetch) == 0
        day = tmp_path / f"{datetime.now().astimezone():%Y-%m-%d}"
        assert (day / "AL30D.json").read_bytes() == (day / "GD30D.json").read_bytes() == RAW
        assert main(["--ticker", "AL30D", "--ticker", "GD30D", "--out-dir", str(tmp_path)], fetch) == 0
        assert len(fetch.urls) == 2

    def test_partial_failure_stores_the_others_and_exits_one(self, tmp_path: Path):
        fetch = FakeFetch(
            {
                _url("AL29D"): urllib.error.HTTPError(_url("AL29D"), 502, "Bad Gateway", {}, None),
                _url("AL30D"): b'{"Error": "no data"}',
                _url("GD30D"): RAW,
            }
        )
        assert main(["--ticker", "AL29D", "AL30D", "GD30D", "--out-dir", str(tmp_path)], fetch) == 1
        (day,) = tmp_path.iterdir()
        assert sorted(p.name for p in day.iterdir()) == ["GD30D.json", FETCHED_AT_FILE]

    @pytest.mark.parametrize(
        "argv", [["--ticker", "al30d"], ["--ticker", "AL30D", "AL30D"], []], ids=["format", "repeated", "missing"]
    )
    def test_bad_ticker_arguments_are_refused(self, tmp_path: Path, argv):
        with pytest.raises(SystemExit) as exc:
            main([*argv, "--out-dir", str(tmp_path)], FakeFetch({}))
        assert exc.value.code == 2
