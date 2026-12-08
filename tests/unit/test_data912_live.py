"""data912 live quote snapshots: endpoint URLs, payload validation and the append-only daily JSONL store (no network)."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.data912.errors import QuotePayloadError, UnknownEndpointError
from src.data912.live import ENDPOINTS, append_snapshot, endpoint_url, fetch_snapshot, parse_payload

ART = timezone(timedelta(hours=-3))
TAKEN = datetime(2026, 12, 2, 11, 0, 1, tzinfo=ART)
ROW = {
    "symbol": "AL30D",
    "q_bid": 2602.0,
    "px_bid": 65.72,
    "px_ask": 65.75,
    "q_ask": 990.0,
    "v": 376488.0,
    "q_op": 226.0,
    "c": 65.71,
    "pct_change": 1.51,
}
EMPTY_BOOK = {**ROW, "symbol": "AL41C", "q_bid": None, "px_bid": None, "px_ask": None, "q_ask": None}


def _text(rows) -> str:
    return json.dumps(rows)


class RecordingFetch:
    def __init__(self, body: bytes):
        self.body = body
        self.urls = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        return self.body


class TestEndpointUrl:
    def test_six_boards_share_one_url_pattern(self):
        assert ENDPOINTS == ("arg_bonds", "arg_notes", "arg_corp", "arg_stocks", "arg_cedears", "arg_options")
        assert [endpoint_url(e) for e in ENDPOINTS] == [f"https://data912.com/live/{e}" for e in ENDPOINTS]

    @pytest.mark.parametrize("endpoint", ["usa_stocks", "", "arg_bonds/../x", "ARG_BONDS"])
    def test_unknown_endpoint_raises(self, endpoint):
        with pytest.raises(UnknownEndpointError):
            endpoint_url(endpoint)

    def test_fetch_snapshot_requests_the_endpoint_url_and_stamps_a_local_offset(self):
        fetch = RecordingFetch(_text([ROW]).encode())
        snap = fetch_snapshot("arg_cedears", fetch)
        assert fetch.urls == ["https://data912.com/live/arg_cedears"]
        assert snap.taken_at.tzinfo is not None and snap.quotes[0].symbol == "AL30D"


class TestParsePayload:
    def test_typed_quotes_with_one_sided_book(self):
        snap = parse_payload(_text([ROW, EMPTY_BOOK]), TAKEN)
        assert [q.symbol for q in snap.quotes] == ["AL30D", "AL41C"]
        assert snap.quotes[0].px_ask == 65.75 and snap.quotes[1].px_bid is None
        assert snap.taken_at == TAKEN

    def test_unknown_vendor_field_is_kept_verbatim(self):
        snap = parse_payload(_text([{**ROW, "new_field": 1}]), TAKEN)
        assert json.loads(snap.payload)[0]["new_field"] == 1

    @pytest.mark.parametrize(
        "text",
        [
            "not json",
            _text({"Error": "rate limited"}),
            _text([]),
            _text([{k: v for k, v in ROW.items() if k != "c"}]),
            _text([{**ROW, "symbol": None}]),
            _text([{**ROW, "c": "65.7"}]),
            _text([{**ROW, "v": None}]),
        ],
        ids=["not-json", "error-object", "empty", "missing-field", "no-symbol", "string-number", "null-volume"],
    )
    def test_malformed_payload_raises(self, text):
        with pytest.raises(QuotePayloadError):
            parse_payload(text, TAKEN)

    def test_naive_timestamp_raises(self):
        with pytest.raises(QuotePayloadError, match="timezone"):
            parse_payload(_text([ROW]), TAKEN.replace(tzinfo=None))


class TestAppendSnapshot:
    def test_one_line_per_snapshot_in_the_local_day_file(self, tmp_path: Path):
        out = tmp_path / "quotes"
        first = append_snapshot(parse_payload(_text([ROW]), TAKEN), out)
        second = append_snapshot(parse_payload(_text([EMPTY_BOOK]), TAKEN + timedelta(minutes=15)), out)
        assert first == second == out / "2026-12-02.jsonl"
        lines = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
        assert [line["ts"] for line in lines] == ["2026-12-02T11:00:01-03:00", "2026-12-02T11:15:01-03:00"]
        assert lines[0]["rows"] == [ROW] and lines[1]["rows"] == [EMPTY_BOOK]

    def test_format_matches_the_former_recorder(self, tmp_path: Path):
        path = append_snapshot(parse_payload(_text([ROW]), TAKEN), tmp_path)
        assert path.read_text(encoding="utf-8") == json.dumps({"ts": "2026-12-02T11:00:01-03:00", "rows": [ROW]}) + "\n"

    def test_day_file_follows_the_snapshot_offset_not_utc(self, tmp_path: Path):
        late = datetime(2026, 12, 2, 22, 30, tzinfo=ART)  # 2026-12-03 01:30 UTC
        assert append_snapshot(parse_payload(_text([ROW]), late), tmp_path).name == "2026-12-02.jsonl"
