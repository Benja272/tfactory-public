"""data912 live quote snapshots: payload validation and the append-only daily JSONL store (no network)."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.ar_bonds.errors import QuotePayloadError
from src.ar_bonds.live_quotes import append_snapshot, parse_payload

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
        lines = [json.loads(line) for line in first.read_text().splitlines()]
        assert [line["ts"] for line in lines] == ["2026-12-02T11:00:01-03:00", "2026-12-02T11:15:01-03:00"]
        assert lines[0]["rows"] == [ROW] and lines[1]["rows"] == [EMPTY_BOOK]

    def test_format_matches_the_former_recorder(self, tmp_path: Path):
        path = append_snapshot(parse_payload(_text([ROW]), TAKEN), tmp_path)
        assert path.read_text() == json.dumps({"ts": "2026-12-02T11:00:01-03:00", "rows": [ROW]}) + "\n"

    def test_day_file_follows_the_snapshot_offset_not_utc(self, tmp_path: Path):
        late = datetime(2026, 12, 2, 22, 30, tzinfo=ART)  # 2026-12-03 01:30 UTC
        assert append_snapshot(parse_payload(_text([ROW]), late), tmp_path).name == "2026-12-02.jsonl"
