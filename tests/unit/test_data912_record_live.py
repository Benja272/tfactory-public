"""record_live CLI: single-endpoint layout (the bond recorder's files), multi-endpoint layout, partial failure."""

import json
import urllib.error
from datetime import datetime
from pathlib import Path

import pytest

from src.data912.live import ENDPOINTS
from src.data912.record_live import main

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


def _url(endpoint: str) -> str:
    return f"https://data912.com/live/{endpoint}"


def _body(symbol: str) -> bytes:
    return json.dumps([{**ROW, "symbol": symbol}]).encode()


def _today() -> str:
    return f"{datetime.now().astimezone():%Y-%m-%d}"


class TestRecordLive:
    def test_one_endpoint_writes_the_day_file_directly_in_out_dir(self, tmp_path: Path):
        fetch = FakeFetch({_url("arg_bonds"): _body("AL30D")})
        assert main(["--endpoint", "arg_bonds", "--out-dir", str(tmp_path)], fetch) == 0
        assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [f"{_today()}.jsonl"]
        line = json.loads((tmp_path / f"{_today()}.jsonl").read_text(encoding="utf-8"))
        assert list(line) == ["ts", "rows"] and line["rows"] == [ROW]

    def test_several_endpoints_write_one_folder_each(self, tmp_path: Path):
        fetch = FakeFetch({_url(e): _body(e.upper()) for e in ENDPOINTS})
        assert main(["--endpoint", *ENDPOINTS, "--out-dir", str(tmp_path)], fetch) == 0
        assert fetch.urls == [_url(e) for e in ENDPOINTS]
        for endpoint in ENDPOINTS:
            rows = json.loads((tmp_path / endpoint / f"{_today()}.jsonl").read_text(encoding="utf-8"))["rows"]
            assert rows[0]["symbol"] == endpoint.upper()
        assert not list(tmp_path.glob("*.jsonl"))

    def test_repeated_flag_form_is_accepted(self, tmp_path: Path):
        fetch = FakeFetch({_url("arg_bonds"): _body("A"), _url("arg_notes"): _body("B")})
        assert main(["--endpoint", "arg_bonds", "--endpoint", "arg_notes", "--out-dir", str(tmp_path)], fetch) == 0
        assert (tmp_path / "arg_notes" / f"{_today()}.jsonl").is_file()

    def test_partial_failure_writes_the_others_and_exits_one(self, tmp_path: Path):
        fetch = FakeFetch(
            {
                _url("arg_bonds"): _body("AL30D"),
                _url("arg_notes"): urllib.error.URLError("timed out"),
                _url("arg_corp"): b'{"Error": "rate limited"}',
                _url("arg_stocks"): _body("GGAL"),
            }
        )
        argv = ["--endpoint", "arg_bonds", "arg_notes", "arg_corp", "arg_stocks", "--out-dir", str(tmp_path)]
        assert main(argv, fetch) == 1
        assert len(fetch.urls) == 4
        assert sorted(p.name for p in tmp_path.iterdir()) == ["arg_bonds", "arg_stocks"]

    def test_single_endpoint_failure_writes_nothing_and_exits_one(self, tmp_path: Path):
        fetch = FakeFetch({_url("arg_bonds"): b"[]"})
        assert main(["--endpoint", "arg_bonds", "--out-dir", str(tmp_path)], fetch) == 1
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize(
        "argv",
        [["--endpoint", "usa_stocks"], ["--endpoint", "arg_bonds", "arg_bonds"], []],
        ids=["unknown", "repeated", "missing"],
    )
    def test_bad_endpoint_arguments_are_refused(self, tmp_path: Path, argv):
        with pytest.raises(SystemExit) as exc:
            main([*argv, "--out-dir", str(tmp_path)], FakeFetch({}))
        assert exc.value.code == 2
