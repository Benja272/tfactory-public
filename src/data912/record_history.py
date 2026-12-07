"""Store today's data912 daily-history vintage of each named bond (run on weekdays at 16:35 ART by a timer).

    python -m src.data912.record_history --ticker AL29D AL30D ... --out-dir /srv/quotes/ar_bond_history

Writes ``<out-dir>/<local date>/<ticker>.json`` byte for byte and appends the fetch time to ``_fetched_at.txt``. A
ticker whose vintage of today is already stored is kept and not fetched again, so a rerun only fills the gaps. Each
ticker is fetched on its own: a failure prints its traceback, writes nothing for that ticker, does not stop the
others, and makes the run exit 1 at the end so the heartbeat reports it.
"""

import argparse
import http.client
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.data912.client import Fetch, fetch_bytes
from src.data912.errors import Data912Error
from src.data912.history import check_ticker, fetch_history, save_vintage, vintage_path

FETCH_ERRORS = (OSError, http.client.HTTPException, Data912Error)


def main(argv: Optional[List[str]] = None, fetch: Fetch = fetch_bytes) -> int:
    parser = argparse.ArgumentParser(description="Store today's data912 daily-history vintage per ticker")
    parser.add_argument("--ticker", action="extend", nargs="+", type=check_ticker, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(set(args.ticker)) != len(args.ticker):
        parser.error(f"repeated ticker in {args.ticker}")
    failed = []
    for ticker in args.ticker:
        existing = vintage_path(args.out_dir, ticker, datetime.now().astimezone().date())
        if existing.exists():
            print(f"{ticker} kept: {existing} already stored today")
            continue
        try:
            vintage = fetch_history(ticker, fetch)
        except FETCH_ERRORS as exc:
            traceback.print_exc()
            print(f"{ticker} FAILED: {exc!r:.300}", flush=True)
            failed.append(ticker)
            continue
        path = save_vintage(vintage, args.out_dir)
        print(
            f"{vintage.fetched_at.isoformat(timespec='seconds')} {ticker} {vintage.n_rows} rows "
            f"{vintage.first_date}..{vintage.last_date} -> {path}"
        )
    if failed:
        print(f"failed tickers: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
