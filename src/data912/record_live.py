"""Record one data912 live quote snapshot of each named board (run every 5 or 15 minutes in BYMA hours by a timer).

    python -m src.data912.record_live --endpoint arg_bonds --out-dir /srv/quotes/ar_bonds
    python -m src.data912.record_live --endpoint arg_bonds arg_notes ... --out-dir /srv/quotes/ar_market

One endpoint writes ``<out-dir>/<date>.jsonl``; several write ``<out-dir>/<endpoint>/<date>.jsonl``. Each endpoint is
fetched on its own: a failure (network, HTTP status, malformed payload) prints its traceback, writes nothing for that
endpoint, does not stop the others, and makes the run exit 1 at the end so the heartbeat reports it.
"""

import argparse
import http.client
import sys
import traceback
from pathlib import Path
from typing import List, Optional

from src.data912.client import Fetch, fetch_bytes
from src.data912.errors import Data912Error
from src.data912.live import ENDPOINTS, append_snapshot, fetch_snapshot

FETCH_ERRORS = (OSError, http.client.HTTPException, UnicodeDecodeError, Data912Error)


def main(argv: Optional[List[str]] = None, fetch: Fetch = fetch_bytes) -> int:
    parser = argparse.ArgumentParser(description="Append one data912 live quote snapshot per endpoint")
    parser.add_argument("--endpoint", action="extend", nargs="+", choices=ENDPOINTS, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(set(args.endpoint)) != len(args.endpoint):
        parser.error(f"repeated endpoint in {args.endpoint}")
    failed = []
    for endpoint in args.endpoint:
        target = args.out_dir if len(args.endpoint) == 1 else args.out_dir / endpoint
        try:
            snapshot = fetch_snapshot(endpoint, fetch)
        except FETCH_ERRORS as exc:
            traceback.print_exc()
            print(f"{endpoint} FAILED: {exc!r:.300}", flush=True)
            failed.append(endpoint)
            continue
        path = append_snapshot(snapshot, target)
        print(f"{snapshot.taken_at.isoformat(timespec='seconds')} {endpoint} {len(snapshot.quotes)} quotes -> {path}")
    if failed:
        print(f"failed endpoints: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
