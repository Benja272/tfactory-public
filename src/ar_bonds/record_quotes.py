"""Record one data912 live quote snapshot (run every 15 minutes during BYMA hours by a systemd timer).

    python -m src.ar_bonds.record_quotes --out-dir /srv/quotes

Any failure (network, HTTP status, malformed payload) exits non-zero with the traceback, so the run is reported as
failed; nothing is written for a failed snapshot.
"""

import argparse
from pathlib import Path
from typing import List, Optional

from src.ar_bonds.live_quotes import append_snapshot, fetch_snapshot


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Append one data912 live quote snapshot to <out-dir>/<date>.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    snapshot = fetch_snapshot()
    path = append_snapshot(snapshot, args.out_dir)
    print(f"{snapshot.taken_at.isoformat(timespec='seconds')} {len(snapshot.quotes)} quotes -> {path}")


if __name__ == "__main__":
    main()
