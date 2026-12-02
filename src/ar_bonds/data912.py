"""data912 daily snapshot adapter (``data/ar_bonds/{ticker}{line}.json``, see ``data/ar_bonds/README.md``).

Each file is the vendor's ``/historical/bonds/{ticker}`` answer: a list of rows ``date, o, h, l, c, v, dr, sa``,
or an object ``{"Error": ...}`` when the vendor has no data for that ticker and line. ``dr`` and ``sa`` are not used.
"""

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from src.ar_bonds.errors import SnapshotFormatError
from src.ar_bonds.prices import DirtyPriceSeries

SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "ar_bonds"
REQUIRED_FIELDS = ("date", "o", "h", "l", "c", "v")


class QuoteLine(Enum):
    MEP = "D"
    CABLE = "C"


@dataclass(frozen=True)
class Data912Snapshot:
    root: Path
    line: QuoteLine

    def load(self, ticker: str, admitted_until: pd.Timestamp) -> DirtyPriceSeries:
        name = f"{ticker}{self.line.value}"
        path = self.root / f"{name}.json"
        if not path.is_file():
            raise SnapshotFormatError(f"{name}: snapshot file {path} not found")
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise SnapshotFormatError(f"{name}: vendor returned no rows: {rows}")
        frame = pd.DataFrame(rows)
        missing = [f for f in REQUIRED_FIELDS if f not in frame.columns]
        if missing:
            raise SnapshotFormatError(f"{name}: missing field(s) {missing}")
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.set_index("date").sort_index()
        frame = frame.loc[frame.index <= admitted_until]
        return DirtyPriceSeries(
            ticker,
            pd.DatetimeIndex(frame.index),
            frame["o"].to_numpy(np.float64),
            frame["h"].to_numpy(np.float64),
            frame["l"].to_numpy(np.float64),
            frame["c"].to_numpy(np.float64),
            frame["v"].to_numpy(np.float64),
            admitted_until,
        )
