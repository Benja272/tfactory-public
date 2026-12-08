"""The macro-regime cell: global HMM state x observable Argentine buckets.

These helpers were written for ``examples/macro_regime_conditional_table.py``, which is
lint-excluded and untested. They now have a second consumer — the regime observation
contract exported for the downstream ``regime_context`` report section — so the bucket edges,
the persistence filter and the state display names live here, once, instead of being
re-typed next to every caller.

The local axis is NOT inferred by a model: riesgo país and brecha levels are bucketed and
a bucket change is confirmed only after :data:`PERSIST` consecutive business days in the
new bucket (Argentine regimes are political eras visible in levels; an HMM over 21-day
changes flips weekly). The global axis is the walk-forward HMM state from the official
``GLOBAL_FEATURES`` preset, read from a ``MacroRegimeResult.to_csv`` export.

Everything here takes and returns pandas objects or plain values. Document assembly, the
part that must stay unit-testable without pandas, lives in
:mod:`src.analysis.regime_observation`.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.analysis.conditional_priors import CELL_LABELS

__all__ = [
    "BRECHA_EDGES",
    "BRECHA_LABELS",
    "GLOBAL_NAMES",
    "GLOBAL_STATE_KEYS",
    "PERSIST",
    "RIESGO_EDGES",
    "RIESGO_LABELS",
    "MacroRegimeCell",
    "ObservedCorrelation",
    "bucketize",
    "current_cell",
    "days_in_state",
    "local_buckets",
    "observed_correlations",
]

PERSIST = 10  # business days in the new bucket before a change is confirmed
RIESGO_EDGES: List[float] = [800, 1500]
RIESGO_LABELS: List[str] = ["RP<800", "RP800-1500", "RP>1500"]
BRECHA_EDGES: List[float] = [0.10, 0.40]
BRECHA_LABELS: List[str] = ["BR<10%", "BR10-40%", "BR>40%"]

RIESGO_LEVEL_COLUMN = "riesgo_pais_level"
BRECHA_LEVEL_COLUMN = "brecha_level"

# Ascending stress order, matching the walk-forward relabeling. The human labels are the
# priors catalog's, so the two exported documents cannot disagree on what "G2" means.
GLOBAL_STATE_KEYS: Tuple[str, ...] = ("G0", "G1", "G2", "G3")
GLOBAL_NAMES: Dict[int, str] = {index: f"{key} {CELL_LABELS[key]}" for index, key in enumerate(GLOBAL_STATE_KEYS)}


@dataclass(frozen=True)
class MacroRegimeCell:
    """The current macro-regime cell as plain values.

    ``global_state`` is Optional and the buckets may be None only so a caller can hand an
    unscored cell to the document builder, which rejects it; :func:`current_cell` always
    fills them.
    """

    as_of: str
    global_state: Optional[int]
    days_in_current_state: int
    riesgo_pais_bucket: Optional[str]
    brecha_bucket: Optional[str]


@dataclass(frozen=True)
class ObservedCorrelation:
    """One pair's trailing-window Pearson correlation and the window it rests on."""

    observed_value: float
    window_start: str
    window_end: str
    n_rows: int


def bucketize(level: pd.Series, edges: list, labels: list, persist: int = PERSIST) -> pd.Series:
    """Bucket a level series; a bucket change needs ``persist`` consecutive days to confirm.

    NaN levels carry the last confirmed bucket forward rather than clearing it, so a gap in
    the underlying series never invents a regime change.
    """
    raw = pd.cut(level, bins=[-np.inf, *edges, np.inf], labels=labels).astype("object")
    out, current, pending, streak = [], None, None, 0
    for value in raw:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            out.append(current)
            continue
        if current is None:
            current = value
        if value != current:
            streak = streak + 1 if value == pending else 1
            pending = value
            if streak >= persist:
                current, pending, streak = value, None, 0
        else:
            pending, streak = None, 0
        out.append(current)
    return pd.Series(out, index=level.index, dtype="object")


def local_buckets(matrix: pd.DataFrame, persist: int = PERSIST) -> Tuple[pd.Series, pd.Series]:
    """Return the persistence-filtered (riesgo país, brecha) bucket series for a matrix."""
    riesgo = bucketize(matrix[RIESGO_LEVEL_COLUMN], RIESGO_EDGES, RIESGO_LABELS, persist).rename("RP")
    brecha = bucketize(matrix[BRECHA_LEVEL_COLUMN], BRECHA_EDGES, BRECHA_LABELS, persist).rename("BR")
    return riesgo, brecha


def days_in_state(states: pd.Series) -> int:
    """Length of the trailing run of the final state, mirroring ``MacroRegimeResult``."""
    changed = states != states.shift(1)
    last_change_pos = int(np.flatnonzero(changed.to_numpy())[-1])
    return len(states) - last_change_pos


def current_cell(matrix: pd.DataFrame, states: pd.Series, persist: int = PERSIST) -> MacroRegimeCell:
    """Derive the current macro-regime cell as plain values.

    ``as_of`` is the last matrix row that carries a global state; a matrix tail the HMM has
    not scored is excluded rather than extrapolated. Raises when no matrix row is scored at
    all — a partial cell is worse than no export.
    """
    scored = states.dropna()
    scored = scored[scored.index.isin(matrix.index)]
    if scored.empty:
        raise ValueError("no matrix row carries a global state: the global state series does not cover the matrix")

    as_of = scored.index[-1]
    riesgo, brecha = local_buckets(matrix.loc[:as_of], persist)
    return MacroRegimeCell(
        as_of=str(as_of.date()),
        global_state=int(scored.iloc[-1]),
        days_in_current_state=days_in_state(scored),
        riesgo_pais_bucket=riesgo.iloc[-1],
        brecha_bucket=brecha.iloc[-1],
    )


def observed_correlations(
    matrix: pd.DataFrame,
    pairs: Sequence[Tuple[str, str]],
    *,
    as_of: str,
    window: int,
) -> Dict[Tuple[str, str], ObservedCorrelation]:
    """Pearson correlation of each pair over the trailing ``window`` business days up to ``as_of``.

    The window is a row count on the matrix index, not a calendar span, and it is the same
    rows for every pair. ``n_rows`` reports how many of those rows are non-NaN for that
    specific pair, so short coverage is visible to the caller instead of being absorbed.
    Raises when the history up to ``as_of`` is shorter than ``window``.
    """
    history = matrix.loc[: pd.Timestamp(as_of)]
    if len(history) < window:
        raise ValueError(f"matrix has {len(history)} rows up to {as_of}, fewer than the requested window of {window}")

    frame = history.iloc[-window:]
    window_start, window_end = str(frame.index[0].date()), str(frame.index[-1].date())

    observations: Dict[Tuple[str, str], ObservedCorrelation] = {}
    for pair in pairs:
        x, y = pair
        missing = [column for column in pair if column not in frame.columns]
        if missing:
            raise ValueError(f"matrix is missing columns {missing} needed for pair {x}~{y}")
        paired = frame[[x, y]].dropna()
        observations[pair] = ObservedCorrelation(
            observed_value=paired[x].corr(paired[y]) if len(paired) >= 2 else float("nan"),
            window_start=window_start,
            window_end=window_end,
            n_rows=len(paired),
        )
    return observations
