"""
Conditional priors table: official global regime state x observable Argentine buckets.

Reproduces the conditional priors catalog (macro-pipeline). The global axis is the
walk-forward HMM state from the official ``GLOBAL_FEATURES`` preset. The local axis is
NOT inferred: riesgo país and brecha levels are bucketed and a bucket change is only
confirmed after ``PERSIST`` consecutive business days in the new bucket (Argentine
regimes are political eras visible in levels; an HMM over 21-day changes flips weekly).

Forward outcomes are the matrix's own 21-row columns shifted 21 rows ahead, so the
windows overlap: effective sample sizes are roughly days / 21 and every number here is
descriptive, not a test.

Usage:
    PYTHONPATH=. python examples/macro_regime_conditional_table.py <macro_matrix.csv> <out_dir> [global_states.csv]

If ``global_states.csv`` (a ``MacroRegimeResult.to_csv`` export) is omitted the official
global walk-forward is run first (about six minutes on the 2006-2026 window).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.macro_regime import (
    GLOBAL_FEATURES,
    GLOBAL_FEATURES_START,
    MacroRegimeWalkForward,
    global_config,
    load_macro_matrix,
    select_features,
)

PERSIST = 10  # business days in the new bucket before a change is confirmed
MIN_CELL_DAYS = 63
GLOBAL_NAMES = {0: "G0 calm", 1: "G1 moderate", 2: "G2 elevated", 3: "G3 stress"}
RIESGO_EDGES, RIESGO_LABELS = [800, 1500], ["RP<800", "RP800-1500", "RP>1500"]
BRECHA_EDGES, BRECHA_LABELS = [0.10, 0.40], ["BR<10%", "BR10-40%", "BR>40%"]
OUTCOME_COLUMNS = {
    "spx_fwd21": "spx_logret21",
    "eem_fwd21": "eem_logret21",
    "gold_fwd21": "gold_logchg21",
    "usd_fwd21": "dtwexbgs_logchg21",
    "riesgo_fwd21": "riesgo_pais_logchg21",
    "brecha_fwd21": "brecha_d21",
    "baa_fwd21bps": "baa10y_d21",
}
CORRELATION_PAIRS = [
    ("spx_logret21", "riesgo_pais_logchg21"),
    ("eem_logret21", "riesgo_pais_logchg21"),
    ("dtwexbgs_logchg21", "eem_logret21"),
    ("gold_logchg21", "dfii10_d21"),
    ("riesgo_pais_logchg21", "brecha_d21"),
    ("baa10y_d21", "riesgo_pais_logchg21"),
]


def bucketize(level: pd.Series, edges: list, labels: list, persist: int = PERSIST) -> pd.Series:
    """Bucket a level series; a bucket change needs ``persist`` consecutive days to confirm."""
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


def episode_summary(bucket: pd.Series) -> str:
    s = bucket.dropna()
    lengths = s.groupby((s != s.shift(1)).cumsum()).size()
    share = s.value_counts(normalize=True).round(2).to_dict()
    return f"episodes={len(lengths)} median_len={lengths.median():.0f}d min={lengths.min()}d share={share}"


def global_states(matrix: pd.DataFrame, states_path: Path | None) -> pd.Series:
    if states_path is not None:
        return pd.read_csv(states_path, index_col=0, parse_dates=True)["state"]
    frame = select_features(matrix, GLOBAL_FEATURES, start=GLOBAL_FEATURES_START)
    return MacroRegimeWalkForward(global_config()).run(frame).states["state"]


def cell_table(df: pd.DataFrame, local_col: str, outcomes: list) -> pd.DataFrame:
    rows = []
    for (gs, ls), sub in df.dropna(subset=[local_col]).groupby(["G", local_col]):
        if len(sub) < MIN_CELL_DAYS:
            continue
        row = {"global": gs, "local": ls, "days": len(sub), "n_eff": len(sub) // 21}
        for col in outcomes:
            values = sub[col].dropna()
            row[col] = values.mean() if len(values) >= 42 else np.nan
            row[col + "_hit"] = (values > 0).mean() if len(values) >= 42 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def correlation_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    groups = list(df.dropna(subset=[by]).groupby(by)) + [("ALL", df)]
    for key, sub in groups:
        row = {by: key, "days": len(sub)}
        for a, b in CORRELATION_PAIRS:
            row[f"{a[:6]}~{b[:6]}"] = sub[a].corr(sub[b])
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list) -> int:
    matrix_path, out_dir = Path(argv[1]), Path(argv[2])
    states_path = Path(argv[3]) if len(argv) > 3 else None
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    matrix = load_macro_matrix(matrix_path)
    g = global_states(matrix, states_path).rename("G")
    rp = bucketize(matrix["riesgo_pais_level"], RIESGO_EDGES, RIESGO_LABELS).rename("RP")
    br = bucketize(matrix["brecha_level"], BRECHA_EDGES, BRECHA_LABELS).rename("BR")
    print("riesgo bucket:", episode_summary(rp))
    print("brecha bucket:", episode_summary(br))

    outcomes = pd.DataFrame({name: matrix[col].shift(-21) for name, col in OUTCOME_COLUMNS.items()})
    contemporaneous = sorted({col for pair in CORRELATION_PAIRS for col in pair})
    df = pd.concat([g, rp, br, outcomes, matrix[contemporaneous]], axis=1, sort=False).dropna(subset=["G"])
    df["G"] = df["G"].astype(int).map(GLOBAL_NAMES)

    for local_col in ("RP", "BR"):
        table = cell_table(df, local_col, list(OUTCOME_COLUMNS))
        unconditional = {"global": "ALL", "local": "ALL", "days": len(df), "n_eff": len(df) // 21}
        unconditional.update(outcomes.loc[df.index].mean().to_dict())
        table = pd.concat([table, pd.DataFrame([unconditional])], ignore_index=True)
        print(f"\n=== forward 21d outcomes by global state x {local_col} (means; *_hit = share > 0)")
        print(table.round(3).to_string(index=False))
        table.to_csv(out_dir / f"cells_{local_col}.csv", index=False)

    print("\n=== contemporaneous 21d correlations by global state")
    print(correlation_table(df, "G").round(2).to_string(index=False))
    print("\n=== contemporaneous 21d correlations by riesgo bucket")
    print(correlation_table(df, "RP").round(2).to_string(index=False))

    last = df.dropna(subset=["RP"]).iloc[-1]
    print(f"\ncurrent cell {last.name.date()}: {last['G']} | {last['RP']} | {last['BR']}")
    df[["G", "RP", "BR"]].to_csv(out_dir / "joint_states.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
