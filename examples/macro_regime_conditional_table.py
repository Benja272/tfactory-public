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
    PYTHONPATH=. python examples/macro_regime_conditional_table.py <macro_matrix.csv> <out_dir> \
        <global_states.csv> --export-observation regime_observation.json [--window 252]

If ``global_states.csv`` (a ``MacroRegimeResult.to_csv`` export) is omitted the official
global walk-forward is run first (about six minutes on the 2006-2026 window).

``--export-observation`` additionally writes the machine-readable regime observation
contract consumed by macro-pipeline's report layer: the current cell plus the trailing 21-day
correlations for exactly the pairs in ``src.analysis.conditional_priors.PRIORS_ALLOWLIST``,
so it pairs key-for-key with the priors document. The printed analysis below is unchanged
with or without the flag.

The bucket edges, the persistence filter and the state display names now live in
``src.analysis.regime_cell`` — the observation export needs the same definitions, and one
copy of them is the only way the two artifacts can agree.
"""

import argparse
import sys
from datetime import date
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
from src.analysis.regime_cell import (
    BRECHA_EDGES,
    BRECHA_LABELS,
    GLOBAL_NAMES,
    RIESGO_EDGES,
    RIESGO_LABELS,
    bucketize,
    current_cell,
    observed_correlations,
)
from src.analysis.regime_observation import (
    DEFAULT_WINDOW_BUSINESS_DAYS,
    build_observation_document,
    observed_pairs,
    write_observation_document,
)

MIN_CELL_DAYS = 63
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


def parse_args(argv: list) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conditional priors table: global regime state x Argentine buckets.")
    parser.add_argument("macro_matrix", type=Path, help="macro-pipeline macro matrix CSV")
    parser.add_argument("out_dir", type=Path, help="directory for the emitted CSV tables")
    parser.add_argument(
        "global_states",
        type=Path,
        nargs="?",
        default=None,
        help="MacroRegimeResult.to_csv global states export; omitted runs the walk-forward (~6 min)",
    )
    parser.add_argument(
        "--export-observation",
        type=Path,
        default=None,
        metavar="PATH",
        help="also write the regime observation JSON contract to PATH",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=DEFAULT_WINDOW_BUSINESS_DAYS,
        metavar="N",
        help=f"trailing business days behind each observed correlation (default {DEFAULT_WINDOW_BUSINESS_DAYS})",
    )
    return parser.parse_args(argv[1:])


def export_observation(
    matrix: pd.DataFrame,
    states: pd.Series,
    *,
    matrix_path: Path,
    states_path: Path | None,
    window: int,
    target: Path,
) -> None:
    """Write the regime observation contract from the already-loaded matrix and states."""
    cell = current_cell(matrix, states)
    observations = observed_correlations(matrix, observed_pairs(), as_of=cell["as_of"], window=window)
    document = build_observation_document(
        cell,
        observations,
        macro_matrix_path=matrix_path,
        global_states_path=states_path if states_path is not None else "walk-forward run in-process",
        generated_at=date.today().isoformat(),
        window_business_days=window,
    )
    written = write_observation_document(document, target)
    print(f"\nregime observation contract written: {written} ({len(document['observations'])} observations)")


def main(argv: list) -> int:
    args = parse_args(argv)
    matrix_path, out_dir, states_path = args.macro_matrix, args.out_dir, args.global_states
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

    if args.export_observation is not None:
        # Runs after every print, so stdout above is byte-identical with and without the flag.
        export_observation(
            matrix,
            g,
            matrix_path=matrix_path,
            states_path=states_path,
            window=args.window,
            target=args.export_observation,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
