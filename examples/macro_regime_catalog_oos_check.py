"""Out-of-sample check of the conditional priors catalog (macro-pipeline the conditional priors catalog v0.1).

Usage:
    PYTHONPATH=. python examples/macro_regime_catalog_oos_check.py <macro_matrix.csv> <global_states.csv>
    PYTHONPATH=. python examples/macro_regime_catalog_oos_check.py <macro_matrix.csv> <global_states.csv> \
        --export-priors conditional_priors.json

Non-overlapping 21-row observations (every 21st business day, all 21 offsets tried and
pooled as independent series for the bootstrap), chronological halves, correlation by
global state in each half plus a bootstrap 90% interval.

``--export-priors`` additionally writes the machine-readable conditional priors contract
consumed by macro-pipeline's report layer. The printed analysis is unchanged with or without it:
only the OOS-validated subset named in ``src.analysis.conditional_priors.PRIORS_ALLOWLIST``
is exported, and that allowlist — not this script — decides what ships.
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.conditional_priors import (
    PRIORS_ALLOWLIST,
    build_priors_document,
    write_priors_document,
)

parser = argparse.ArgumentParser(description="Out-of-sample check of the conditional priors catalog.")
parser.add_argument("macro_matrix", type=Path, help="macro-pipeline macro matrix CSV")
parser.add_argument("global_states", type=Path, help="MacroRegimeResult.to_csv global states export")
parser.add_argument(
    "--export-priors",
    type=Path,
    default=None,
    metavar="PATH",
    help="also write the conditional priors JSON contract to PATH",
)
args = parser.parse_args()

MATRIX = args.macro_matrix
GLOBAL_STATES = args.global_states
EXPORT_PRIORS = args.export_priors
SPLIT = "2018-01-01"
STEP = 21
N_BOOT = 2000
SEED = 7
rng = np.random.default_rng(SEED)

m = pd.read_csv(MATRIX, index_col=0, parse_dates=True)
g = pd.read_csv(GLOBAL_STATES, index_col=0, parse_dates=True)["state"].rename("G")
NAMES = {0: "G0 calm", 1: "G1 moderate", 2: "G2 elevated", 3: "G3 stress"}
PAIRS = [
    ("spx_logret21", "riesgo_pais_logchg21"),
    ("eem_logret21", "riesgo_pais_logchg21"),
    ("baa10y_d21", "riesgo_pais_logchg21"),
    ("dtwexbgs_logchg21", "eem_logret21"),
    ("gold_logchg21", "dfii10_d21"),
    ("riesgo_pais_logchg21", "brecha_d21"),
]
cols = sorted({c for p in PAIRS for c in p})
df = pd.concat([g, m[cols]], axis=1, sort=False).dropna(subset=["G"])
df["G"] = df["G"].astype(int)


def nonoverlap(frame: pd.DataFrame, offset: int) -> pd.DataFrame:
    return frame.iloc[offset::STEP]


def corr_by_state(frame: pd.DataFrame, a: str, b: str) -> dict:
    out = {}
    for s, sub in frame.groupby("G"):
        sub = sub[[a, b]].dropna()
        out[s] = (sub[a].corr(sub[b]) if len(sub) >= 8 else np.nan, len(sub))
    return out


def _boot_ci_array(sub: np.ndarray, generator: np.random.Generator) -> tuple:
    """Percentile bootstrap 90% interval for the correlation of a 2-column array.

    Returned unrounded: stdout formats to two decimals, the JSON export keeps four.
    """
    if len(sub) < 8:
        return (np.nan, np.nan)
    stats = []
    for _ in range(N_BOOT):
        idx = generator.integers(0, len(sub), len(sub))
        x = sub[idx]
        if x[:, 0].std() == 0 or x[:, 1].std() == 0:
            continue
        stats.append(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    return tuple(np.percentile(stats, [5, 95]))


def boot_ci(frame: pd.DataFrame, a: str, b: str, state: int) -> tuple:
    sub = frame[frame["G"] == state][[a, b]].dropna().to_numpy()
    lo, hi = _boot_ci_array(sub, rng)
    return (lo, hi, len(sub))


def corr_pooled(frame: pd.DataFrame, a: str, b: str) -> tuple:
    """Unconditional (all global states pooled) correlation and sample size."""
    sub = frame[[a, b]].dropna()
    return (sub[a].corr(sub[b]) if len(sub) >= 8 else np.nan, len(sub))


halves = {"calib 2009-2017": df.loc[: pd.Timestamp(SPLIT) - pd.Timedelta(days=1)], "test 2018-2026": df.loc[SPLIT:]}
# Stable machine-readable keys for the two chronological halves; the display names above
# carry dates and must not become part of the exported contract.
HALF_KEYS = {"calib 2009-2017": "calibration", "test 2018-2026": "test"}
# evidence[(a, b)][half_key][cell_key] = {point_estimate, ci_90, n_eff, n_bootstrap_basis}
evidence: dict = {pair: {key: {} for key in HALF_KEYS.values()} for pair in PAIRS}
print(f"rows: full={len(df)} " + " ".join(f"{k}={len(v)}" for k, v in halves.items()))
print("non-overlapping obs per half (offset 0): " + " ".join(f"{k}={len(nonoverlap(v, 0))}" for k, v in halves.items()))
print("state days per half:", {k: v["G"].value_counts().sort_index().to_dict() for k, v in halves.items()})
print()

rows = []
for a, b in PAIRS:
    for half_name, half in halves.items():
        # average correlation over the 21 offsets (each offset is a non-overlapping series)
        per_state = {s: [] for s in range(4)}
        per_state_n = {s: 0 for s in range(4)}
        for off in range(STEP):
            c = corr_by_state(nonoverlap(half, off), a, b)
            for s, (r, n) in c.items():
                if not np.isnan(r):
                    per_state[s].append(r)
                    per_state_n[s] = max(per_state_n[s], n)
        row = {"pair": f"{a[:9]}~{b[:9]}", "half": half_name}
        for s in range(4):
            r = np.mean(per_state[s]) if per_state[s] else np.nan
            lo, hi, n_basis = boot_ci(nonoverlap(half, 0), a, b, s)
            row[NAMES[s]] = (
                f"{r:+.2f} [{lo:+.2f},{hi:+.2f}] n={per_state_n[s]}" if not np.isnan(r) else f"n/a n={per_state_n[s]}"
            )
            evidence[(a, b)][HALF_KEYS[half_name]][f"G{s}"] = {
                "point_estimate": r,
                "ci_90": (lo, hi),
                "n_eff": per_state_n[s],
                "n_bootstrap_basis": n_basis,
            }
        rows.append(row)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 40)
print(pd.DataFrame(rows).to_string(index=False))

print(
    "\n=== monotonicity check (calm weakest -> stress strongest in |corr|), per pair and half, using offset-averaged corr"
)
for a, b in PAIRS:
    line = f"{a[:9]}~{b[:9]}: "
    for half_name, half in halves.items():
        vals = []
        for s in range(4):
            rs = [corr_by_state(nonoverlap(half, off), a, b).get(s, (np.nan, 0))[0] for off in range(STEP)]
            rs = [r for r in rs if not np.isnan(r)]
            vals.append(abs(np.mean(rs)) if rs else np.nan)
        ok = all(np.isnan(vals[i + 1]) or np.isnan(vals[i]) or vals[i + 1] >= vals[i] - 0.05 for i in range(3))
        line += f"{half_name}: |r| by state {np.round(vals, 2).tolist()} monotone={ok} | "
    print(line)

print("\n=== slope test: SPX 21d return on riesgo país 21d log change, by state, non-overlapping (offset 0), each half")
for half_name, half in halves.items():
    h = nonoverlap(half, 0)
    for s in range(4):
        sub = h[h["G"] == s][["spx_logret21", "riesgo_pais_logchg21"]].dropna()
        if len(sub) < 8:
            print(f"  {half_name} {NAMES[s]}: n={len(sub)} too few")
            continue
        x, y = sub["riesgo_pais_logchg21"].to_numpy(), sub["spx_logret21"].to_numpy()
        beta = np.cov(x, y)[0, 1] / x.var(ddof=1)
        resid = y - (y.mean() + beta * (x - x.mean()))
        se = np.sqrt(resid.var(ddof=2) / (x.var(ddof=1) * (len(x) - 1)))
        print(f"  {half_name} {NAMES[s]}: n={len(sub)} beta={beta:+.3f} se={se:.3f} t={beta / se:+.1f}")

if EXPORT_PRIORS is not None:
    # Unconditional ("constant") entries are not part of the printed per-state analysis, so
    # their evidence is computed here, after every print, with a dedicated generator. The
    # stdout above is therefore byte-identical with and without --export-priors.
    pooled_rng = np.random.default_rng(SEED)
    for allowlisted in PRIORS_ALLOWLIST:
        if allowlisted["conditioned_on"] != "constant":
            continue
        a, b = allowlisted["columns"]
        for half_name, half in halves.items():
            per_offset, n_eff = [], 0
            for off in range(STEP):
                r, n = corr_pooled(nonoverlap(half, off), a, b)
                if not np.isnan(r):
                    per_offset.append(r)
                    n_eff = max(n_eff, n)
            base = nonoverlap(half, 0)[[a, b]].dropna().to_numpy()
            lo, hi = _boot_ci_array(base, pooled_rng)
            evidence[(a, b)][HALF_KEYS[half_name]]["ALL"] = {
                "point_estimate": np.mean(per_offset) if per_offset else np.nan,
                "ci_90": (lo, hi),
                "n_eff": n_eff,
                "n_bootstrap_basis": len(base),
            }

    document = build_priors_document(
        evidence,
        macro_matrix_path=MATRIX,
        global_states_path=GLOBAL_STATES,
        generated_at=date.today().isoformat(),
        split_date=SPLIT,
        observation_step_days=STEP,
        bootstrap_resamples=N_BOOT,
    )
    written = write_priors_document(document, EXPORT_PRIORS)
    print(f"\nconditional priors contract written: {written} ({len(document['priors'])} entries)")
