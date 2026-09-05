"""Out-of-sample check of the conditional priors catalog (macro-pipeline the conditional priors catalog v0.1).

Usage:
    python examples/macro_regime_catalog_oos_check.py <macro_matrix.csv> <global_states.csv>


Non-overlapping 21-row observations (every 21st business day, all 21 offsets tried and
pooled as independent series for the bootstrap), chronological halves, correlation by
global state in each half plus a bootstrap 90% interval.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MATRIX = Path(sys.argv[1])
GLOBAL_STATES = Path(sys.argv[2])
SPLIT = "2018-01-01"
STEP = 21
N_BOOT = 2000
rng = np.random.default_rng(7)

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


def boot_ci(frame: pd.DataFrame, a: str, b: str, state: int) -> tuple:
    sub = frame[frame["G"] == state][[a, b]].dropna().to_numpy()
    if len(sub) < 8:
        return (np.nan, np.nan)
    stats = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(sub), len(sub))
        x = sub[idx]
        if x[:, 0].std() == 0 or x[:, 1].std() == 0:
            continue
        stats.append(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    return tuple(np.round(np.percentile(stats, [5, 95]), 2))


halves = {"calib 2009-2017": df.loc[: pd.Timestamp(SPLIT) - pd.Timedelta(days=1)], "test 2018-2026": df.loc[SPLIT:]}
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
            lo, hi = boot_ci(nonoverlap(half, 0), a, b, s)
            row[NAMES[s]] = (
                f"{r:+.2f} [{lo:+.2f},{hi:+.2f}] n={per_state_n[s]}" if not np.isnan(r) else f"n/a n={per_state_n[s]}"
            )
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
