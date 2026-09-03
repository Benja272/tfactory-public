# T3 Evidence — Vince CAR sizing: density-term concern (weak-spots plan, Topic 3)

> **Reconstruction note.** The original evidence file and scripts (`t3_density_study.py`, `t3_followups.py`,
> `results.json`, LSPM source tree) were lost with the session scratchpad (external `/tmp` cleanup,
> 2026-08-21). Rewritten from the validation agent's final report (project notes an earlier note holds the agent's own
> summary). Numbers are as reported; the brute-force script must be regenerated if the study is re-run.

Date: 2026-08-20. Code studied: **PR #6 `feat/p6-position-sizing` (f302bc8, open)** — P6 is NOT on main
(tasks 6.x unchecked; main still permutes without replacement).

## Shipped formula (PR #6 `_target_n_sims`)

```
z      = norm.ppf(1 − (1 − conf)/2)
n_ruin = (z/err)² · 0.25
n_car  = (z/err)² · conf·(1 − conf)
n      = max(n_ruin, n_car)
```
Defaults → n = 9603 (ruin term) vs 1824 (CAR term). The max_dd p99 quantile is **not** sized.
`confidence` doubles as quantile level and CI level (conflation). Docstring says "±error margin for CAR
estimate"; typed fields never state units.

## Theory

The asymptotic variance of the sample p-quantile from n iid draws is `p(1−p) / (n·f(q_p)²)`. The binomial
sizing controls **rank** precision (`F(CAR^) ∈ [p ± err]`); **value** precision is `err / f(q_p)`. The
shipped formula omits the `1/f(q_p)²` term.

## Brute-force study (40 cells: 5 heavy-tail regimes × nT ∈ {50, 200} × quantiles; 2e6-path reference; 400 reps)

- Rank half-width matches the claim to 3 decimals in every cell.
- Value SD matches `√(p(1−p)/n) / f` within ~10% (KDE density at the quantile is reliable).
- Densities: f(q95) ∈ [0.67, 2.77], f(q99) ∈ [0.18, 1.17] per unit drawdown → realized value half-width /
  nominal 0.01 ranges **0.16× – 2.44×**.

| Target | Regime summary | Ratio realized/claimed | Coverage of ±0.01 |
|---|---|---|---|
| As shipped n=9603, CAR p95 | all regimes | worst 0.64 | 1.00 |
| As shipped n=9603, max_dd p99 | t3 / t3-lev, nT=50 | 1.02–1.13 (needs 11.8–12k) | 0.92–0.94 |
| CAR-only target n=1824, p95 | heavy tails | up to 1.49 | 0.81 |
| CAR-only target n=1824, p99 | heavy tails | up to 2.44 (n needed up to 2.3×) | 0.59 |
| confidence=0.99: n_car=656 | — | rank band [0.98, 1.00] reaches the sample max | hidden by n_ruin=16,587 |

Conclusion: the omission is real but masked by the ruin term today; it matters only if the CAR target ever
governs, and `n_sims_target_car` records a number that would not deliver ±0.01 in value.

## LSPM 0.1-3 (R; Vince co-author; GPL)

CRAN archive has no LSPM tarball; GitHub mirror used. `probDrawdown` = P(maxDD ≥ DD | horizon h) for
h = 1..horizon: EXACT probability-weighted enumeration of NR^h sequences when ≤ (σ/error)²·0.25 = 2.25e6,
else uniform index sampling with probability weights (ratio estimator); horizon > calc.max=10 is a DEoptim
exponential EXTRAPOLATION, not ground truth. With-replacement only. It never computes a quantile, so it says
nothing about n_sims/density. As an oracle it would validate only the drawdown definition + n^q law for
NR ≤ 8, h ≤ 10 — the same exact enumeration is ~30 lines of numpy. Docker r-base run ~1–2 h, fixture-only;
marginal value = independent authorship of the definition.

## Decision fork (as presented)

- **A** keep + document rank semantics (+ guard `err < (1−p)/2`) — zero numeric change; `n_sims_target_car`
  stays misleading and p99 unsized.
- **B** adaptive density top-up (KDE f at q̂, `n_val = n_rank/f̂²`, capped) — true value-unit precision,
  2–4× cost in heavy tails, data-dependent n, cache token bump, new knob.
- **C** keep n, add exact distribution-free order-statistic CI fields for CAR/max_dd — verified coverage
  0.935–0.98, cheap, exposes regime dependence honestly.

**Verdict (Benjamin, 2026-08-21): A+C.** Also split `confidence` into quantile level vs CI level. LSPM
oracle not worth it. Routes to PR #6 follow-ups (plan F7).
