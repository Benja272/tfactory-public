# T1 Evidence — PSR / DSR / MinBTL claim validation (weak-spots plan, Topic 1)

> **Reconstruction note.** The original file and scripts (`hand.py`, `s1_packages.py`, `s2_ml4t_oracle.py`,
> `s3_minbtl.py`, `s4_identity.py`, `load_ml4t.py`) lived in the session scratchpad, which was deleted by an
> external `/tmp` cleanup on 2026-08-21 before they were copied. This document is rewritten from the
> orchestrator's verbatim read of the original; all numbers below are as reported there. Scripts must be
> regenerated (P10 task) — the formulas and fixture values here are sufficient to do so.

Date: 2026-08-20. No repo file modified; nothing installed in the repo venv.
Environment: `quantstats 0.0.81` installed in a scratch venv; `quantstats-lumi 1.1.5` and `vectorbt 1.1.0`
unpacked from wheels (`--no-deps`) and their 6–10-line PSR/DSR functions re-executed verbatim;
`ml4t-diagnostic 0.1.2` unpacked and its stats modules loaded directly (heavy package `__init__` bypassed).

Primary sources read directly: `backtest-pseudo.pdf` (Bailey, Borwein, López de Prado, Zhu — preprint of
AMS Notices 61(5)) and `deflated-sharpe.pdf` (Bailey & López de Prado 2014, davidhbailey.com; worked
example on p.10 rendered as an image because the math glyphs do not extract as text).

---

## Ratified formulas

```
PSR(SR*)   = Φ[ (SR̂ − SR*)·√(T−1) / √(1 − γ3·SR̂ + ((γ4−1)/4)·SR̂²) ]
             SR̂ non-annualized (per-period mean/std, ddof=1); γ3 skewness; γ4 RAW (Pearson) kurtosis, normal = 3
E_N        = (1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)),   γ = 0.5772156649… (Euler–Mascheroni)   [Pseudo-Math Prop 2.1, Eq 2.4]
SR0        = √V[SR̂_n] · E_N                                                                      [DSR 2014, Eq 1/2]
DSR        = PSR(SR0)            (variance factor evaluated at SR̂, divided by T−1, as in 2014 Eq 2)
MinBTL(N, SR_target) = (E_N / SR_target)²  years    <   2·ln N / SR_target²                        [Thm 3.1, Eq 3.2]
Upper bound on E_N itself: √(2 ln N)                                                              [Eq 2.4 remark]
```

Paper worked example (DSR 2014 p.10), reproduced exactly by the hand implementation:
N=100, V[SR̂_n]=1/(2·250), T=1250, γ3=−3, γ4=10, SR̂=2.5/√250 → **SR0 = 0.1132, DSR = 0.9004**;
N=46 → **0.9505**; Normal returns (γ3=0, γ4=3), N=88 → **0.9505**. All four numbers match the paper.
These four points are the closed-form DSR fixture.

---

## Claim (a) — "three popular packages implement PSR/DSR wrong" — **CONFIRMED** (magnitude nuance)

Survey names `quantstats 0.0.81`, `quantstats-lumi 1.1.5`, `vectorbt 1.1.0`, all for the same defect:
**excess (Fisher) kurtosis fed into a formula that requires raw (Pearson) kurtosis**.

| Package / license | Code path | Kurtosis source | Formula | Failure mode |
|---|---|---|---|---|
| quantstats 0.0.81 (Apache-2.0) | `stats.py::probabilistic_ratio` | `returns.kurtosis()` = pandas → **excess** (docstring says "excess kurtosis, normal = 0") | `1 + 0.5·SR² − g3·SR + ((k−3)/4)·SR²` | `(k−3)/4` needs raw k; with excess k the factor becomes `1 + (k_raw−4)/4·SR²` |
| quantstats-lumi 1.1.5 (Apache) | `stats.py::probabilistic_ratio` | identical (diff: `periods=365`, `365**0.5`) | identical | identical |
| vectorbt 1.1.0 (Apache-2.0 **+ Commons Clause**, not OSI) | `returns/metrics.py::deflated_sharpe_ratio` via `accessors.py` with `kurtosis(returns, axis=0, bias=True)` | `scipy.stats.kurtosis` default `fisher=True` → **excess** | `1 − g3·SR + ((k−1)/4)·SR²` (correct form) | correct form, wrong input |

Both wrong paths collapse, for normal returns, to variance factor `1 − 0.25·SR²` instead of `1 + 0.5·SR²`
(survey statement confirmed). The factor hits 0 at SR = 2 and is negative above.

Numerical reproduction, PSR with SR* = 0, same sample moments fed to hand and package:

| case | SR̂ | γ4 raw | hand (paper) | quantstats live | qs/lumi verbatim | vectorbt verbatim | hand if excess fed |
|---|---|---|---|---|---|---|---|
| daily normal, T=1250 | 0.0900 | 3.003 | 0.999267 | 0.999291 | 0.999291 | 0.999291 | 0.999291 |
| daily t5, T=1250 | 0.0400 | 11.003 | 0.923530 | 0.923656 | 0.923656 | 0.923654 | 0.923656 |
| monthly, T=36 | 0.1434 | 2.916 | 0.799656 | 0.801454 | 0.801454 | 0.801590 | 0.801454 |
| quarterly, T=20 | 0.5234 | 5.080 | 0.956823 | 0.965932 | 0.965932 | 0.969889 | 0.965932 |
| annual returns, T=12 | 2.5644 | 3.173 | 0.999993 | 0.808* | **NaN** | **NaN** | NaN |

"hand if excess fed" equals the package columns to all printed digits: the discrepancy is fully explained by
the kurtosis convention (vectorbt differs in the 4th–6th digit only because it uses biased moments).
Bias direction: optimistic (+1.3e-4 daily t5, +1.8e-3 monthly, +9e-3 quarterly); sign flips for strongly
negative-skew inputs. *quantstats "live" on the annual case: `_prepare_returns` treated values > 1 as
prices and pct-changed them — a separate input-mangling hazard.

DSR (vectorbt verbatim, N=100, V=1/500): with raw kurtosis it matches hand to **0.0** (SR0 and √(T−1)
parts are right); as shipped (excess) it is biased −2.1e-5 daily, −1.7e-3 monthly (T=36), +1.6e-2
quarterly (T=20).

Magnitude vs survey: the survey says "~1e-7 at daily frequency"; measured ~1e-4 at daily SR ≈ 0.04–0.09
(σ_wrong/σ_right = 0.9963 at SR=0.1). Immaterial for daily returns, material at monthly/quarterly,
catastrophic at per-period SR ≥ 2.

Other findings: quantstats `annualize=True` multiplies the *probability* by `252**0.5` (0.99929 → 15.86);
`rf` is subtracted from the non-annualized SR̂ as SR* while the docstring calls it a risk-free rate;
vectorbt `nb_trials=1` returns NaN (`√0 · Φ⁻¹(0)`), so it cannot even serve as a PSR oracle.

Verdict: **CONFIRMED.** None of the three is a usable oracle.

---

## Claim (b) — "`ml4t-diagnostic` 0.1.2 (MIT) is a valid oracle" — **PARTIAL** (PSR yes, DSR **no**)

License: MIT. Conventions from source (`evaluation/stats/sharpe_inference.py`, `deflated_sharpe_ratio.py`,
`moments.py`):

- `probabilistic_sharpe_ratio(observed_sharpe, benchmark_sharpe, n_samples, skewness, kurtosis=3.0)`:
  `vc = 1 − g3·SR + (k−1)/4·SR²`, `std = √(vc/(n−1))`, kurtosis **raw/Pearson**, SR per-period → 2014-faithful.
  Seeded check, 200 random (T, df, SR*) cases: **max |hand − ml4t| = 2.2e-16**. Paper example via PSR with
  `benchmark_sharpe = SR0`: **0.900397** (paper 0.9004).
- `compute_expected_max_sharpe(n_trials, variance_trials)` = `√V · E_N`: matches hand SR0 exactly (0.113172
  on the paper example; 0.0 difference for N = 2…10000 at V = 1). Returns 0.0 for `n_trials ≤ 1` or `V ≤ 0`.
- **Wart**: `if variance_component <= 0: variance_component = 0.01` → fabricated PSR (SR=1, γ3=+2, γ4=3 →
  ml4t 1.0, hand NaN). Pin fixtures away from `1 − γ3·SR + (γ4−1)/4·SR² ≤ 0`.
- Moments (`compute_return_statistics`): SR = mean/std(ddof=1); skew/kurtosis are **hybrid** (biased central
  moments over the ddof=1 std) — neither scipy `bias=True` nor `bias=False`. Pass moments explicitly.

**The survey did not check the DSR entry point.** `deflated_sharpe_ratio(...)` and
`deflated_sharpe_ratio_from_statistics(...)` implement the **2025** López de Prado–Lipton–Zoonekynd variant
(docstrings cite "How to Use the Sharpe Ratio", Eq. 2-5, 26, 29), not the 2014 closed form:
1. variance factor evaluated at the **threshold** `SR0 + benchmark` instead of at `SR̂`;
2. divided by **T**, not T−1;
3. multiplied by a squared "variance rescaling factor" `√V[max_K X_k]` from the 2025 paper's Exhibit 3
   (0.42942 at K=100 → ×0.1844), linearly interpolated, clamped at the K=100 row above 100.

Paper example through that function: **0.999220** vs paper **0.9004**. N=46 and N=88: 0.9999 vs 0.9505.
Variance used: 2.02e-4 (ml4t) vs 1.225e-3 (2014). Same inputs, different estimator.

Verdict: **PARTIAL.** Oracle only via `probabilistic_sharpe_ratio` (explicit moments, SR0 as
`benchmark_sharpe`, fixtures away from the clamp) and `compute_expected_max_sharpe`. Its
`deflated_sharpe_ratio*` must **not** be frozen as 2014 DSR references.

---

## Claim (c) — MinBTL correction and the 5-example table — **CONFIRMED**

From the preprint (Prop 2.1 / Thm 3.1, proof in the appendix):
- Eq (2.4): `E[max_N] ≈ (1−γ)·Z⁻¹[1−1/N] + γ·Z⁻¹[1−1/(N e)]`, upper bound `√(2 ln N)`. Derivation: Gumbel
  MDA of the Gaussian, location `α = Z⁻¹[1−1/N]`, scale `β = Z⁻¹[1−1/(Ne)] − α`, `E[max] ≈ α + γβ` ✓.
- Eq (3.2): `MinBTL ≈ ((…)/E[max_N])² < 2 ln N / E[max_N]²`. The paper's text repeats the bound as
  `MinBTL < 2 ln[N] / E[max_N]²`.
- Notational sloppiness: `E[max_N]` in the denominator is the *target* level (fixed at 1 in Fig. 2), in the
  numerator it is Eq 2.4. Ratified parameterization: `MinBTL(N, SR_target) = (E_N/SR_target)²`.

`docs/STATISTICAL_AUDIT_REVIEW.md:35` records `< 2·ln[N] / E[max_N]` (unsquared). Both survey corrections
hold: (1) the denominator is squared; (2) it is the loose upper bound, not the estimate. At SR_target = 1
the audit expression gives 3.41 y at N=45 and 4.24 y at N=1000 — 0.68× and 0.40× the estimate, i.e.
**below** it, so not even a bound.

Five-example table (identical to the survey to 6 decimals) plus an independent Monte Carlo of E[max_N]
(2e6 standard normals per N) — the Gumbel approximation overshoots the true mean by ~0.01–0.04, the paper's
own `N >> 1` caveat:

| N | E_N (Eq 2.4) | MC E[max] | √(2 ln N) | MinBTL @ SR*=1 | bound 2 ln N | paper statement |
|---|---|---|---|---|---|---|
| 7 | 1.386774 | 1.3510 | 1.972770 | 1.9231 | 3.8918 | "7 trials … SR 1 for a 2-year backtest" ✓ |
| 10 | 1.574598 | 1.5389 | 2.145966 | 2.4794 | 4.6052 | "expected … SR of 1.57" ✓ exact |
| 45 | 2.235640 | 2.2075 | 2.759225 | 4.9981 | 7.6133 | "5 years … no more than 45" ✓ |
| 128 | 2.616269 | 2.5912 | 3.115134 | 6.8449 | 9.7041 | "above 2.6" ✓ |
| 1000 | 3.255122 | 3.2432 | 3.716922 | 10.5958 | 13.8155 | Fig. 2 ≈ 10.6 ✓ |

Round-trip Eq 3.1: `y^(−1/2)·E_N = 1.000000` at `y = MinBTL` for N = 7, 45, 1000.
SR_target sensitivity (N=1000): 42.4 y @0.5, 10.6 y @1.0, 4.7 y @1.5, 2.6 y @2.0.

Verdict: **CONFIRMED.** The table is a valid closed-form fixture; no oracle package needed.

---

## Claim (d) — "E_N ≡ DSR's SR0, one primitive serves both" — **CONFIRMED** (scaling made explicit)

`SR0 = √V[SR̂_n]·E_N`. Same Euler–Mascheroni-corrected Gumbel-location expression; E_N is SR0 with V = 1
(the Pseudo-Math setting where SR̂ ~ N(0,1)). Neither is the bound; `√(2 ln N)` appears only on the right
of Eq 3.2. Numerically: `max |E_N − SR0(V=1)| = 0.0` over N = 2…10000; `SR0(V)/√V = E_N` exactly;
ml4t `compute_expected_max_sharpe(N, 1.0)` equals both.

P10 consequences: one primitive `expected_max_std_normal(N)`; the DSR consumer multiplies by `√V[SR̂_n]`
with V in the **same per-period units as SR̂** (the paper converts annual 1/2 to 1/(2·250)); the MinBTL
consumer uses it bare and squares the ratio to SR_target. Guard N ≤ 1 (Φ⁻¹(0) = −∞). Both consumers take
N_eff (D5) — the preprint itself recommends a PCA-style reduction for correlated trials.

---

## Repo status (2026-08-20)

No PSR/DSR/MinBTL implementation in `src/`. Only mentions: `tests/calibration/test_p0_baseline_b0.py`,
`test_p1_baseline_b1.py`, `baselines/B0.json`, `B1.json` ("P10 will add PSR/DSR deflation").
`docs/STATISTICAL_AUDIT_REVIEW.md:35` carries the unsquared bound (fix task F1); line 661 (M1) specifies
Bailey & López de Prado 2014 and non-annualized SR — consistent with the ratified formulas.

---

## Decision fork — oracle strategy for P10 (as presented)

- **O1. Closed-form only.** Paper example (4 DSR points) + MinBTL 5-row table as fixtures.
- **O2. O1 + `ml4t-diagnostic` 0.1.2 PSR-level oracle (MIT) in a throwaway venv** — `probabilistic_sharpe_ratio`
  (explicit moments, `benchmark_sharpe = SR0`) and `compute_expected_max_sharpe` generate seeded fixtures;
  never its `deflated_sharpe_ratio*`; pin 0.1.2; document the clamp.
- **O3. O1 + a second independent convention witness** (`ffn` git master, MIT, unreleased; or `pypbo`, GPL
  run-only).

Orthogonal points surfaced: `SR_target` must be an explicit MinBTL parameter (default 1.0, paper's Fig. 2);
V[SR̂_n] per-period; 2014 vs 2025 estimator is a real fork (variance at SR̂ vs at SR0; T−1 vs T; V[max]
rescale) — the audit (M1) specifies 2014; audit-doc fix:
`MinBTL ≈ (E_N/SR_target)² < 2·ln N / SR_target²`.

**Verdicts (Benjamin, 2026-08-21): 2014 now with 2025 tracked; oracle O2.** See plan Outcomes, Topic 1.
