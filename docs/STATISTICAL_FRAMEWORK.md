# tfactory statistical framework

Single reference for **what each layer tests**: null hypothesis (H0), alternative (H1), statistic,
how the null distribution is built, which assumptions it makes and what the code violates today.

> **The enemy:** data-snooping / overfitting. If you try many things, something will look great by
> chance. This whole framework exists to answer, with error control, **"real edge or luck?"** from
> complementary angles.

---

## 0. Two orthogonal questions (read this first)

There are **two** distinct questions, and a good design treats them as **separate modules that
compose**, not as a single thing:

| | Question | Family / unit | Right tool |
|---|---|---|---|
| **Axis A — comparison across strategies** | "Of my M candidates (selected from many), which ones have a real edge?" | the **M candidates**, 1 edge p-value each | **multiple-testing** correction (FWER / FDR) |
| **Axis B — temporal consistency** | "For ONE strategy, is its edge stable over time, or does one lucky period carry it?" | the **K OOS periods** of that strategy | **aggregation / stability** (bootstrap of the mean, sign test, variance across periods) |

**Why it is not the same operation:** Axis A corrects a family of (ideally) independent hypotheses —
one per strategy. Axis B aggregates **correlated** results (the K periods of a single strategy share
data through warm-up and serial dependence). Applying a multiple-testing correction (FDR) "across the
K periods" is a **category error**: it treats periods as if they were independent strategies, and
answers "in how many individual periods it was significant", which is not the same as "it is
consistent".

**The correct composition is hierarchical, in two stages (and fully modular):**

```
Stage 1 (Axis B, per strategy):    K OOS periods ──robust aggregation──▶ 1 edge p-value per strategy
Stage 2 (Axis A, across strategies): M p-values ──multiple correction (FWER/FDR)──▶ which ones survive
```

Each stage is a reusable module: Stage 1 collapses the temporal dimension with a test that tolerates
dependence (block-bootstrap / sign test); Stage 2 corrects multiplicity across candidates with a
procedure that tolerates correlation (Romano-Wolf / Westfall-Young / Benjamini-Hochberg). **It is
general enough:** the same machinery serves 1 strategy × K periods, M strategies × 1 period, or
M × K. What is missing today is NOT the generality of the algorithms (they exist and are decoupled in
`src/simulation/`) but the **orchestration wiring** that assembles the two stages and exposes the
"candidate" axis (today the pipeline corrects periods of a single strategy).

---

## 1. Foundation — the permutation test (a single test)

Almost every layer rests on this.

- **Idea:** build the null distribution **empirically**, by destroying the structure the strategy
  claims to exploit, and check whether the observed value is extreme against that chance.
- **H0:** the strategy has no edge; its performance is indistinguishable from what chance produces
  after breaking the relevant structure.
- **H1:** the observed performance exceeds that null.
- **Statistic T:** the metric (Sharpe, ROMAD, total return).
- **Null:** permute (bars or trades) B times, recompute T → `{T*_1,…,T*_B}`.
  `p = (#{T*_b ≥ T_obs} + 1) / (B + 1)` (Phipson-Smyth correction: the +1 avoids p=0 and keeps validity).
- **Assumptions:**
  1. **Exchangeability under H0:** the permuted series is statistically equivalent to the real one *if
     H0 is true*. If there is serial structure that the strategy does not use but that moves the
     metric, bar permutation breaks it and **biases** the p-value (this is why `preserve_trend`
     exists, with block permutation).
  2. **Same computation** of T on real and permuted data (same optimization, same costs).
  3. **Resolution:** `p ≥ 1/(B+1)`; with B=1000 you cannot detect p<~0.001.

**Permuting BARS vs TRADES — different nulls:**
- Bars → breaks the market's temporal structure. H0: "the edge depends on real temporal patterns".
- Trades → keeps the set of returns, shuffles the **order**. H0: "performance is independent of the
  realized sequence" → tests *path-dependency*.

### 1.1 Execution contract (Contract A) — precondition of EVERYTHING above (P1, 2026-08-18)

The whole framework above implicitly assumes that "what was observed" (`T_obs`) was computed with a
CAUSAL execution rule: a signal decided with information up to bar `t` is only executed —and only
pays costs— from `t+1`. Until this fix the engine (`Backtester._matrix_backtest_core`) multiplied the
position decided at bar `t` by the return of that SAME bar `t` — that is, it credited the return of
the bar that motivated the signal (1-bar lookahead, register item 10). This is not a problem of one
layer: since ALL layers build their null by recomputing `T` on permuted/re-optimized data with the same
engine, the distortion propagated across the board and was INVISIBLE to the permutation test itself
(real and null shared the same bias, so the p-value did not detect it — hence the guard is a CONTRACT
test, not a calibration test).

**Fix applied (D1):** the shift is applied exactly ONCE, in the engine
(`_matrix_backtest_core`, after `events_to_positions` and before the cost computation), covering both
modes of `signals_are_events`. Guard: `tests/unit/test_execution_contract.py` (EC3) — asserts the
observable CONTRACT (`total_return` through the public API), not the internal mechanism.

**Practical consequence — reproducibility break (see R4 in `FACTORY_RISKS.md`):** any magnitude (not
mechanism) concluded before this fix must be re-evaluated. Momentum strategies —which by design enter
on the breakout bar— lose the most: before, they collected part of the move that motivated them to
enter. `tests/calibration/baselines/{B0,B1}.json` (`compare_baselines`) documents the isolated and
attributable cost of this correction, measured on Layers 2-4.

### 1.2 The permuted unit is the whole bar record: non-OHLC columns (2026-10-10)

A bar permutation is exact only if the data law is invariant under the permutation applied. A bar's
volume is jointly distributed with that bar's range and close move, so the unit that may be permuted
is the whole bar record, not its four prices.

- **What the engine does.** `MonteCarloEngine._apply_permutation_batch` builds every replicate bar
  for every path (single-asset Layers 2 and 4, panel Layers 2 and 4 under `TIME_ALIGNED_JOINT` and
  `INDEPENDENT_PER_ASSET`, CPU and GPU). High, Low and Close travel as offsets to the bar's Open
  under the intrabar index; the gap comes from a second, independent index (DG10). Every non-OHLC
  column of the frame (`Volume`, a precomputed feature, a flag) now travels under the **intrabar**
  index too, so a replicate row is one observed bar's record with a new Open. The datetime index
  stays in calendar order and bars up to the permutation start keep every column. Under
  `TIME_ALIGNED_JOINT` the one shared index moves every asset's columns, so cross-asset volume
  co-movement on a date is kept. OHLC values are bit-identical to before.
- **What it replaced.** The columns used to stay in calendar order, detached from their bars. For a
  rule combining a price condition with a volume condition the conjunction was then rarer in a
  replicate than in the observed series, the null was too narrow and the test over-rejected:
  41/200 rejections at α = 0.05 on no-edge synthetic histories with coupled volume
  (Clopper-Pearson 0.001: 0.121-0.312), against 10/200 (0.014-0.122) once the columns travel
  (`tests/unit/test_permutation_volume_size.py`). No strategy in the repository read a non-OHLC
  column, so no recorded verdict changes. Cache token `gap_permutation` v2 → v3.
- **What a strategy must do.** Carrying a column keeps each bar's own value, not the column's serial
  structure (assumption 1 above). A statistic of several bars' values, such as volume over its
  trailing 20-bar mean, must be computed once on the observed frame before it enters the pipeline
  and read as a column; recomputed inside the strategy it mixes unrelated volume regimes on a
  replicate and fires at a different rate (on the development set: 65 entries against 42 observed,
  and 43 when the precomputed ratio travels). The precomputed column keeps its marginal distribution
  exactly. The framework cannot detect a strategy that recomputes it. `preserve_trend` (block
  permutation) keeps the persistence only inside a block. A precomputed column must itself be
  causal (trailing values only, no full-sample normalisation): the causality guards of Layer 3
  compare signals across data slices and cannot see a lookahead already baked into a column.
- **Calendar features** (weekday, expiry day) belong to the date, not the bar: derive them from the
  frame's index inside the strategy. Stored as a column they would travel with the bar.

---

## 2. The pipeline layers

| Layer | Type | H0 | H1 | Statistic / null construction | Key assumptions | Status in the code |
|---|---|---|---|---|---|---|
| **1. Optimization (IS)** | Selection, not a test | — | — | Optimizes params in-sample and picks the best by metric. `compute_adaptive_min_trades` filter (`optimization.py:34`). | Enough trades per set; the metric is estimable | ✅ Default metric: class=Sharpe, TesterCore=ROMAD |
| **2. In-sample permutation (training MCPT)** | Permutation test | The IS optimization peak is reachable on data with destroyed temporal structure (= the optimizer "found" noise) | The real IS peak exceeds what the optimizer extracts from noise | Permutes IS bars (optionally by blocks with `preserve_trend`), **re-optimizes** on each permutation, builds the null of the best IS metric. `p=(#≥+1)/(n+1)` | Bar exchangeability under H0; same optimization on every permutation | ✅ Correct (Masters/neurotrader method). `permutation_layer.py` |
| **3. Walk-forward** | Temporal aggregation (Axis B) | Mean OOS performance ≤ 0 across periods | Mean OOS > 0 | Windows (expanding/rolling), re-optimizes per window, evaluates OOS. `ttest_1samp(valid_performances, 0)` (`walk_forward_layer.py:268`) + `levene` stability test | **Normality** of the per-period means (✗ with heavy tails, small n); **independence** across periods (✗ warm-up overlaps) | ⚠️ Fragile parametric t-test |
| **4. Walk-forward permutation (OOS)** | Permutation test + correction | With **fixed** params, OOS performance is indistinguishable from those params on permuted OOS bars | The real OOS exceeds the permuted null | Per OOS window: permutes OOS bars, applies best params (no re-optimization), builds a null per period; combines the per-period p-values with **FDR-BH** (`wf_permutation_layer.py:338`) | OOS exchangeability; **the correction is applied over PERIODS, not strategies** (mismatch, see §3) | ⚠️ FDR-BH only; RW/WY fall back to FDR (`:55-60`) |
| **5. Position sizing** | Estimation, not a test | — | — | Anchored walk-forward (fixed start), accumulates trades, Vince's `optimal_f`; drawdown/ruin by Monte-Carlo simulation (permutes trades). PASS/FAIL from the per-period `sizing_benefit = sized - unsized` (mean > 0 and improvement rate > 0.5). Both sides are scored as SIMPLE returns with the same metric, horizon and drawdown routine: unsized from `exp(log_r) - 1`, sized from `compute_hpr(...) - 1`, Vince's linear `HPR = 1 + f·s/L` on simple inputs (`s = exp(log_r) - 1`, `L` = biggest simple loss of the accumulated trades) (ROMAD = compounded simple total return / simple-fraction drawdown). Sharpe is invariant to that linear scaling, so with `SHARPE_RATIO` the sizing benefit is 0 by construction and the verdict is meaningless; use ROMAD_CAR (default), ROMAD or TOTAL_RETURN. The optimal-f risk constraint is feasible when CAR (or MaxDD) <= `max_dd_threshold`, measured on the sized account's HPR equity path (`prod(1 + sum_k f_k s_k / L_k)`), never on `f * log_r`; SciPy passes it to SLSQP as an inequality, the GA as a penalty. Same in `TesterCore`. | Representative empirical trade distribution; f normalized by largest loss | 🔴 Bug C1: CPU max_dd inflated (`position_sizing.py:421`) |
| **6. Monkey test** | Nonparametric test | The strategy does not beat random signal timing on the same prices | The strategy is in the upper tail of the monkeys | N random strategies (LHS), run on the data; `percentile_rank` + `p=(#better+1)/(N+1)` | The random null represents "no signal selectivity" | ⚠️ Runs on the full dataset (not OOS) + signal biased to 60% hold |

---

## 3. Multiple testing — FWER vs FDR (the heart of B2)

**Problem.** With M candidates at α=0.05, under the global null you expect **α·M false positives**.
And since you pick the best one, you deliberately sample the tail of the noise. You need to control an
error at the **family** level. Family null: `H0_full = ∩ H0_i` ("none of the M is any good").

### 3.1 FWER — Family-Wise Error Rate
- **Definition:** `FWER = P(reject ≥1 true H0_i) ≤ α`. "Not a single false positive in the whole
  family". Strict bar.
- **Bonferroni** (each at α/M): always valid, but it **ignores dependence** → very conservative with
  correlated strategies.
- **Romano-Wolf (step-down)** — `src/simulation/romano_wolf.py`:
  1. Sort by descending statistic.
  2. Critical value of #1 = `(1−α)` quantile of the distribution of the **MAXIMUM** statistic over the M,
     under the **joint** null (by resampling). You reject if your maximum exceeds it.
  3. Remove the rejected one, recompute the maximum **over the remaining ones**, new (lower) critical
     value, continue. Step down until no rejection.
  - **Why it works:** the distribution of the *maximum* accounts for the "best of M"; resampling
    captures the correlation → much less conservative than Bonferroni while keeping FWER.
  - **Assumption:** *subset pivotality* — the joint null of any subset does not depend on the
    truth/falsity of the others. Holds in general for return statistics.
- **Westfall-Young (maxT)** — `westfall_young.py`: same idea, building the joint null by
  **resampling the data** and recomputing the maximum statistic.

### 3.2 FDR — False Discovery Rate (Benjamini-Hochberg)
- **Definition:** `FDR = E[V/R]` (V=false rejections, R=total rejections). Controls the expected
  **proportion** of false ones among those declared significant.
- **Procedure:** sort `p_(1)≤…≤p_(M)`; take the largest `k` with `p_(k) ≤ (k/M)·α`; reject up to `k`.
- **Assumption:** independence or **PRDS** (positive dependence). For arbitrary dependence,
  Benjamini-Yekutieli (pays a factor `log M`). Positively correlated strategies → BH is reasonable.
- **When:** much more power than FWER with large M; you tolerate a fraction of false ones → building a
  portfolio.

### 3.3 Decision rule
- **FWER** = final gate before shipping ONE strategy (a false positive = real money).
- **FDR** = screening of many candidates.

### 3.4 Available hypothesis families (already formalized in code, not wired)
`src/simulation/hypothesis_families.py` defines explicit H0/H1:
- `returns_vs_zero` — `H0_i: μ_i = 0` vs `H_i: μ_i ≠ 0`.
- `pairwise_comparisons` — `H0_ij: μ_i = μ_j`.
- `best_vs_rest` — `H0_i: μ_best ≤ μ_i` vs `H_i: μ_best > μ_i`.
- `significance_levels` — multi-threshold family.
Correction via `RomanoWolf` / `WestfallYoung` / `BenjaminiHochberg`. **All of this lives in
`StrategyValidator` (`multiple_testing.py`), NOT wired to the orchestrator.**

### 3.5 What the code violates today
- 🔴 The pipeline corrects **per period**, not per strategy → it answers the Axis B question with the
  Axis A tool. This is the central mismatch of this framework.
- 🔴 `RomanoWolfProcedure._estimate_power` (`romano_wolf.py:211-221`) measures the rejection rate
  **under the null** (= size/Type-I), not power (which is measured against the **alternative**).
- 🔴 `WestfallYoungProcedure` uses a **Gaussian copula over p-values** instead of resampling data →
  FWER not guaranteed.
- 🟠 RW needs the joint null matrix `(B×M)`, which the pipeline **never builds** → that is why it
  falls back to FDR.
- ⚠️ Monotonicity of the critical values is not enforced in RW (Romano-Wolf 2005, Remark 3.1).

---

## 4. Target design (modular, two stages)

```
                 ┌─────────────────────── per strategy ─────────────────────────┐
  K OOS periods  │  robust aggregation (block-bootstrap / sign test of the mean) │ ─▶ 1 edge p-value
                 └──────────────────────────────────────────────────────────────┘
                                            ×M strategies
                 ┌──────────────────── across strategies ───────────────────────┐
  M p-values     │  dependence-aware multiple correction (RW/WY for FWER;        │ ─▶ survivors
                 │  BH/BY for FDR), over the returns_vs_zero/best_vs_rest family │
                 └──────────────────────────────────────────────────────────────┘
```

- **Stage 1 (Axis B):** collapses time with a test that **tolerates serial dependence** (per-period
  performances are NOT independent — warm-up + autocorrelation). Block-bootstrap or sign test, not a
  t-test.
- **Stage 2 (Axis A):** corrects multiplicity across candidates with a **dependence-aware** procedure
  (variants of one idea are correlated) — RW/WY (FWER) or BH/BY (FDR).
- **Generality:** the same machinery covers 1×K, M×1 and M×K. The pieces (`hypothesis_families`,
  `romano_wolf`, `westfall_young`, `multiple_testing`, `bootstrap_engine`) are already **decoupled**;
  what is missing is the orchestrator that assembles the two stages and exposes the "candidate" axis.

---

## 5. Cheat-sheet of assumptions and traps

### 5.0 MEASURED levels per gate (P11, replaces the assumed levels)

Each row is an empirical level measured in `tests/calibration/` under the null generators N1-N6 (see
§5 below for their scope), never an assumed level. `B0` is the pre-fix engine (before P1/Contract A);
`B1` is the post-fix engine with otherwise identical configuration; "post-fix" in the Measured level
column is the final state after the phase that fixed the gate.

| Gate | B0 (pre-fix) | Measured level post-fix | Verdict |
|---|---|---|---|
| Layer 1 (optimization) | No formal PASS/FAIL gate | No formal gate — `deflated_sharpe`/`min_btl`/`participation_ratio` are report-only (D9/D5), they never gate | N/A |
| Layer 2 (in-sample permutation) | 0.0333 (5/150), CP[0.999] contains α | 0.0500 (10/200, P9 with mirrored search), CP contains α | Verdict.PASS — exact level at α (SC11: it moved TOWARD α) |
| Layer 3 (walk-forward, descriptive panel) | 0.19 (19/100) — **MISCALIBRATED** (~3.8× nominal) as a PASS/FAIL t-test | No level: P4b removed the consistency t-test; `ConsistencyPanel` does not emit PASS/FAIL (DG7) | N/A — descriptive by design |
| Layer 4 (pooled OOS, pooled verdict) | 0.19 (19/100) — **MISCALIBRATED** (~3.8× nominal) as the composite rule `significance_rate>0.5 AND mean_p<α` | 0.0450, CP[0.999]=(0.0113,0.1144) (P4b, FAST resolution B=99/n_sim=200, marked `calibration_deep` due to execution cost (310s > the 60s budget); the separate DEEP run B=999/n_sim=1420 confirmed both assertions qualitatively, without its own size/CP) vs B1 0.11 CP=(0.0332,0.2469) | Verdict.PASS — inside the CP that contains α |
| Layer 5 (position sizing) | No nominal level — feasibility threshold, not a null-hypothesis test | n-vs-4n stable (P6: `max_dd`, `car`, `ruin_risk` do not diverge between n and 4n simulations) | N/A — stability confirmed, there is no α to compare against |
| Monkey test (optional diagnostic) | The current null did not exist (segment re-placement, D4) | TOTAL_RETURN 0.0600 (12/200); ROMAD by default 0.0500 (10/200) (P5, N1) | Verdict.PASS on both criteria — never gates the deployment verdict |
| Multiple-testing family (Romano-Wolf/Westfall-Young) | No prior calibration study | FWER 0.0450 / 0.0500 / 0.0700 at ρ ∈ {0, 0.5, 0.9}; maxT power exceeds Bonferroni at ρ ≥ 0.5 (P7a, N6) | FWER controlled (upper bound); power recovered |

| Assumption | Where it applies | If violated |
|---|---|---|
| Exchangeability under H0 | permutation tests (Layers 2, 4, monkey) | biased p-value if there is serial structure not used by the strategy |
| Independence across periods | Layer 3 (t-test), per-period correction | anti-conservative (overestimates significance) |
| Normality of OOS means | Layer 3 t-test | invalid with small n + heavy tails → use bootstrap/sign |
| Independence / PRDS of p-values | FDR-BH | use Benjamini-Yekutieli if dependence is arbitrary |
| Subset pivotality | Romano-Wolf | FWER not guaranteed |
| Representative empirical distribution | Vince sizing (Layer 5) | tail risk poorly estimated; also bug C1 |

---


## 6. Portfolio (multi-asset scanner) — aggregate null, `TIME_ALIGNED_JOINT`

`portfolio-scanner-validation` generalizes §§1-5 from one series to a `T×N` panel (N assets, aligned
calendar). This section documents the aggregate null and **formally supersedes an earlier working
assumption** (that permuting each asset independently remained valid for a multi-asset scanner).

### 6.1 The right group is row-wise permutation, not independent per asset

The earlier assumption held that permuting each asset independently was still valid for a multi-asset
scanner. It was later shown to be **false**, and item 9 of the audit closed it: a permutation test is
exact only if the data law is invariant under the applied group. For a `T×N` panel with real
cross-sectional dependence (correlated equities), that invariance holds only if the **entire row** is
permuted (the same time index applied to the N columns at once) — never if each column draws its own
index.

`PermutationScheme.TIME_ALIGNED_JOINT` (default for every aggregate statistic,
`src/simulation/permutation_scheme.py`) implements exactly that: ONE single pair of index arrays
(`intrabar_indices`, `gap_indices`) per replicate, applied identically to the N assets. It preserves
the real cross-covariance of the null — assets that moved together in the observed data keep moving
together in every replicate —, which is what the correct composite null requires. The same shared
intrabar index also moves every asset's non-OHLC columns (§1.2).

`PermutationScheme.INDEPENDENT_PER_ASSET` still exists, but **only behind an explicit opt-in** with a
non-empty `independent_per_asset_justification`, copied verbatim into the result and the report next to
the warning "valid only under independence across assets"
(`src/visualization/generators/portfolio_validation_generator.py`). A scanner's triggers cluster in
time through common factors (sector, market); permuting each asset separately un-clusters that
structure into a diversified fantasy → it underestimates aggregate variance and synchronized drawdowns
→ **anti-conservative** bias for scale-dependent statistics (total return, drawdown). Sharpe is
first-order robust to decorrelation, which is why the decision is NOT validated empirically on Sharpe
(it would validate the wrong scheme) but by theory, with drawdown/total return as the failure
statistics.

### 6.2 SC12 — measured evidence (Slice 1, `tests/unit/test_panel_calibration_size.py`)

- **`TIME_ALIGNED_JOINT` — size.** At `rho=0.5, N=5` (`calibration_fast`), the empirical size of the
  pooled L4 verdict contains nominal α in the Clopper-Pearson interval. Blocking gate: no scheme runs
  on a real strategy without this measurement.
- **`INDEPENDENT_PER_ASSET` — fails on drawdown.** At `rho=0.9`, the rejection rate of the aggregate
  drawdown falls OUTSIDE the Clopper-Pearson interval, on the high side — anti-conservative, as the
  theory of §6.1 predicts.
- **`INDEPENDENT_PER_ASSET` — fails on aggregate total return (LOW-side finding, corrected after
  adversarial review round 1 of Slice 1).** A first version of this study discarded pooled total return
  as a failure statistic, reasoning that "per-asset total return is invariant under any bar
  permutation" — true for PER-ASSET buy-and-hold (it telescopes to `Close[-1]-Close[0]`, exact), but
  **false** for the non-linear `ALL_BARS` aggregate (`log1p(mean_i(expm1(r_i,t)))` summed over bars),
  which is a different statistic and is genuinely non-invariant in general (Jensen / volatility drag).
  Measured on the `N6PanelOHLCAdapter` (zero-gap construction): the anti-conservative failure appears
  on the **LOW** side (200/200 replicates rejected), not on the high side originally assumed — reported
  as measured, not forced into the expected direction. Caveat of this particular measurement: the
  adapter's zero-gap construction makes the same pooled statistic degenerate under
  `TIME_ALIGNED_JOINT` (it was not added there), though not under `INDEPENDENT_PER_ASSET`, where the
  failure does manifest.
- **DG21 (strategy-return statistic, real panel, Slice 3).** Measured separately on a panel of 4 assets
  / 250 bars with 30 `TIME_ALIGNED_JOINT` replicates: `std` of the pooled null ≈ 0.0222, ~10 orders of
  magnitude above the roundoff floor (1e-12) — clearly NOT degenerate
  (`tests/unit/test_wf_permutation_layer.py::TestDG21StatisticCalibration`). The pooled L4 verdict
  runs on a statistic with real information, unlike the zero-gap special case of §6.2 above.

### 6.3 Transition bar — the carry ported to the panel (Slice 3b, task 3.33), verified scope

`walk_forward_layer.py`'s Contract A (D1) forces bar 0 of any array reaching the backtest engine to be
flat (no position has been decided yet) — in the panel, that turned the own `oos_start` bar of EVERY
window into a deterministic zero, an engine artifact, not a real observation. Slice 3a **contained**
the problem by discarding that leading bar from every observed and null series before it reached any
pooled or resampled stream. Slice 3b **ported the full mechanism**: the position decided at the last
training/warm-up bar of each window (`oos_start - 1`) is now carried ("carry") into the own
`oos_start` bar, which records a REAL return instead of the zero forced by D1.
`transition_bar_excluded=False` in a run where the carry applies to every window; no bar is discarded
from the observed, null or pooled streams.

Scope verified empirically (6 seeds, `generate_portfolio_permutation_batch`): bar 0 of EVERY null
replicate stays as a fixed real anchor, identical to the observed `oos_start` bar — only bar 1 onward
varies by seed. The panel null loop permutes
`universe.slice_by_index(window.oos_start, window.oos_end)` and records
`concat(real prior_bars, permuted replicate)`. Therefore the return of the carried transition bar,
`log(close[oos_start]/close[oos_start-1])`, is REAL both on the observed side and in EVERY null
replicate, and the carried position comes from real warm-up bars, not permuted ones. That contribution
is an IDENTICAL ADDITIVE CONSTANT on the observed total and on every null total: it cannot alter the
rank-based pooled p-value (this explains why the re-measured end-to-end p-values stayed at 0.0385
(PASS, known-edge) / 0.6154 (FAIL, known-no-edge) relative to the containment era, with
`n_permutations=25` — the attainable grid is k/26). The validity and size of the test are unaffected
by the port.

What the port DOES deliver: the descriptive statistics of Layer 3 and the pooled stream of Layer 5
now include the real transition return instead of discarding it — one bar of real evidence per window
is no longer lost in those two layers. What the port does NOT yet deliver: single-asset DG5 parity,
where the permutation base sits at `oos_start - 1` and the transition bar itself IS permuted and
recorded. In the panel, the permutation base remains at `oos_start`, so the carried bar is never part
of the null sampling — it is shared data, not a resampled observation. Full DG5 parity for the panel
(moving the panel permutation base to `oos_start - 1`, re-measuring size and the end-to-end p-values)
is recorded as a pending follow-up
(`openspec/changes/archive/2026-09-20-portfolio-scanner-validation/tasks.md`, section "Slice 3b").

## 7. Portfolio — layers 1 and 2 and per-window selection (`portfolio-optimization-layers`)

Before this change the panel path had no Layer 1 or Layer 2: parameters arrived fixed and the
selection bias of the grid was never measured. This section documents the panel's grid optimizer, its
permutation re-search and the per-window selection rule. Layers 3-5 of §6 remain in force; only what
changes or is added is described here.

### 7.1 Panel Layer 1 — grid optimizer with pooled trade gate (DG22)

- Evaluates the full grid `P` on the `T×N` panel with a batch evaluator: one pass per asset (N calls
  to the core, never `P×N`), aggregating across assets with the single cross-sectional formula
  `log(1 + Σ_i w_i (exp(r_i) − 1))`. The value of each column is EQUAL, bit for bit, to that of
  `PanelObjective.evaluate(θ)` (exact-equality oracle, also verified at runtime).
- **Pooled minimum-trades gate (DG22).** The number of trades of a θ is the SUM of the per-asset
  trades, against the same single-asset 10 trades/year formula. A θ that does not reach the threshold
  is discarded (`-inf`); a θ that never trades is a legitimate trial, not an error. Only a θ whose code
  fails or is invalid raises `ParameterCombinationError`; it never enters as a column of zeros.
- Ties: the lowest grid index wins (a single rule, `best_index()`, shared by Layers 1, 2 and 3). If no
  column is admissible, the layer refuses (`PanelAdmissionRefusedError`).
- v1 objective: only `TOTAL_RETURN` (L1, L2 and L3 must search under the same objective, DG17).
- Panel Layer 1 is DESCRIPTIVE: it reports the best θ and diagnostics (DSR, N_eff, MBL over the
  portfolio's non-annualized per-bar series, with the selection warning when the objective is not
  Sharpe), with no verdict label and without acting as a gate.

### 7.2 Panel Layer 2 — re-search of the full grid per replicate (DG17 equivalent)

- Each replicate applies ONE single joint time-aligned draw (`TIME_ALIGNED_JOINT`, §6.1) shared by all
  assets AND by all grid columns, and re-searches the FULL grid `P`. The grid is never reduced on the
  null side. The replicate's statistic is the maximum over the admissible columns; the p-value is
  `resampling_p_value(L1.best_objective, null, GREATER)` unmodified, decision rule `p < α`. Any scheme
  other than `TIME_ALIGNED_JOINT` is rejected.
- **Accounting for the degenerate null and invalid replicates.** A replicate is invalid only when NO
  column remains admissible under the pooled gate (not when an isolated column falls out: that would
  make the null search differently from the observed Layer 1). Invalid replicates leave the
  denominator (DG2) and count toward attrition; more than 50% invalid → `NOT_VALIDATABLE`. The
  degenerate-null guard (`is_degenerate_null`) is shared with the single-asset path.
- **Optional Besag-Clifford** (`PermutationLayerConfig.sequential_stop_h`, default `None` = `R` fixed
  replicates, identical to before; rejected on the single-asset path). Replicates run in seed order
  and stop at the first `L` with `h` valid exceedances, reporting `p = h/L`; otherwise
  `p = (g+1)/(R+1)`. It is valid because the stateless seeds make the first `L` replicates independent
  of `R`. With an early stop, the zero-variance half of the degenerate guard is skipped (the stop
  itself proves the null did not collapse); the invalid-fraction half still applies.
- It changes the hashes: the global token `panel_l2_replicate_search` v1 causes a single cache miss
  also on single-asset configurations (see tokens in `design.md` §9 of the
  `portfolio-optimization-layers` change).

### 7.3 Layer 3 — the per-window θ̂_w rule, and Layers 4 and 5

- **Rule.** For each walk-forward window `w`, θ̂_w is selected by re-optimizing the full grid using
  ONLY that window's training bars, with the DG22 gate at the threshold of that span. A window without
  an admissible θ is left `admitted=False` and is excluded, symmetrically, from the pooled L3 stream,
  from the observed/null totals of L4 and from L5; zero admitted windows →
  `PanelAdmissionRefusedError`.
- **Compute reuse.** FIXED windows run cold. INCREMENTAL windows reuse a single per-asset position
  computation (the prefix), protected by a causal audit against a cold computation at the first
  boundary. The reuse rests on that single-boundary audit, exactly as the design specifies; a user
  strategy is not assumed to be causal.
- **Causality guard.** The 1-bar extension (the signal at `t` cannot change when bar `t+1` is added)
  is applied in every window, and so is the prefix audit; a violation raises
  `PanelCausalityViolationError` and rejects the run.
- **L4 and L5 read the per-window selections and NEVER Layer 1.** L4 instantiates the strategy per
  window from `_panel_window_selections`; L5 simulates on the positions decided per window. An
  integration test plants a fake Layer 1 result and verifies that L3, L4 and L5 are byte-for-byte
  identical with and without it.

### 7.4 Slice D finding — panel Layer 4 could not reject on log-space universes

The panel Layer 4 prior to this change converted every engine replicate to price space and pasted it
onto observed warm-up and prior bars that were in log space. At the splice, a level jump of roughly one
log unit remained: the null sat far above the observed statistic and the layer **could never reject**
on log-space universes. Fixed in this change (`60724df`): conversion happens only when the observed
market is in price space, as in the single-asset Layer 4 and the panel Layer 2; a test with a
buy-and-hold portfolio in both spaces pins it. **Any panel Layer 4 verdict issued before this change on
a log-space universe is suspect and must be re-run.** The single-asset path does not change
(byte-for-byte regression).

### 7.5 GPU execution and parity

- Only the NEW deterministic panel core (L1/L2) is dispatched to GPU, and only if
  `gpu_device_available()`. The four previous sites that draw randomness (walk-forward bootstrap, two
  `wf_permutation` replicates, `permutation_layer`) stay pinned to CPU (`use_gpu=False`): their GPU path
  uses `cp.random`, which would change the null on a GPU host and break the byte-for-byte regression.
  All of the panel's random drawing is numpy on the host.
- All accumulation is in **float64** (int8 positions on the device, converted when multiplying; the sum
  over `T` also in float64). L1 and L3 (argmax selection) always run on CPU.
- **CPU re-scoring of near-ties.** Any replicate maximum on the device within `1e-12` (relative) of the
  observed statistic is re-scored on CPU, so that the verdict does NOT depend on the host: a GPU host
  reports exactly the p-value of the CPU host.
- **Parity measured against a 1e-12 contract.** Design-scale core (26 assets × 1500 bars × 100
  combinations): maximum relative deviation 1.9e-15; across three Layer 2 runs: ≤ 4.2e-17, with
  identical p-values. The re-scoring guarantee rests on that measured bound; the parity tests are
  skipped on hosts without a GPU. Time gain: the core alone goes from 0.330 s to 0.027 s, but end to
  end there is no gain at this scale (signal generation in pandas dominates); Besag-Clifford does save
  (≈ 9× on the fixture).

### 7.6 Calibration evidence

All on signal-free N6 panels, Clopper-Pearson intervals at level 0.001, `CALIBRATION_FAST` (200
histories, B = 99, α = 0.05). It only detects a size inflation of about 2×: the intervals do not
exclude a modest conservative or liberal bias.

| Study | ρ | Rejections | Size | Clopper-Pearson |
|---|---|---|---|---|
| C.15 (interim), L1→L2, 5 assets × 60 bars, P = 36 | 0.0 | 11/200 | 0.0550 | (0.0163, 0.1285) |
| C.15 | 0.5 | 9/200 | 0.0450 | (0.0113, 0.1144) |
| C.15 | 0.9 | 8/200 | 0.0400 | (0.0090, 0.1072) |
| D.30 (final), L1→L4 per window, 5 × 240 bars, 3 windows, P = 36: L2 | 0.0 | 10/200 | 0.0500 | (0.0137, 0.1215) |
| D.30: L4 | 0.0 | 12/200 | 0.0600 | (0.0190, 0.1354) |
| D.30: L2 | 0.5 | 3/200 | 0.0150 | (0.0008, 0.0678) |
| D.30: L4 | 0.5 | 10/200 | 0.0500 | (0.0137, 0.1215) |
| D.30: L2 | 0.9 | 5/200 | 0.0250 | (0.0032, 0.0844) |
| D.30: L4 | 0.9 | 15/200 | 0.0750 | (0.0276, 0.1555) |

- α = 0.05 lies inside every interval. L2 at ρ = 0.5 and 0.9 sits below nominal (0.015, 0.025): that
  is the safe side, but exact nominal size was not demonstrated.
- 0 `NOT_VALIDATABLE`, minimum `n_valid` 99/99 and all 3 windows admitted in every history.
- **Power (D.32, reported only, no target).** Common-factor panel with AR(1) momentum (ρ = 0.5,
  φ = 0.3): L2 47/200 = 0.2350 (0.1453, 0.3451); L4 48/200 = 0.2400 (0.1494, 0.3506). Modest power
  because of the weak edge (φ = 0.3 over 240 bars).
- **Besag-Clifford** (primitive only, 20,000 exchangeable null trials, R = 99, h = 5): rejection rate
  0.0494 at α = 0.05 (0.0097 / 0.0998 / 0.252 / 0.5003 at α = 0.01 / 0.1 / 0.25 / 0.5); 95% of trials
  stop early, with mean L 19.5. It is not exercised in the panel calibration study.
- Open limit: small panel (5 assets, 3 windows); behavior at larger N or more windows is not measured.

---

## References
- Masters, T. *Testing and Tuning Market Trading Systems* (training permutation / MCPT).
- Romano, J. & Wolf, M. (2005) *Stepwise Multiple Testing as Formalized Data Snooping*.
- Westfall, P. & Young, S. (1993) *Resampling-Based Multiple Testing*.
- Benjamini, Y. & Hochberg, Y. (1995); Benjamini & Yekutieli (2001).
- White, H. (2000) *A Reality Check for Data Snooping*.
- Bailey, D. & López de Prado, M. — Probability of Backtest Overfitting (PBO/CSCV).
- Vince, R. *The Mathematics of Money Management* (optimal-f / leverage space).
- Politis, D. & Romano, J. — stationary bootstrap.
