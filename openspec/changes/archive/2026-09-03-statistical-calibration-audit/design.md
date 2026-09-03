# Design: Statistical calibration harness + repair of the audited defect registry

> Scope note: the standard 800-word design budget does not fit a 12-phase change with 20 defect
> repairs. Content is compressed into tables; prose is reserved for decisions that need an argument.

## Technical Approach

Three structural ideas carry the whole change.

1. **One enforcement point per invariant.** Every defect in the registry is a *duplicated
   convention that drifted*: the p-value formula copied at 5 sites, the cost formula copied into
   `walk_forward_layer.py`, three simultaneous return-series conventions, two null generators
   selected by problem size. Each repair collapses its family onto a single producer.
2. **Primitive here, adoption there.** A phase creates its primitive in the file it exclusively
   owns; consumers adopt it later, each inside its own owned file, in its own wave. This is what
   makes the conflict-free partition (implementation condition 1) survivable — no phase ever needs
   to reach into another phase's file to finish its job.
3. **Ground truth outside the implementation.** Assertions compare against closed-form values
   (binomial, geometric survival, Clopper-Pearson coverage), never against a recorded output of the
   code under test. `tests/calibration/` consumes `src/simulation/calibration/` as a library.

## Two corrections to the proposal's plan

**C1 — Wave 4 violates the exclusive-ownership rule.** P4a and P4b both own
`wf_permutation_layer.py` in wave 4. Split wave 4 into **4.1 = {P4a, P5, P7a}** and
**4.2 = {P4b}**. They are sequential by dependency anyway: P4b's pooled re-posing consumes the
replicate mechanics P4a builds. Cost: one extra wave boundary. Alternative rejected: merging P4a+P4b
into one PR blows the 400-line budget on the single most reviewer-sensitive change of the set.

**C2 — P1 must also touch `walk_forward_layer.py`.** Lines 407-430 re-implement
`_matrix_backtest_core`'s net-bar-return formula by hand (`pos_arr * lr_arr - _cost_arr`). If P1
shifts positions in the engine and leaves this copy alone, the pooled OOS bar series silently
diverges from the trade returns for three waves. P1 deletes the copy and calls a new engine
accessor. This is legal — the ownership rule is per-wave and P1 is alone in wave 1 — but it must be
explicit in the tasks plan so P4b (wave 4.2) does not assume the old block is still there.

## Architecture Decisions

| # | Decision | Alternatives rejected | Rationale |
|---|---|---|---|
| D1 | Execution shift lands in `_matrix_backtest_core`, immediately after the optional `events_to_positions` call and **before** the transition/cost computation | Shift inside `events_to_positions`; shift in each strategy; shift `log_returns` by −1 | `run_backtest(..., signals_are_events=False)` bypasses `events_to_positions` entirely (L3 and L4 both call it that way with `resolve_positions` output). Only the core sees *both* paths. Computing costs from the shifted matrix keeps the fee on the bar where the position actually changes |
| D2 | New public `Backtester.net_bar_returns(strategy_idx) -> np.ndarray` reading `_matrix_cache`; `walk_forward_layer.py` consumes it instead of recomputing | Leave the duplicate and shift it too | A second copy is a second place to drift. In P2 this accessor becomes the `ALL_BARS` producer, so the fix is also the foundation for item 20 |
| D3 | Cache token bump via a registration registry (`src/core/cache/algo_registry.py`), not a per-phase edit of `fingerprint.py` | One version constant per phase inside `fingerprint.py`; a shared version table module | Wave 3 has P3 and P6 both invalidating cached statistics; both editing `fingerprint.py` breaks condition 1. Each phase registers from a file it already owns. A missing registration changes the token, so the only failure mode is an extra cache **miss**, never a stale **hit** |
| D4 | *(revised 2026-08-24, superseding the 2026-08-21 block formulation)* Monkey placement null = **exposure-segment re-placement**. The exchangeable unit is a maximal run of NON-ZERO positions carried **verbatim, internal reversals included** — a segment `(+1,+1,-1)` is ONE unit holding two trades and one 2-cost junction. Gaps BETWEEN segments are flat runs, hence `>= 1` by definition; leading and trailing flats are pooled into an `end_budget` split uniformly at random between the two ends of each replicate; the interior-gap multiset is permuted among interior slots only and the segment order permuted independently. The last decided bar is forced flat for EVERY column including the observed (Contract A discards it anyway) and one further trailing bar is RESERVED flat, so the held series always ends flat. A production **round-trip guard** re-extracts every generated column and raises unless it reproduces the observed segment multiset, interior-gap multiset, `n_trades`, duration multiset, long/short bar mix, time in market and transition-cost count — no silent repair. H0: *the timing of exposure has no selectivity, conditional on the full structure of the operative including reversals*. The sampler draws from `n_seg! * (n_seg-1)! * (end_budget+1)` ASSIGNMENTS, which OVER-count layouts when the segment or gap multisets repeat; the Phipson-Smyth argument therefore runs on `m_t` = the DISTINCT-layout lower bound, the same product with the multiplicity factorials divided out (`n_seg!/∏(segment multiplicities)! · (n_seg-1)!/∏(gap multiplicities)! · (end_budget+1)`). Both numbers are reported on the result. Circular rotation is demoted to an optional variant and is NOT structure-preserving | **Circular rotation as the default (superseded 2026-08-21)**; the "escalate when distinct rotations < B" ladder (superseded — no longer needed); random signal generation (status quo); Davey-style generators (book pp.109-113, Appendix A) that match only *mean* duration via `uniform[0, 2·holdbars]` plus hand-tuned entry odds | The test answers **"is there edge in general"**, so the null must keep what the strategy actually did — n_trades, the full empirical duration multiset, long/short mix, time-in-market — and randomize only order and placement. Entry/exit *timing attribution* is M6's question, not this test's; keep this one simple. Exposure-segment re-placement's permutation space is astronomically large, so the Phipson-Smyth gap (`≤ 1/(m_t+1)`, computed from the DISTINCT-layout lower bound) vanishes and the leading-term `(b+1)/(m+1)` p-value is exact in float64 — which is precisely what rotation could not offer (`m_t+1 = T` ⇒ gap ≤ 0.5/T, `p_min` overstated ~12× at T=250, T45 evidence). The granularity-escalation ladder therefore disappears; `NOT_VALIDATABLE` survives only for degenerate inputs (fewer than 2 exposure segments — the permutation group is then too small for a meaningful null: a lone segment can still slide over the end budget in `end_budget+1` ways, but there is no order to permute and no interior gap to move). Davey's recipe is rejected for matching only the mean duration while adding tuned knobs and confounders. Escalation to "smart" event-distribution nulls (clustering / burstiness) is recorded as a possible future step, explicitly **not** in scope. **Supersession (2026-08-24, dual-judge review of PR #12):** the block formulation was BLOCKING-defective. Zero-length gaps (a leading or trailing gap of 0, and every direct reversal) were permuted as ordinary gap-multiset members, so a 0-gap landing between two same-direction blocks MERGED them — an always-in-market long/short run reported ~7 trades instead of 12, destroying `n_trades` and the duration multiset the null exists to preserve. Even without a merge the in-market transition cost varied across replicates (entry 1c inside the mask, exit 1c outside, reversal 2c inside, same-direction 0-gap 0c), so replicates were not exchangeable with the observed column and the p-value was not exact — conservative for long-only runs, ANTI-conservative for reversal-heavy ones. Making the SEGMENT the unit kills both by construction: interior gaps cannot be 0, and every cost travels with its unit. Rejected alternatives: (A) rejection/repair sampling — does not fix the cost asymmetry and breaks the uniformity of the group action; (C) declaring the class NOT_VALIDATABLE — excludes every stop-and-reverse strategy. Cost: the group shrinks by a factor `n_seg·(n_seg+1)/(end_budget+1)` versus `n! * (n+1)!`, so the T45 claim that the Phipson-Smyth gap sits below one float64 ulp of a p=0.01 verdict now crosses over at **13** segments rather than 12 (measured on fixtures whose segment durations and gap lengths are all distinct, so the distinct-layout count equals the assignment count); on the 12-segment reference profile the DISTINCT-layout bound is 7.63e12 against 4.40e17 assignments, giving a gap of 1.3e-13 — ~11 orders of magnitude below the resampling standard error `sqrt(p(1-p)/B)` = 2.2e-2 at B=99, so no correction term is reported either way. **Correction (2026-08-25, round-2 judgment):** the first draft recorded the shrink factor as `n_seg/(end_budget+1)` and drove the reportability argument from the ASSIGNMENT count, which bounds the gap from BELOW — the unsafe direction. `MetricType.ROMAD_CAR` is also REJECTED as a monkey criterion until F7-c lands: `calculate_performance_metrics` does not forward `use_permutations` to its branch, so it re-enters the unseeded Vince Monte Carlo (~9.6k paths per scored column) and is neither reproducible nor affordable |
| D5 | *(revised 2026-08-21)* `N_eff` = **participation ratio** of the grid correlation matrix, computed as `N_eff = N² / ‖R‖_F²` (Frobenius identity `Σλ = tr(R) = N`, `Σλ² = ‖R‖_F²` — no eigendecomposition); the `min(N, T)` cap is replaced by the **asserted invariant** `N_eff ≤ rank(R) ≤ T−1`; average pairwise correlation reported alongside as a diagnostic. Validation = closed-form fixture battery + one-off `scikit-dimension` cross-check | Average pairwise `N/(1+(N−1)ρ̄)` as the estimator; **the `(Σλ)²/Σλ²` eigendecomposition form and the `min(N,T)` clamp (both superseded 2026-08-21)**; the Roy–Vetterli Shannon "effective rank" (a *different* quantity); adopting the 2025 López de Prado–Lipton–Zoonekynd effective-trials estimator (Shannon effective rank + clustering) — recorded, not adopted; `scikit-dimension` as a repo dependency | A parameter grid is *banded*: adjacent cells nearly collinear, distant cells nearly independent. `ρ̄` is dominated by the many near-zero distant pairs, so the equicorrelation formula over-states `N_eff` and under-deflates exactly where deflation matters. **Naming**: the quantity is the *participation ratio*; Roy–Vetterli "effective rank" is the Shannon-entropy form and is not what we compute — earlier prose mislabelled it. The Frobenius form is O(N²), needs no convergence, and agrees with `eigvalsh` to 1e-15 relative. By Cauchy–Schwarz `N_eff ≤ rank(R) ≤ T−1`, so the old `min(N,T)` clamp can never bind (verified on 300 matrices): a clamp there would only hide a bug, hence an assert. `skdim.id.lPCA(ver="participation_ratio")` is formula-identical and is used once, in a scratch venv, to freeze a cross-check — never as a runtime dependency |
| D6 | Shared-index null generator is **chunked-vectorized** (chunks of ~256 replicates), single code path for all problem sizes | Keep the `n_strategies × n_bootstrap > 5000` branch; fully vectorize in one array | The dual path is defect 15.1 — the same analysis changes meaning with the number of strategies. Full vectorization needs `B × n × S` floats (terabytes at realistic sizes). Chunking keeps memory bounded and still removes the per-replicate scipy loop, so the unified path is *faster* than today's small-problem path |
| D7 | `p_ii` for the sojourn null comes from the HMM transition-matrix diagonal; MLE from observed durations only as a recorded fallback | Always fit `p_ii` to the observed durations | The test asks "is this regime unusually long **for this model**". The transition matrix is the model's own statement about persistence, estimated from the full state path. Fitting `p_ii` to the same durations that produced the observed maximum is circular and anti-conservative — recorded in `PIISource` when unavoidable |
| D8 | RW `power_estimate` becomes `Optional[float] = None`; power is produced by a calibration study against injected alternatives, not by the library from null draws | Keep an in-library power estimate | Today's number is the size wearing a power label. Power is a property of a design (effect size, ρ, k), not of a single procedure call. It belongs in `tests/calibration/`, following Clarke-Romano-Wolf §4.1 |
| D9 | *(added 2026-08-21)* PSR / DSR / MinBTL use the **Bailey & López de Prado 2014** closed forms (see below); one shared primitive `expected_max_std_normal(N)` with **two consumers** — DSR (`SR0 = √V[SR̂]·E_N`) and MinBTL (`(E_N/SR_target)²`) — guarding `N ≤ 1`; SR non-annualized with `V[SR̂]` in the same per-period units; **raw (Pearson)** kurtosis; the variance term is designed **pluggable**; `SR_target` is an explicit MinBTL parameter (default 1.0); MinBTL remains a WARNING, never a gate. Oracle strategy = **O2** | The 2025 López de Prado–Lipton–Zoonekynd variant (variance at `SR0`, `/T`, `× Var(max_K)`, AR(1) ρ) — **tracked, not adopted**; O1 (closed-form fixtures only); O3 (a second convention witness: `ffn` master / `pypbo`); `quantstats`, `quantstats-lumi`, `vectorbt` as oracles; `ml4t-diagnostic`'s `deflated_sharpe_ratio*` entry points | M1 specifies 2014. The contested part is the 2014 *assembly* (max of N SRs against `E[max]` while using a single-SR variance evaluated at `SR̂`), not its ingredients — the delta-method variance and the Gumbel `E[max]` are textbook. 2025 makes the assembly consistent and is *less* conservative, so the variance term is built pluggable and 2025 can be adopted later without re-architecture. **O2** = closed-form fixtures (paper worked example `SR0 = 0.1132`, `DSR = 0.9004`; `0.9505` at N=46; `0.9505` normal at N=88; the 5-row MinBTL table) **plus** one-off seeded fixtures generated in a scratch venv from `ml4t-diagnostic` 0.1.2 `probabilistic_sharpe_ratio` (explicit moments, `benchmark_sharpe = SR0`, pinned away from its `vc ≤ 0 → 0.01` clamp) and `compute_expected_max_sharpe` — never a repo dependency, and **never** its `deflated_sharpe_ratio*`, which implement the 2025 variant (paper example 0.9992 vs 0.9004). The three packages are disqualified: all feed **excess** kurtosis into a formula requiring **raw** (bias ~1e-4 daily, ~1e-2 quarterly, NaN at per-period SR ≥ 2) |
| D10 | *(added 2026-08-21)* P7b oracle plan: the stepdown **kernel** RED asserts an **exact (0-tolerance)** match to frozen `pyfixest` 0.60.0 `(t_stats, boot_t_stats, p_adj)` triplets; the **null** (the P7a seam) is validated by N6 calibration (FWER ≤ α **and** power > Bonferroni at ρ = 0.9) plus a unit test that the **same row index** is applied to every column; one-sided alternatives are validated against a hand transcription of RW **Algorithm 4.1**; WY **minP** is out of scope | A monotone/range-only RED (too weak); an R `multtest::mt.maxT` run; validating the minP branch; using `pyfixest` for one-sided alternatives | The RW oracle covers the kernel **exactly** — ordering → successive max → `>=` count → `+1/(B+1)` → `cummax` → unsort is literally the same function — and is **silent** about null generation, Eq-5 centering, studentization, subset pivotality and NaN discipline. Kernel and null therefore get different instruments; the statistical risk lives in the null. Fixture case design (regenerate one-off in a scratch venv, never a dependency): gaussian S ∈ {5,10} × B ∈ {99,999}; correlated null + injected H1 on the same grid; tied observed `(2, 2, 2, 0.5, −2)` with discrete boot stats; all-negative observed. `pyfixest` is `|t|` two-sided only, hence the hand transcription for one-sided (signed max). No multtest run: it is **double** precision (`-DUSEDOUBLE`, EPSILON ≈ 2.7e-14 — the float32 claim is refuted) and its `count/B_mt` with the identity permutation inside is arithmetically our `(c+1)/(B+1)` with `B_mt = B+1` — a relabeling, not a different estimator. minP has no faithful native-Python oracle (R `multtest::mt.minP` is the only one) and studentized maxT suffices. `critical_values` stay `np.nan` when untested; every count routes through `resampling_p_value` for the `+1/(B+1)` convention |

## Weak-spots session supersessions (2026-08-21)

A dedicated decision session re-examined the five statistical implementations with real error potential.
Its verdicts revised **D4** and **D5**, added **D9** and **D10**, and set the P6 position-sizing follow-up
(below). Where a verdict contradicts earlier design text the verdict wins; the superseded wording is named
in the *Alternatives rejected* column rather than deleted. Authoritative record: the Outcomes section
(Topics 1-5) and follow-up table F1-F8 of `weak-spots-review-plan.md`, with numbers and derivations in
`weak-spots-evidence/{T1,T2,T3,T45}_EVIDENCE.md`.

**Ratified closed forms (D9)** — Bailey & López de Prado 2014 / the *Pseudo-Mathematics* preprint:

```
PSR(SR*) = Φ[ (SR̂ − SR*)·√(T−1) / √(1 − γ3·SR̂ + ((γ4−1)/4)·SR̂²) ]
E_N      = (1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)),   γ = 0.5772156649…   [Prop 2.1, Eq 2.4]
SR0      = √V[SR̂] · E_N                                                   [DSR 2014, Eq 1/2]
DSR      = PSR(SR0)
MinBTL(N, SR_target) = (E_N / SR_target)²  years   <   2·ln N / SR_target²  [Thm 3.1, Eq 3.2]
```

`SR̂` non-annualized (per-period mean/std, ddof=1); `γ4` is **raw** (Pearson) kurtosis, normal = 3;
`V[SR̂]` in the same per-period units. `E_N` is `SR0` at `V = 1`, which is why one primitive serves both
consumers. `docs/STATISTICAL_AUDIT_REVIEW.md:35` records the denominator **unsquared** (0.40–0.68× the
estimate — not even a bound); corrected by follow-up F1.

**`N_eff` fixture battery (D5)** — identity ⇒ `N`; all-ones ⇒ `1`; k-fold duplicated columns built on a
**QR-orthogonalised** base ⇒ `m` (raw data duplicates undershoot by O(1/√T)); equicorrelation
`N² / ((1+(N−1)ρ)² + (N−1)(1−ρ)²)`; AR(1) Toeplitz with exact `‖R‖_F² = N + 2·Σ_{k=1}^{N−1}(N−k)·ρ^{2k}`;
noise-perturbed rank-m continuity; `N > T` singular (finite, ≤ T−1). Tolerances: **abs 1e-9** against
closed forms, **rel 1e-12** eigen-vs-Frobenius. Plus the one-off frozen `skdim` cross-check (D5).

## Calibration harness architecture (P0)

```
src/simulation/calibration/
├── null_generators.py   NullGenerator ABC + N1..N6; generate(n_obs, n_series, seed) -> NullSample
├── assertions.py        clopper_pearson_interval, assert_size_contains_alpha,
│                        anderson_darling_uniformity, assert_stable_n_vs_4n
├── granularity.py       distinct criterion values in B replicates (item 2 sub-question; measured
│                        everywhere, but no longer a D4 escalation trigger since 2026-08-21)
├── tiers.py             CalibrationTier enum + frozen tier configs
├── report_types.py      SizeStudyResult, PowerStudyResult, UniformityResult,
│                        GranularityResult, StabilityResult, CalibrationReport
└── baselines.py         BaselineArtifact, save/load (JSON), compare_baselines -> BaselineDelta

tests/calibration/
├── conftest.py                       marker wiring
├── baselines/{B0,B1}.json            committed artifacts
└── test_p{N}_*.py                    one study module per phase
```

All report objects are frozen dataclasses (no dicts, no `typing.Any`); every study carries its
`seed`, `n_sim`, `tier` and Monte-Carlo standard error so a number is never readable without its
precision.

**Tiers.** `calibration_fast`: B=99 (exactly level 0.05 by Phipson-Smyth, since `α(m+1)` is an
integer), n_sim≈200, detects ~2× size inflation, CI budget < 60s. `calibration_deep`: B=999,
n_sim≥1420, detects ~1.3×. Both are pytest markers registered in `pytest.ini` alongside the existing
`fast`/`slow`/`integration` set; `calibration_deep` is deselected by default.

**Assertion form.** `assert_size_contains_alpha(n_reject, n_sim, alpha, level=0.001)` — the claim is
"α lies inside the Clopper-Pearson interval of the observed rejection count", never
`|p̂ − α| < tol`. At level 0.001 a ~30-assertion suite carries ~3% whole-suite false-failure.

**Baselines.** `BaselineArtifact` records, per gate: verdict, p-value, measured level, seed, tier,
git SHA, engine contract id (`contract_a_v1` / `pre_contract`). B0 is written in P0 against the
shipped engine; B1 is written in P1 against the causal engine with an otherwise identical config.
`compare_baselines(B0, B1)` emits the isolated cost of the lookahead. Every later phase compares
against B1, never B0.

## Interfaces / Contracts

```python
# src/simulation/resampling.py — P2, adopted by ≥5 call sites in their own phases
class Alternative(Enum):
    GREATER = "greater"; LESS = "less"; TWO_SIDED = "two_sided"

@dataclass(frozen=True)
class ResamplingPValue:
    p_value: float; n_better: int; n_valid: int; n_attempted: int
    p_min: float; alternative: Alternative

def resampling_p_value(observed: float, null_stats: NDArray[np.float64],
                       alternative: Alternative,
                       n_attempted: Optional[int] = None) -> ResamplingPValue:
    """p = (n_better + 1) / (n_valid + 1). Non-finite entries in null_stats are FAILED
    replicates: excluded, denominator reduced, never replaced by 0.0 (item 16)."""
```

Failed-replicate semantics live in the primitive, so `p_min = 1/(n_valid+1)` rises automatically as
information degrades. `n_attempted` feeds the existing `NOT_VALIDATABLE` guard at >50% failures.
Adoption schedule: P2 creates it and converts `tester.py` + `permutation_layer.py`; P3 converts
`bootstrap_engine.py`; P4a/P4b convert the L4 sites; P7b converts `romano_wolf.py`.

```python
# src/core/return_series.py — P2
class ReturnSeriesKind(Enum):
    ALL_BARS = "all_bars"; IN_MARKET_BARS = "in_market_bars"; PER_TRADE = "per_trade"

@dataclass(frozen=True)
class ReturnSeries:
    kind: ReturnSeriesKind
    values: NDArray[np.float64]
    index: pd.Index                 # bar timestamps; trade exit dates for PER_TRADE
    time_in_market: float           # fraction of ALL_BARS with a non-zero position

class ReturnSeriesProducer:          # the single producer
    @staticmethod
    def from_backtest(backtester: Backtester, strategy_idx: int,
                      kind: ReturnSeriesKind) -> ReturnSeries: ...
```

Migration: `walk_forward_layer` bootstrap consumes `IN_MARKET_BARS` (zero-runs today flip
`recommend_method` 'simple'→'block' by artifact); `monkey_test_layer` and `bootstrap_engine`
resampling paths consume `IN_MARKET_BARS`; equity/drawdown consume `ALL_BARS`; position sizing
consumes `PER_TRADE`. Scale-sensitive metrics carry `kind` into the report so the HTML can print
"in-market Sharpe" rather than "Sharpe" (P11 renders it; each phase emits the field).

```python
# P4a/P4b — replaces the per-period dicts in wf_permutation_layer.py
@dataclass(frozen=True)
class OOSWindowArtifact:            # produced by L3, consumed by L4
    period: int; train_start: int; train_end: int; oos_start: int; oos_end: int
    warmup_bars: int; best_params: Dict[str, float]
    allow_long: bool; allow_short: bool
    observed_bar_returns: NDArray[np.float64]     # ALL_BARS, includes boundary bar

@dataclass(frozen=True)
class PooledOOSVerdict:
    observed_statistic: float; p_value: float; p_min: float
    n_valid_replicates: int; n_attempted_replicates: int; alpha: float
    verdict: Verdict                              # PASS | FAIL | NOT_VALIDATABLE
    series_kind: ReturnSeriesKind
    granularity: GranularityResult
    autocorr_decision: AutocorrLadderDecision
    composite_null_declaration: str               # "edge OR intra-window non-exchangeability"
```

## Data Flow — pooled OOS verdict (P4a → P4b)

```
L3 walk-forward ──► OOSWindowArtifact[w]  (params, bounds, warm-up, observed bar returns)
                          │
                          ▼
   for replicate b, for window w:
     seed = derive(random_state, w, b)          # independent per window (item 17)
     basis = last TRAINING bar                  # item 19: first permuted change IS the first OOS change
     permute bars within [oos_start-1, oos_end) # params fixed, no re-optimization
     prepend REAL unpermuted warm-up bars       # item 11: context only, never scored
     resolve_positions(warmup ++ permuted)      # inherits the P1 causal shift
     score [oos_start, oos_end) incl. boundary  # symmetric with the observed run
                          │
                          ▼
   concatenate windows in period order ──► T_pool*_b
   observed artifacts    ──────────────► T_pool_obs
                          │
                          ▼
   resampling_p_value(T_pool_obs, T_pool*, GREATER) ──► PooledOOSVerdict (one verdict, one level)
```

Removed: per-window p-values, `significance_rate > 0.5 AND mean_p < α`, and the FDR-BH branch
(`multipletests` in `wf_permutation_layer.py` becomes dead and is deleted with it). L3's
`ttest_1samp` and `levene` gates are replaced by `ConsistencyPanel` — fraction of positive windows,
worst window, dispersion, sign test — all flagged informational, no PASS/FAIL badge.

**Report summary contract**: 4 formal gates (L1 optimization/deflation, L2 permutation, L4 pooled
OOS, L5 position sizing) + 1 descriptive panel (L3). The monkey test remains an optional diagnostic
outside the gate count.

## Remaining phase designs

| Phase | Design |
|---|---|
| **P3** | `AutocorrelationGate.evaluate(series: ReturnSeries) -> AutocorrLadderDecision` in `autocorr_detection.py`: level 1 proceed + record the Ljung-Box result as positive evidence; level 2 escalate to `preserve_trend` blocks with Politis-White length; level 3 `NOT_VALIDATABLE`. Single block-length provider wired to the stationary path (verify the Patton et al. 2009 correction at `autocorr_detection.py:513`). `monte_carlo_engine._apply_permutation_batch` gets an independent Fisher-Yates pass for gaps and finally populates `MonteCarloResult.autocorrelation` |
| **P5** | *(representation superseded 2026-08-24)* `ExposureSegment(values: tuple[int, ...])` extracted from the real position series — a maximal non-flat run kept VERBATIM, reversals included — together with the interior-gap multiset (every entry `>= 1`) and the pooled `end_budget`. Each monkey **re-places** that segment multiset: segment order permuted, interior gaps permuted among interior slots, end budget re-split uniformly at random between the two ends (D4, revised 2026-08-24 — rotation only as an optional variant). The last decided bar is forced flat for every column including the observed and one further trailing bar is reserved flat, so time in market and the transition-cost count (`2 * n_trades`) are identical across columns by construction; a round-trip guard re-extracts every generated column and raises on any mismatch. The criterion runs with `use_permutations=False` (deterministic from the layer seed) on the RS4 family series (`ALL_BARS` for drawdown/equity-curve metrics, `IN_MARKET_BARS` otherwise), and a non-finite observed statistic raises rather than reporting a verdict. Scoring uses a PRIVATE `Backtester` cloned from the pipeline's cost configuration, so the shared `_matrix_cache` is never replaced. B monkeys built as **columns of one DataFrame** and scored with a **single** `run_backtest` call plus `extract_trades(range(B))` — the matrix engine is already per-strategy-column, so the redesign is roughly cost-neutral rather than B× more expensive (the dominant new cost is the O(B·n) Python trade-extraction loop; ~1s at B=1000, n=500). Observed and null share that one scoring path by construction, WITHIN THE LAYER — `TesterCore.run_monkey_test` in `tester.py` remains a separate legacy entry point with its own scoring, out of P5's manifest |
| **P6** | Sample sequences **with replacement** (`n^q`, Vince ec. 5.04/5.05); report `p99` of the per-path max-drawdown distribution instead of `max(paths)`; size `n_sims` per estimator (proportion formula for `ruin_risk`, quantile-precision criterion for CAR). RED: n-vs-4n stability. **Weak-spots verdict A+C (2026-08-21)**: keep the binomial `n_sims` formula unchanged, but document its typed fields as **RANK (probability) precision** — the binomial sizing controls `F(q̂) ∈ [p ± err]`, while *value* precision is `err/f(q_p)` (realized half-width 0.16×–2.44× of the nominal ±0.01 across heavy-tail regimes) — and add the guard `err < (1−p)/2`; add **exact distribution-free order-statistic confidence-interval** fields for CAR p95 and max_dd p99 (measured coverage 0.935–0.98); split the `confidence` parameter into *quantile level* vs *CI level*, which it currently conflates. Rationale: tail imprecision is information the sizing must **surface**, not hide. Rejected: a KDE density top-up (data-dependent n, new knob, 2–4× cost, cache-key churn) and an R `LSPM` oracle (it never computes a quantile; the same exact enumeration is ~30 lines of numpy) |
| **P7a** | Shared row indices drawn once per replicate and applied to every column across all three variants; chunked-vectorized single path (D6); Eq-5 null statistics `(θ̂*−θ̂)/σ̂*` produced here so P7b can consume them |
| **P7b** | Studentized `t_s = θ̂_s/σ̂_s`; adjusted p-values `(#{max*} + 1)/(B+1)` then `cummax` for monotonicity; `critical_values` pre-filled `np.nan` and written only when computed; copula + `_rank_correlation_estimate` deleted in favour of true maxT over the P7a null; power moves to the calibration study (D8). Oracle plan per **D10**: kernel RED = 0-tolerance match to frozen `pyfixest` 0.60.0 triplets; null validated by N6 calibration + a same-row-index unit test; minP out of scope; one-sided via the RW Algorithm 4.1 hand transcription |
| **P8** | `geometric_survival(d, p_ii) = p_ii**(d-1)` and `max_of_n_survival(d, p_ii, n) = 1-(1-S(d))**n`, both closed form, `p_ii` per D7; `PersistenceTestResult` keeps the descriptive percentile rank, drops `bootstrap_distribution`, gains `SojournNullResult`. The bootstrap-of-max disappears, taking the missing `+1` at `:188` with it |
| **P9** | Replicates run the same search procedure and budget as the original run; M5 decomposition recorded as `total = trend + training_bias + skill` where `trend` and `training_bias` come from statistics L2's existing replicates already compute. The exact benchmark defining `trend` is verified against `MCPT_TRN.CPP:357,371,385-394` (local copy in the session scratchpad) at implementation time rather than assumed here |
| **P10** | Skew/**raw** kurtosis added to `metrics.py` beside `sharpe_ratio`; PSR/DSR/MinBTL per **D9** (shared `expected_max_std_normal(N)`, pluggable variance term, explicit `SR_target`) computed at the L1 reporting point where `OptimizationResult` already holds N and the trial metrics; `N_eff` = **participation ratio** per D5 (Frobenius form, invariant assert) from the grid returns matrix exposed by the D2 accessor; SR non-annualized throughout. M3's MinBTL primary source is now in hand (preprint Thm 3.1 Eq 3.2 — see D9), so M3 is written against the ratified form and `docs/STATISTICAL_AUDIT_REVIEW.md:35` is corrected alongside (follow-up F1) |
| **P11** | Renders the typed visibility fields each phase emitted. No statistics live here |

## File Changes

| File | Action | Phase |
|---|---|---|
| `src/simulation/calibration/**`, `tests/calibration/**` | Create | P0 |
| `src/core/backtest.py` | Modify — shift in core (D1), `net_bar_returns` accessor (D2) | P1 |
| `src/core/strategies.py` | Modify — Contract A documented on the interface; scope of `enable_causality_check` recorded | P1 |
| `src/core/validation/layers/walk_forward_layer.py` | Modify — delete duplicated cost formula (C2) | P1 |
| `src/core/cache/algo_registry.py` | Create — registration registry (D3) | P1 |
| `src/core/cache/fingerprint.py` | Modify — hash the registered token set | P1 |
| `src/simulation/resampling.py`, `src/core/return_series.py` | Create | P2 |
| `src/preprocessing.py`, `tester.py`, `permutation_layer.py` | Modify — adopt both primitives | P2 |
| `bootstrap_engine.py`, `autocorr_detection.py`, `monte_carlo_engine.py` | Modify | P3 |
| `wf_permutation_layer.py` | Modify — replicate mechanics | P4a |
| `wf_permutation_layer.py`, `walk_forward_layer.py`, L3/L4 result types | Modify — pooled verdict, panel | P4b |
| `monkey_test_layer.py` | Modify — rewrite null construction and scoring | P5 |
| `core/position_sizing.py`, `position_sizing_layer.py` | Modify | P6 |
| `hypothesis_families.py`, `multiple_testing.py` | Modify | P7a |
| `romano_wolf.py`, `westfall_young.py` | Modify | P7b |
| `analysis/statistical_validation.py` | Modify | P8 |
| `permutation_layer.py`, L2 result types | Modify | P9 |
| `core/metrics.py`, `optimization.py` plumbing | Modify | P10 |
| `src/visualization/**` | Modify | P11 |

## Testing Strategy

Strict TDD: each row's RED assertion is written against analytical ground truth and fails before the
fix.

| Phase | RED assertion (must fail first) |
|---|---|
| P0 | Measured level of every existing gate recorded; at least one gate's Clopper-Pearson interval excludes α |
| P1 | Entry signal on a +9.53% log-jump bar credits `total_return == 0.0`, asserted through the public `run_backtest` API for **both** `signals_are_events=True` and `False` |
| P2 | p-values uniform (Anderson-Darling) and size ⊂ CP interval under N1/N2; a run with 15 valid of 30 replicates cannot report p < 0.0625 |
| P3 | Size under N3/N4 before/after; ladder exercised at all three levels; gap permutation independent of the intrabar draw |
| P4a | Null replicate trades the same bar count as the observed run; permutation index arrays differ across windows; boundary bar scored on both sides |
| P4b | Pooled verdict's empirical level ⊂ CP interval under N1; measured granularity recorded at 60–150-bar windows |
| P5 | Observed and monkey statistics come from one scoring path; monkeys match the segment multiset (verbatim), interior-gap multiset, n_trades, trade durations, long/short bar mix, time-in-market AND transition-cost count exactly, verified per replicate by the production round-trip guard (revised 2026-08-24) |
| P6 | Nothing reported moves materially between n and 4n simulations |
| P7a | N6 at ρ ∈ {0, 0.5, 0.9}: FWER ≤ α **and** power > Bonferroni at ρ ≥ 0.5; identical results at 4 and 400 strategies |
| P7b | Adjusted p-values match the frozen `pyfixest` 0.60.0 `(t_stats, boot_t_stats, p_adj)` triplets at **0 tolerance** (D10 case design: gaussian S∈{5,10}×B∈{99,999}, correlated null + injected H1, tied observed with discrete boot stats, all-negative observed); adjusted p-values monotone; `critical_values` complete or NaN; power > size against injected alternatives |
| P8 | Empirical size of the max-of-n test on a simulated geometric chain with known `p_ii` ⊂ CP interval |
| P10 | PSR/DSR/MinBTL match the D9 closed-form fixtures (paper worked example `SR0 = 0.1132`, `DSR = 0.9004 / 0.9505 / 0.9505`; the 5-row MinBTL table) and the frozen `ml4t-diagnostic` PSR-level fixtures; `N_eff` recovers the closed-form **participation ratio** on every fixture of the D5 battery (abs 1e-9) and the `N_eff ≤ T−1` invariant holds |

Integration: one end-to-end validation run per phase producing its before/after calibration pair
against B1. E2E: the curated report set regenerates without error and its verdicts match the phase's
recorded calibration.

## Threat Matrix

N/A — no routing, shell, subprocess, VCS/PR automation, executable-file classification, or
process-integration boundary. The change is confined to statistical computation, typed result
objects, and report fields.

## Migration / Rollout

Twelve PRs, one per phase, in waves 0, 1, 2, 3, 4.1, 4.2, 5, 6 (per C1). P1 invalidates the
persistent cache through the D3 token and triggers the curated regeneration: the keep/retire
inventory is proposed for approval at P1 start, obsolete artifacts are removed rather than left
stale. P1 is the only non-revertable-in-isolation phase once wave 3 lands.

## Open Questions

- [x] **Pooled statistic for the L4 verdict — DECIDED by Benjamin (2026-08-18): `TOTAL_RETURN`.**
      Rationale: statistical purity (a sum of log returns is additive-exact with the smoothest,
      highest-granularity permutation distribution — also mitigating the small-fold granularity
      concern), and Benjamin explicitly values STATISTIC DIVERSITY across layers as a feature:
      different layers judging through different lenses catch different failure modes (L2 judges
      the optimizer's best in the optimization metric; L4 judges the operation's outcome in total
      return). Sharpe (pooled) and profit factor are reported descriptively alongside. Note kept
      for the record: pooled Sharpe IS order-independent (the original rejection argument was
      imprecise); it lost on ratio-statistic granularity and series-convention coupling, not
      path-dependence. ROMAD remains excluded (genuinely path-dependent over stitched windows).
- [ ] **Wave-4 split (C1)** — mechanical consequence of implementation condition 1; flagged for
      awareness, not a fork.
- [x] 📖 **The multiple-testing didactic re-review (gate D.1) is CLOSED (2026-08-21)** — walked through
      with numbers in the weak-spots session and confirmed by Benjamin: shared-row-index null (per-column
      resampling fabricates independence — joint cutoff 2.44 vs 2.86 ≈ Bonferroni, FWER 0.051 vs 0.017 at
      ρ=0.9), studentized statistics with Eq-5 centering at the original estimate, true maxT replacing the
      Gaussian copula, dual path removed. P7a is unblocked.
