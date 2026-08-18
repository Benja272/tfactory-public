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
| D4 | Monkey placement = random **circular rotation** of the real position series, with block re-placement as a measured escalation | Block re-placement as default; random signal generation (status quo) | Rotation is a group action (cyclic), so the test is exact under circular exchangeability, and it preserves n_trades, durations, long/short mix, time-in-market **and** inter-trade spacing for free. Its weakness is granularity — only `n` distinct rotations. The harness already measures null granularity for item 2; reuse it: rotation by default, escalate to block re-placement when distinct rotations < required B, `NOT_VALIDATABLE` when neither supports the requested level |
| D5 | `N_eff` = participation ratio of the grid correlation matrix, `(Σλ)² / Σλ²`, capped at `min(N, T)`; average pairwise correlation reported alongside as a diagnostic | Average pairwise `N/(1+(N−1)ρ̄)` as the estimator | A parameter grid is *banded*: adjacent cells nearly collinear, distant cells nearly independent. `ρ̄` is dominated by the many near-zero distant pairs, so the equicorrelation formula over-states `N_eff` and under-deflates exactly where deflation matters. The participation ratio is the effective rank and handles block structure natively. Cost is one `eigvalsh` on an N×N matrix (N ≈ 10²–10³) |
| D6 | Shared-index null generator is **chunked-vectorized** (chunks of ~256 replicates), single code path for all problem sizes | Keep the `n_strategies × n_bootstrap > 5000` branch; fully vectorize in one array | The dual path is defect 15.1 — the same analysis changes meaning with the number of strategies. Full vectorization needs `B × n × S` floats (terabytes at realistic sizes). Chunking keeps memory bounded and still removes the per-replicate scipy loop, so the unified path is *faster* than today's small-problem path |
| D7 | `p_ii` for the sojourn null comes from the HMM transition-matrix diagonal; MLE from observed durations only as a recorded fallback | Always fit `p_ii` to the observed durations | The test asks "is this regime unusually long **for this model**". The transition matrix is the model's own statement about persistence, estimated from the full state path. Fitting `p_ii` to the same durations that produced the observed maximum is circular and anti-conservative — recorded in `PIISource` when unavoidable |
| D8 | RW `power_estimate` becomes `Optional[float] = None`; power is produced by a calibration study against injected alternatives, not by the library from null draws | Keep an in-library power estimate | Today's number is the size wearing a power label. Power is a property of a design (effect size, ρ, k), not of a single procedure call. It belongs in `tests/calibration/`, following Clarke-Romano-Wolf §4.1 |

## Calibration harness architecture (P0)

```
src/simulation/calibration/
├── null_generators.py   NullGenerator ABC + N1..N6; generate(n_obs, n_series, seed) -> NullSample
├── assertions.py        clopper_pearson_interval, assert_size_contains_alpha,
│                        anderson_darling_uniformity, assert_stable_n_vs_4n
├── granularity.py       distinct criterion values in B replicates (item 2 sub-question, D4)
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
| **P5** | `PositionBlock(direction, start, duration)` extracted from the real position series; B monkeys built as **columns of one DataFrame** and scored with a **single** `run_backtest` call plus `extract_trades(range(B))` — the matrix engine is already per-strategy-column, so the redesign is roughly cost-neutral rather than B× more expensive (the dominant new cost is the O(B·n) Python trade-extraction loop; ~1s at B=1000, n=500). Observed and null share that one scoring path by construction |
| **P6** | Sample sequences **with replacement** (`n^q`, Vince ec. 5.04/5.05); report `p99` of the per-path max-drawdown distribution instead of `max(paths)`; size `n_sims` per estimator (proportion formula for `ruin_risk`, quantile-precision criterion for CAR). RED: n-vs-4n stability |
| **P7a** | Shared row indices drawn once per replicate and applied to every column across all three variants; chunked-vectorized single path (D6); Eq-5 null statistics `(θ̂*−θ̂)/σ̂*` produced here so P7b can consume them |
| **P7b** | Studentized `t_s = θ̂_s/σ̂_s`; adjusted p-values `(#{max*} + 1)/(B+1)` then `cummax` for monotonicity; `critical_values` pre-filled `np.nan` and written only when computed; copula + `_rank_correlation_estimate` deleted in favour of true maxT over the P7a null; power moves to the calibration study (D8) |
| **P8** | `geometric_survival(d, p_ii) = p_ii**(d-1)` and `max_of_n_survival(d, p_ii, n) = 1-(1-S(d))**n`, both closed form, `p_ii` per D7; `PersistenceTestResult` keeps the descriptive percentile rank, drops `bootstrap_distribution`, gains `SojournNullResult`. The bootstrap-of-max disappears, taking the missing `+1` at `:188` with it |
| **P9** | Replicates run the same search procedure and budget as the original run; M5 decomposition recorded as `total = trend + training_bias + skill` where `trend` and `training_bias` come from statistics L2's existing replicates already compute. The exact benchmark defining `trend` is verified against `MCPT_TRN.CPP:357,371,385-394` (local copy in the session scratchpad) at implementation time rather than assumed here |
| **P10** | Skew/kurtosis added to `metrics.py` beside `sharpe_ratio`; PSR/DSR computed at the L1 reporting point where `OptimizationResult` already holds N and the trial metrics; `N_eff` per D5 from the grid returns matrix exposed by the D2 accessor; SR non-annualized throughout. M3 stays unwritten until the MinBTL primary source is obtained |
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
| P5 | Observed and monkey statistics come from one scoring path; monkeys match n_trades, durations, long/short mix and time-in-market exactly |
| P6 | Nothing reported moves materially between n and 4n simulations |
| P7a | N6 at ρ ∈ {0, 0.5, 0.9}: FWER ≤ α **and** power > Bonferroni at ρ ≥ 0.5; identical results at 4 and 400 strategies |
| P7b | Adjusted p-values monotone; `critical_values` complete or NaN; power > size against injected alternatives |
| P8 | Empirical size of the max-of-n test on a simulated geometric chain with known `p_ii` ⊂ CP interval |
| P10 | DSR/PSR match closed-form fixtures; `N_eff` on a synthetic banded grid recovers the known effective rank |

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
- [ ] 📖 The multiple-testing didactic re-review still gates P7a/P7b; it can happen during waves
      2–3 without stalling them.
