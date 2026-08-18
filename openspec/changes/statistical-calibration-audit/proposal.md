# Proposal: Statistical calibration harness + repair of the audited defect registry

> **v2 (2026-08-18)** — absorbs the fully agreed registry `docs/STATISTICAL_AUDIT_REVIEW.md`
> (20 defects + 6 improvements, closed 2026-08-14). v1 covered 8 defects found by code review;
> the Masters code-and-book audit added 11 more, one of them (item 10) outside the inference
> layer entirely. Source of truth for every decision below is that registry, item by item.

## Intent

Every layer makes a mathematical promise (empirical size ≈ α, uniform p-values under H0, honest
power, an estimator that converges). Nothing in the repo verifies those promises, and the audit
confirmed **20 broken promises with evidence and an agreed fix each**. Today the pipeline emits
PASS/FAIL verdicts at an **unknown level**, computed on **non-causal P&L**.

Two findings reframe the change versus v1:

1. **Item 10 is not a statistics bug — it is a broken contract between layers.** Signals are
   produced Contract-A style (a signal at bar `t` may read bar `t`) but consumed Contract-B style
   (`pos[t] × ret[t]`, no shift). The bar that triggers an entry pays that entry. Independently
   reproduced: a single +9.53% log jump at bar 5 with entry on that bar yields `total_return =
   0.09531` where a causal engine yields `0.0`. This inflates **every layer's inputs**, so no
   calibration number measured on top of it means what it says.
2. **The defects are directionally aligned, not random.** Lookahead (10), missing null warm-up
   (11), monkey nulls scored on a different return definition (12), and failed replicates filled
   with `0.0` (16) all push the same way: **today's system rejects H0 too easily**. Correcting
   them is expected to flip verdicts, downward.

Spine unchanged: **measure → fix → re-measure**. No fix ships without harness evidence against
analytical ground truth.

## Scope

### In Scope

- **Calibration harness**: null generators N1–N6 (IID gaussian, Student-t df=4, GARCH(1,1)-t,
  AR(1), block-resampled real, equicorrelated M-strategy at ρ∈{0,0.5,0.9}); Clopper-Pearson
  interval assertions at level 0.001; Anderson-Darling uniformity; Phipson-Smyth-exact
  B∈{99,199,999}; MC-error-aware tolerances; n-vs-4n stability for suspected non-convergent
  estimators; **null-granularity measurement** (distinct criterion values in B replicates at our
  real 60–150-bar window sizes — the open sub-question of item 2).
- **Two tiers**: `calibration_fast` (CI, B=99 exactly level 0.05, n_sim≈200, detects ~2× size
  inflation) and `calibration_deep` (on demand, n_sim≥1420, detects ~1.3×).
- **All 20 registry defects**, phase-gated by harness evidence.
- **Execution contract (item 10)**: Contract A with the shift in the **engine**, documented on the
  `Strategy` interface, guarded by a contract-level test, cache token bumped, results regenerated.
- **Named return-series conventions (item 20)**: `ALL_BARS` / `IN_MARKET_BARS` / `PER_TRADE` as a
  typed enum with a **single producer**; every test declares which series it consumes.
- **Improvements M1 + M4** (PSR/Deflated Sharpe with `N_eff` measured from real grid correlation;
  SR non-annualized), **M5** (trend/bias/skill decomposition in Layer 2), **M3 conditional**
  (MinBTL warning only if the primary source is obtained first).
- **Visibility**: every implemented decision surfaces in the HTML reports in plain language.

### Out of Scope

| Deferred | Why | Dependency note |
|---|---|---|
| **M2 PBO/CSCV** | New decision gate with its own semantics, not a defect repair | Own small change post-calibration. Runs on Sharpe, not ROMAD (path-dependence). `backtest.py:200` already has the T×N matrix |
| **Portfolio/scanner validation** | Separate change | `portfolio-scanner-validation` **blocks on P7a** (shared-index null generator) and inherits the `PermutationScheme` design of registry item 9 |
| **StepSPA** | Tier S — primary source never extracted (R9) | Romano-Wolf is the working FWER gate; it needs no subset pivotality |
| **M6 component monkey tests** | Diagnostic, not a gate | Backlog, after item 12 lands and is calibrated |
| **Section 6 "VERIFICADO CONFORME"** | Audited and correct | Do not re-review or "fix" |
| `per_asset` permutation scope | Prohibited in v1 by prior decision | Registry item 9 |

## Capabilities

### New Capabilities

- `execution-contract`: Contract A (signal may read bar `t`, execution at `t+1`), engine-side
  shift as the single point of enforcement, contract-level guard test, documented scope of
  `enable_causality_check`.
- `return-series-conventions`: the three named series, their single producer, and the rule that
  every test declares its series (scale-sensitive metrics labelled, e.g. "in-market Sharpe").
- `statistical-calibration`: null generators, size/power protocol, assertion primitives, tiering,
  null-granularity measurement, typed calibration reports.
- `validation-decision-gates`: corrected level and semantics of the Layer 3/4/5 gates, the monkey
  test, the autocorrelation ladder, the failed-replicate policy, and the multiple-testing
  procedures.
- `validation-transparency`: what each report must state in plain language — test run, assumptions,
  composite-null declaration, verdict scope, autocorrelation check result, return series used,
  DSR next to raw Sharpe.

### Modified Capabilities

- None — `openspec/specs/` is empty; all behavior lands as requirements inside the five new
  capabilities above.

## Approach

### Why the execution contract goes in P1, alone, right after the baseline

Item 10 is one line of engine change with the blast radius of the whole repo. Three arguments fix
its position:

1. **It cannot go into P0.** P0's only job is to record what the *shipped* system does. Folding a
   production fix into it destroys the meaning of the baseline and turns a
   new-files-only-therefore-deletable PR into a behavioral one.
2. **It cannot go later.** Any before/after evidence produced on the non-causal engine confounds
   two effects. A verdict that moves would be unattributable between "the statistical fix worked"
   and "the lookahead was removed".
3. **It must precede its dependents.** Item 12 (monkeys scored through the real pipeline) inherits
   the alignment; items 11/19 rework the same window-boundary slicing.

Consequence: **two baselines**, not one. `B0` = as-shipped (the honest record of what produced
today's reports, including the lookahead). `B1` = re-run of the same baseline on the causal engine,
taken as the reference for every later before/after. The gap `B0 → B1` is the isolated cost of the
lookahead and is reported as such.

### Phases

One PR per phase, each inside the ~400 authored-line review budget. Waves encode the conflict-free
partition (implementation condition 1): **within a wave, no two phases touch the same file**.

| Wave | Phase | Registry items | Exclusive owner files | Gate |
|---|---|---|---|---|
| 0 | **P0** Harness core + baseline `B0` | — | `src/simulation/calibration/**`, `tests/calibration/**` (new only) | The global RED: measured level of every gate as-is |
| 1 | **P1** Execution contract | 10 | `backtest.py`, `strategies.py` (docs), `signal_conversion.py`, `fingerprint.py` | Jump-bar guard test GREEN; baseline `B1` re-run; full regeneration |
| 2 | **P2** Series conventions + resampling primitive | 20, 1, 16 | `preprocessing.py`, new `return_series` module, all p-value call sites (`permutation_layer.py`, `wf_permutation_layer.py`, `tester.py`, `bootstrap_engine.py`) | Uniformity + size under N1/N2; `p_min = 1/(n_valid+1)` demonstrated |
| 3 | **P3** Permutation infrastructure | 8, 13, 18 | `bootstrap_engine.py`, `autocorr_detection.py`, `monte_carlo_engine.py` | Size under N3/N4 before/after; ladder exercised at all 3 tiers |
| 3 | **P6** Position sizing | 4 | `core/position_sizing.py`, `position_sizing_layer.py` | n-vs-4n stability: nothing reported moves materially |
| 3 | **P8** Regime persistence null | 14 | `analysis/statistical_validation.py` | Closed-form survival vs simulated geometric chain |
| 4 | **P4a** L4 replicate mechanics | 11, 17, 19 | `wf_permutation_layer.py` | Null replicate trades the same bars as observed; distinct index arrays per window; boundary bar scored |
| 4 | **P4b** L3/L4 re-posing | 2, 3 | `wf_permutation_layer.py`, `walk_forward_layer.py` | Pooled OOS verdict at measured level; L3 gates removed; granularity measured |
| 4 | **P5** Monkey test redesign | 12 | `monkey_test_layer.py` | Observed and null share one scoring path; monkeys match n_trades, durations, long/short mix, time-in-market |
| 4 | **P7a** Shared-index null generator | 5, 15.1 | `hypothesis_families.py`, `multiple_testing.py` | N6: FWER ≤ α **and** power > Bonferroni at ρ≥0.5; dual path gone |
| 5 | **P7b** RW/WY procedure | 6, 7, 15.2–15.4 | `romano_wolf.py`, `westfall_young.py` | Studentized; real power vs injected alternatives; maxT replaces the copula; adjusted p monotone |
| 5 | **P9** L2 fidelity + decomposition | M5 + optimizer nuance | `permutation_layer.py`, L2 result types | Replicates run the **same search procedure and budget** as the original run |
| 5 | **P10** Deflation | M1, M4, M3* | `core/metrics.py`, `optimization.py` result plumbing | Analytical fixtures; `N_eff` measured from grid correlation, never assumed |
| 6 | **P11** Visibility rendering | cross-cutting | `src/visualization/**` | Every implemented decision readable in plain language in the HTML |

\* M3 (MinBTL) is **conditional**: no primary source, no code (R9).

**Visibility is split deliberately.** Each phase emits its explanation as *typed fields on its own
result objects* (files it already owns); a single rendering phase (P11) turns them into report
copy. The alternative — every phase editing the shared report generators — would break the
exclusive-ownership rule in every wave and collide with in-flight report work.

**Placement**: reusable generators, assertion primitives and typed report objects live in
`src/simulation/calibration/` (library assets `portfolio-scanner-validation` reuses); per-method
calibration studies live in `tests/calibration/`.

**Honest-null rule** (unchanged): under N3 (GARCH) exchangeability genuinely fails for
vol-sensitive statistics. The harness **characterizes and documents** the distortion there; it
asserts size = α only where the null justifies it (N1, N2, N6). See R1.

## Implementation conditions

Binding constraints agreed 2026-08-14. They shape the task plan, not just the code.

1. **Conflict-free partition for parallel delegation.** Each phase owns an exclusive set of
   modules/files; phases are ordered into dependency waves; **two agents never edit the same file
   in the same wave**. The wave column above is the contract the tasks phase must honor.
2. **Adversarial review per phase PR before merge.** Dual blind judges (judgment-day style) on
   every phase PR, **plus** the before/after calibration evidence the phase gate requires. A phase
   without its calibration pair does not merge.
3. **Maximum TDD.** Every fix starts from a RED harness assertion against **analytical ground
   truth** — never against the embedded implementation. P0 is the change's global RED: it measures
   the "before" and every subsequent phase turns one part of it GREEN.

**Open didactic gate**: the multiple-testing block (items 5/6/7/15 → P7a/P7b) is agreed for
implementation but flagged 📖 for an in-depth walkthrough with Benjamin **before or during** those
phases.

## Affected Areas

| Area | Impact | Description |
|------|--------|-------------|
| `src/simulation/calibration/` | New | Null generators, CP/AD assertions, MC-error sizing, granularity measurement, typed reports |
| `tests/calibration/` | New | Per-method size/power studies, two tier markers |
| `src/core/backtest.py`, `signal_conversion.py` | Modified | Contract A: engine-side execution shift, single enforcement point |
| `src/core/strategies.py` | Modified | Contract documented on the `Strategy` interface |
| `src/preprocessing.py` + new series module | Modified/New | `ALL_BARS`/`IN_MARKET_BARS`/`PER_TRADE` enum, single producer |
| `src/simulation/hypothesis_families.py`, `multiple_testing.py` | Modified | Shared row indices in all 3 generators; dual code path removed |
| `src/simulation/romano_wolf.py` | Modified | Studentization, adjusted p-values with cummax, complete `critical_values` or explicit NaN, real power |
| `src/simulation/westfall_young.py` | Modified | Copula → true maxT over the shared-index null |
| `src/simulation/bootstrap_engine.py` | Modified | Common `(b+1)/(m+1)` primitive; Politis-White wired to the stationary path |
| `src/simulation/autocorr_detection.py` | Modified | Single block-length provider (verify Patton-Politis-White 2009 correction) |
| `src/simulation/monte_carlo_engine.py` | Modified | Independent Fisher-Yates pass for gaps; `MonteCarloResult.autocorrelation` populated |
| `src/core/validation/layers/walk_forward_layer.py` | Modified | Gates removed → operational simulation + descriptive consistency panel |
| `src/core/validation/layers/wf_permutation_layer.py` | Modified | Pooled OOS verdict, real unpermuted warm-up, basis at last training bar, per-window independent draws |
| `src/core/validation/layers/monkey_test_layer.py` | Modified | Structure-preserving monkeys scored through the real pipeline |
| `src/core/validation/layers/permutation_layer.py` | Modified | Failed-replicate exclusion; replicates use the original search procedure; trend/bias/skill decomposition |
| `src/core/position_sizing.py` | Modified | With-replacement `n^q` sampling, p99 quantile instead of max, n_sims per estimator |
| `src/analysis/statistical_validation.py` | Modified | Geometric HMM sojourn null (closed-form survival + max-of-n), bootstrap-of-max removed |
| `src/core/metrics.py`, `optimization.py` | Modified | Skew/kurtosis → PSR/DSR with measured `N_eff` |
| `src/core/cache/fingerprint.py` | Modified | Algorithm token bump per phase (stale entries must miss) |
| `src/visualization/**` | Modified | Visibility rendering of every implemented decision |
| `docs/STATISTICAL_FRAMEWORK.md`, `OPEN_QUESTIONS.md`, `FACTORY_RISKS.md` | Modified | Record measured levels; close B8 and part of B2; update R4/R6/R8 |
| `test_outputs/**`, caches | Regenerated | Invalidated by P1 |

## Risks

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| **Verdicts flip — strategies that passed now fail** | **Certain, and larger than v1 estimated** | Four defects (10, 11, 12, 16) are all anti-conservative in the same direction. Corrected level is the deliverable. Documented as a reproducibility break (R4); cache token bumped per phase |
| Historical numbers become invalid | Certain | R4. Any prior conclusion resting on *magnitudes* (not mechanisms) must be re-evaluated post-P1. `B0 → B1` quantifies the gap |
| Null too granular at 60–150-bar windows (Masters warns ≥500) | Med | Open sub-question of item 2. P0 **measures** distinct criterion values in B replicates; item 17's independent per-window draws already maximize the space (product of per-window factorials); fallback is fewer/larger folds or NOT_VALIDATABLE |
| Monkey redesign is far more expensive (full `run_backtest` + `extract_trades` per monkey) | Med | Persistent cache with the bumped token; monkey count sized by the harness, not by habit |
| Multiple-testing block blocked on the didactic re-review | Med | P7a/P7b sit in waves 4–5; the review can happen during earlier waves without stalling them |
| M3 MinBTL primary source never obtained | Med | Conditional by construction — no primary, no code (R9). Dropping it costs one pre-flight warning |
| P11 collides with in-flight report work | Med | Visibility payloads are typed fields on result objects (owned per phase); rendering is a single late phase, coordinated before it starts |
| Harness itself is wrong (calibrating with a broken ruler) | Med | N1 has analytically known behavior; primitives validated against closed-form binomial before use. Self-defense rule: if a fix does not move measured size toward α, the fix is wrong regardless of the paper |
| Flaky CI from stochastic assertions | Med | Level 0.001, fixed seeds, CP intervals not point tolerances; ~30 assertions ⇒ ~3% suite false-failure |
| `test_romano_wolf_fwer_control.py` (n_sim=100, tol α+0.05) gives false assurance | High | Superseded by the harness; it has ~50% power to catch a doubling of size today |
| Parallel delegation collisions | Med | Implementation condition 1 is a hard constraint on the tasks plan, not a preference |
| Scope creep into M2/StepSPA/portfolio | Med | Explicit out-of-scope table; phases independently shippable |

## Rollback Plan

Per-phase PRs, each independently revertable, with one exception.

- **P0** adds only new files — rollback is deletion, zero production behavior change.
- **P1 is the exception**: every later phase assumes a causal engine. Reverting P1 after wave 3+
  has landed requires reverting its dependents (P4a/P4b/P5 at minimum) or the calibration evidence
  of those phases becomes meaningless. Revert P1 alone only while it is the tip.
- **P2–P11** each touch a disjoint module set per wave; `git revert <merge-sha>` restores prior
  semantics.
- Persistent cache self-heals via the per-phase `config_hash` token — no manual cache surgery.

## Dependencies

- No new runtime packages (scipy supplies Anderson-Darling and Clopper-Pearson; `arch` NOT
  required — but verify our Politis-White path carries the Patton et al. 2009 correction that
  `arch.bootstrap.optimal_block_length` includes).
- **Blocks** `portfolio-scanner-validation` at **P7a** (shared-index null generator) and supplies
  the `PermutationScheme` design fixed by registry item 9.
- **M3 blocked** on obtaining the MinBTL primary (AMS Notices PDF returned 403).
- **P7a/P7b gated** on the 📖 didactic re-review of the multiple-testing block.
- Strict TDD is active — see implementation condition 3.

## Success Criteria

- [ ] `B0` (as-shipped) and `B1` (causal engine) baselines both recorded and persisted; the
      `B0 → B1` delta is reported as the isolated cost of the lookahead.
- [ ] **Contract guard test**: an entry signal emitted on a price-jump bar credits `total_return =
      0.0`, not the jump (today: `0.09531`). The test asserts the *contract*, not the implementation.
- [ ] Each of the 20 registry items has a paired before/after calibration showing the promise
      restored, or a documented and justified residual distortion for non-exchangeable nulls.
- [ ] Under N1/N2, empirical size of every permutation/bootstrap test contains α inside its
      Clopper-Pearson interval at n_sim≥1420.
- [ ] Under N6, Romano-Wolf empirical FWER ≤ α at ρ∈{0,0.5,0.9} **and** power strictly exceeds
      Bonferroni at ρ≥0.5 (proving defect 5 cost real power); one code path for all problem sizes.
- [ ] `_estimate_power` reports power against injected alternatives; adjusted p-values are
      monotone; `critical_values` are complete or explicitly NaN — never a silent `0.0`.
- [ ] Layer 4 null replicates trade the **same number of bars** as the observed run (warm-up
      symmetry), draw **distinct** permutation indices per window, and score the training→OOS
      boundary bar symmetrically on both sides.
- [ ] Layer 4 emits exactly one pooled OOS verdict with a measured level; Layer 3 emits no formal
      gate; measured null granularity at real window sizes is recorded.
- [ ] Monkey nulls and the observed statistic share a single scoring path, with monkeys matching
      the strategy's n_trades, durations, long/short mix and time-in-market.
- [ ] Failed replicates are excluded with a reduced denominator; no `0.0` is ever inserted into a
      null distribution.
- [ ] Return series are a typed enum with a single producer, and every test declares which series
      it consumes; scale-sensitive metrics are labelled by series.
- [ ] No Layer 5 estimator changes materially between n and 4n simulations.
- [ ] Regime persistence uses the closed-form geometric survival plus the max-of-n context number;
      no bootstrap of an extreme order statistic remains.
- [ ] Layer 2 replicates run the same search procedure and budget as the original run, and the
      trend/bias/skill decomposition is reported.
- [ ] `N_eff` is measured from real grid correlation, never assumed.
- [ ] **Visibility**: every implemented decision is explained in plain language in the HTML reports
      — test run, assumptions, composite-null declaration, verdict scope, autocorrelation check
      result, return series used, DSR next to raw Sharpe.
- [ ] `calibration_fast` runs in CI under 60s; `calibration_deep` is documented and reproducible by
      seed.
- [ ] `docs/STATISTICAL_FRAMEWORK.md` §5 states the **measured** level of every gate, replacing
      assumed levels; `docs/FACTORY_RISKS.md` R4/R6/R8 updated with post-fix reality.


## Ratification (2026-08-18)

The five product assumptions from the update round were reviewed by Benjamin:
1. **Two baselines (B0 as-shipped + B1 causal) — CONFIRMED.** The B0→B1 delta is the isolated,
   attributable cost of the lookahead; B1 is the reference for all later before/after evidence.
2. **12 PRs, one per phase — CONFIRMED.** Each within the ~400-line budget, independently
   revertable, with its own calibration gate and dual-judge review.
3. Interim visibility gap (P2-P10 corrected stats vs old HTML copy) — accepted by construction;
   the change is not complete until P11 closes it. P11 requires coordination with Benjamin's
   in-flight visualization WIP before it starts.
4. **Report summary becomes "4 formal gates + 1 descriptive consistency panel" — CONFIRMED.**
   Layer 3 shows no PASS/FAIL badge (it no longer decides).
5. **P1 regeneration is CURATED (Benjamin's own criterion)**: regenerate a curated set of canonical
   showcase reports; obsolete/temporary-validation artifacts are RETIRED from the repo (removed,
   not regenerated, never left stale). The concrete keep/retire inventory is proposed for
   Benjamin's approval at the start of P1.
