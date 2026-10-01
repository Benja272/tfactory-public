# Proposal: Panel optimization layers (L1/L2), per-window re-optimization, GPU batching

> Design ratified by Benjamin 2026-09-21 (project notes an earlier note, independent review). Seam map: an earlier note.
> Exploration: `explore.md` — its "Orchestrator gate note" is binding.

## Intent

The panel path has no L1 and no L2 (`permutation_layer.py` has zero `universe` hits) and runs L3/L4/L5
on one hand-supplied `fixed_params`. Parameter search on a universe therefore happens outside the
pipeline, and grid-selection bias is never measured. Two latent defects corrupt any grid: a crashing
combo becomes a silent all-zero column (`strategies.py:269-271`), and `position_sizing.py:710`
imports cupy unprobed. All five layer-level `use_gpu=False` sites are hardcoded.

## Scope

### In Scope
- **Prerequisites**: default `generate_signals_batch` raises on per-combo failure; `position_sizing.py:710`
  gated on `gpu_device_available()`.
- **Panel L1**: grid optimizer over PORTFOLIO bar returns — N per-asset (T,P) `_matrix_backtest_core`
  calls combined via the existing non-linear aggregation `log(1+Σ w_i(exp(r_i)−1))`; PS1 rejection reused.
  DSR / N_eff / MBL are unit-labeled DIAGNOSTICS, never gates. Output feeds L2 and reporting only.
- **Panel L2**: single-asset L2 ported — grid re-optimized inside every `TIME_ALIGNED_JOINT` replicate
  (DG17), statistic max_θ metric, `resampling_p_value`, attrition and degenerate-null guards reused.
- **Panel L3**: per-window re-optimization on the TRAIN slice only; 1-bar-extension causality guard
  raising `PanelCausalityViolationError`.
- **L4/L5 readers**: score each OOS window with its own θ̂_w (panel analogue of `_optimization_cache`);
  L4 stays conditional. No OOS-scored quantity uses parameters selected on data containing that window.
- **GPU**: the 5 sites gated on `gpu_device_available()`; batched replicates with an identical-semantics
  CPU fallback and asserted parity; signals computed once per (asset, θ), reduced per segment; float64
  cumulative log sums; Besag-Clifford stopping allowed, null-side grid shrinking forbidden.

### Out of Scope
Bailey PBO/CSCV (separate P1 change) · full-procedure permutation inside L4 (future opt-in calibration
mode) · per-asset lookback declaration API · across-strategy multiplicity (Romano-Wolf Eje A) · panel
persistent cache (`orchestrator.py:117`) unless strictly required · purge/embargo (B7 opt-in only).

## Capabilities

### New Capabilities
- `gpu-execution-parity`: device gating, batched execution, CPU fallback with asserted parity, float64
  accumulation, allowed/forbidden replicate reducers.

### Modified Capabilities
- `portfolio-validation-pipeline`: adds panel L1/L2; L3 "fixed per-window parameters" becomes per-window
  TRAIN re-selection; L4/L5 consume θ̂_w.
- `validation-decision-gates`: DG17-equivalent for panel L2; panel causality guard DG; L4-conditional rule.
- `validation-transparency`: DSR/N_eff/MBL disclosed as labeled diagnostics (VT11-13 pattern).
- `execution-contract`: batch failure raises; algorithm token bumped for re-optimization.
- `parameter-scope-declaration`: PS1 enforced on the batched grid path.
- `statistical-calibration`: panel optimizer size/power study (SC12 mirror).

**Superseded assertions**: `tests/integration/test_portfolio_pipeline.py:87` (retire, do not extend);
`config_classes.py:175-179` and `walk_forward_layer.py:250-252` docstrings ("no re-optimization in v1").

## Approach

Follow the single-asset templates (L2 `optimize_multiple` loop, WF optimize-then-test loop,
`CausalityViolationError`) behind the existing `context.universe` dispatch; single-asset path untouched.

## Affected Areas

| Area | Impact |
|------|--------|
| `src/core/strategies.py`, `src/core/position_sizing.py` | Modified (prerequisites) |
| `src/core/portfolio_objective.py` / new panel optimizer module | New/Modified |
| `src/core/validation/layers/{permutation,walk_forward,wf_permutation,position_sizing}_layer.py` | Modified |
| `src/core/validation/base/config_classes.py`, `src/core/result_types/` | Modified/New typed results |
| `src/simulation/{monte_carlo_engine,gpu_backend}.py`, `src/simulation/calibration/` | Modified |

## Size forecast (delivery decided at the tasks review-workload guard)

| Work unit | Production lines |
|---|---|
| Prerequisites | 40-80 |
| Panel L1 | 350-550 |
| Panel L2 | 200-350 |
| L3 re-opt + causality guard + L4/L5 readers | 200-350 |
| GPU batching (no statistical dependency) | 150-350 |
| **Total** | **≈940-1,680 — exceeds the 800-line single-pr budget** |

## Risks

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| Raw log-return sum in batched L1 | Med | Reuse `PortfolioReturnSeriesProducer` formula; equality test vs `PanelObjective.evaluate` |
| Look-ahead via L1-selected θ in OOS | Med | Binding rule above; test that θ̂_w depends only on TRAIN |
| Uneven replicate invalidation by min-trades gate | Med | Explicit trap test; attrition guard |
| Seed not shared across assets and grid | Med | One draw per replicate, asserted on index arrays |
| GPU/CPU divergence | Low | Parity assertion, float64 |

## Rollback Plan

Panel-only additions behind the universe dispatch; `git revert` per slice, newest first. Algorithm-token
bump prevents stale cache reuse. The prerequisite raise is revertable independently.

## Dependencies

Merged `portfolio-scanner-validation` (panel L3/L4/L5, `generate_portfolio_permutation_batch`, N6 panel).

## Success Criteria

- [x] Size: no-edge N6 panels, ρ ∈ {0, 0.5, 0.9}, P ≥ 36, full L1→L4 with per-window re-selection,
      ≥200 histories — L2 and L4 rejection rates at α inside a Clopper-Pearson interval. _(D.30 (final) and C.15 (interim); results in apply-progress.md)_
- [x] Power: common-factor known-edge panel — L4 rejection rate reported (not gated). _(D.32, reported only (L4 48/200))_
- [x] A crashing or never-trading grid combo raises; never enters as a zero column. _(A.1-A.4, B1.9; never-trading combos are gated to `-inf`, not raised (Contradiction C1))_
- [x] Causality guard passes on causal strategies, fails on a deliberately non-causal test strategy. _(D.11-D.15)_
- [x] L4 observed statistic equals L3 pooled bit-for-bit; buy-and-hold telescoping invariance holds. _(D.18-D.19 (bit-for-bit) and C.12 (telescoping, measured form recorded in Deviation 2 of Slice C))_
- [x] `tests/integration/test_single_asset_regression.py` byte-identical. _(D.33, re-run in Slice F.4)_
- [x] Traps tested: argmax ties by grid order; uneven min-trades invalidation; shared seed across
      assets and grid; cache token bumped. _(B2.5 (ties), C.5-C.7 (uneven invalidation), C.3-C.4 (shared seed), D.28-D.29 and Slice A/B1 tokens (cache))_
- [x] CPU/GPU parity asserted on every batched path. _(E.10-E.11 (kernel and Layer 2, 1.9e-15 max))_

## Proposal question round (for user review; design is ratified)

1. L5 under the θ̂_w rule: size on the pooled OOS stream built from per-window θ̂_w (assumed), or another reading?
2. Report headline for L1: show the best θ and diagnostics without any verdict label (assumed)?
3. Power study: is a reported-only rejection rate enough, or do you want a minimum power target recorded?

### Resolutions (user, 2026-09-22)

All three assumptions accepted:

1. L5 sizes on the pooled OOS stream built from the per-window θ̂_w.
2. The L1 report shows the best θ and the diagnostics with no verdict label; L1 is not a gate.
3. Power is reported only; no minimum power target is recorded.
