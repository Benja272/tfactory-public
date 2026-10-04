# Verify report: portfolio-optimization-layers

**Status: pass-with-warnings** (0 BLOCKING, 5 WARNING, 5 NOTE). Verified 2026-10-01 on branch
`feat/portfolio-optimization-layers` (34 commits over f57a6fd), Strict TDD active, artifact store hybrid.

## Gate outputs

| Command | Result |
|---|---|
| `venv/bin/pytest -m fast -n auto` | exit 0, 1863 passed, 252 warnings, 23.8 s |
| `venv/bin/ruff check .` | exit 0, all checks passed |
| `venv/bin/ruff format --check .` | exit 0, 249 files already formatted |
| `pytest tests/integration/test_single_asset_regression.py tests/integration/test_portfolio_pipeline.py -p no:cacheprovider` | exit 0, 8 passed, 10.8 s |
| GPU-gated tests (`-k "gpu or device"` in test_panel_kernel.py and test_permutation_layer.py), RTX 4060 present | 24 passed, 0 skipped |

Not re-run by instruction: full integration suite (apply-progress: 89 passed, 6 pre-existing failures; the two
`test_comprehensive_robustness_pipeline` failures also occur on f57a6fd) and the slow calibration studies (numbers
recorded in apply-progress C.15, D.30, D.32, Slice E).

## Completeness

`tasks.md`: 122 ticked, 0 unticked (slices A, B1, B2, C, D, E, F). Every slice has a real change behind it: new
`src/core/panel_grid_evaluator.py`, `src/core/panel_kernel.py`, `src/simulation/calibration/panel_optimizer_study.py`;
edits in all five layer files, `strategies.py`, `backtest.py`, `resampling.py`, config and result types.

## Requirement coverage (every requirement and scenario has a passing test)

Impl anchors are under `src/`, tests under `tests/`.

| Spec requirement / scenario | Implementation | Test |
|---|---|---|
| EC1 batch raises on crash | core/strategies.py:28 `ParameterCombinationError`, default batch plus MA/SimpleMA/RSIRange overrides | unit/test_strategies.py:349,364,378,404,415 |
| EC1 panel L1 inherits contract | core/panel_grid_evaluator.py:129 | unit/test_panel_grid_evaluator.py:170 |
| EC2 token bumped, stale entry misses | permutation_layer.py:89, walk_forward_layer.py:55, strategies.py:25, portfolio_return_series.py:32 | unit/test_walk_forward_layer.py:329,338; test_permutation_layer.py:643; test_strategies.py:508 |
| GP1 gating: no device, device used, same draws | core/panel_kernel.py, simulation/gpu_backend.py:38 | unit/test_panel_kernel.py:285-307,432; test_permutation_layer.py:690-722 |
| GP1 engine sites stay on CPU | walk_forward / wf_permutation / permutation layers | unit/test_panel_kernel.py:70-120 |
| GP2 CPU fallback parity | panel_kernel.py, `score_replicate_batch` (panel_grid_evaluator.py:224) | unit/test_panel_kernel.py:121-190,377-440; test_permutation_layer.py:722-796 |
| GP3 float64 on GPU | panel_kernel.py | unit/test_panel_kernel.py:225-284 |
| GP4 sequential stop valid; no null-side shrinking | simulation/resampling.py:172,191; permutation_layer.py:634 | unit/test_resampling_primitive.py:112-200; test_permutation_layer.py:797-935 |
| PS1 on batched grid | portfolio_objective.py:44 (public), grid constructor | unit/test_panel_grid_evaluator.py:204; test_config_classes.py |
| PVP per-asset warm-up | walk_forward_layer.py:632 | unit/test_walk_forward_layer.py:107 (uniform warm-up, see W3) |
| PVP contiguous windows, no TRAIN-to-OOS dependency | walk_forward_layer.py:494 | unit/test_walk_forward_layer.py:85-105,310-327 |
| PVP theta_w depends only on TRAIN | same | unit/test_walk_forward_layer.py:53-83 |
| PVP L1 non-gating, no verdict badge | optimization_layer.py:294,376; optimization_results.py | unit/test_optimization_layer.py:112-143; test_orchestrator.py:93 |
| PVP L1 output never reaches OOS | orchestrator dependencies | integration/test_portfolio_pipeline.py:109,137-158; unit/test_orchestrator.py:50,78 |
| PVP L4 conditional per window | wf_permutation_layer.py:326 | unit/test_wf_permutation_layer.py:522-552 |
| PVP L5 pooled stream from theta_w | position_sizing_layer.py:137 | unit/test_position_sizing_layer.py:276 |
| PVP batched equals reference aggregator | portfolio_return_series.py:35 | unit/test_panel_grid_evaluator.py:115-168; test_portfolio_return_series.py:239 |
| PVP L4 observed equals L3 pooled bitwise | wf_permutation_layer.py | unit/test_wf_permutation_layer.py:553 |
| PVP single-asset byte-identical | unchanged path | integration/test_single_asset_regression.py:44-95 (passed) |
| SC size holds (L2 and L4) | simulation/calibration/panel_optimizer_study.py | unit/test_panel_optimizer_calibration_size.py:155,278 (slow study, numbers in apply-progress) |
| SC power reported, not gated | same | unit/test_panel_optimizer_calibration_size.py:316 |
| VDG panel DG17: same procedure, shared draw | permutation_layer.py:634; wf_permutation_layer.py:272 | unit/test_permutation_layer.py:187-250; test_wf_permutation_layer.py:477-520 |
| VDG min-trades invalidation counts toward attrition | permutation_layer.py:634 | unit/test_permutation_layer.py:284-330 (see W1) |
| VDG tie-break deterministic | panel_grid_evaluator.py:107 | unit/test_permutation_layer.py:418-450; test_optimization_layer.py:79 |
| VDG causality guard (pass and raise) | walk_forward_layer.py:190,632 | unit/test_walk_forward_layer.py:284-308 |
| VDG L4 no re-selection in replicates | wf_permutation_layer.py:326 | unit/test_wf_permutation_layer.py:529-552 |
| VT labeled diagnostics, one basis | optimization_layer.py:376 | unit/test_optimization_layer.py:112-133 |
| VT non-Sharpe DSR caveat | optimization_layer.py:425, optimization_results.py:217 | unit/test_optimization_layer.py:143 |

The SC size scenario is covered by a slow study, not by the fast gate.

## Success criteria (proposal.md)

| Criterion | Evidence | Met |
|---|---|---|
| Size L2 and L4 inside Clopper-Pearson, rho 0/0.5/0.9, P >= 36, >= 200 histories | D.30: L2 10/3/5, L4 12/10/15 of 200 (D-006); C.15 interim | yes (recorded, not re-run) |
| Power reported, not gated | D.32: L2 47/200, L4 48/200; test_panel_optimizer_calibration_size.py:316 | yes |
| Crashing combo raises, never a zero column | test_strategies.py:349-415, evaluator test:170; never-trading is gated to -inf (Contradiction C1) | yes, documented reinterpretation |
| Causality guard passes causal, fails non-causal | test_walk_forward_layer.py:284-308 | yes |
| L4 observed == L3 pooled bit-for-bit; telescoping | test_wf_permutation_layer.py:553; test_permutation_layer.py:483 (measured form, C.12) | yes |
| Single-asset regression byte-identical | 8 passed in this run | yes |
| Traps: ties, uneven invalidation, shared seed, token | test_permutation_layer.py:418,284,187; token tests above | yes |
| CPU/GPU parity on every batched path | test_panel_kernel.py:432; test_permutation_layer.py:722 (1.9e-15 max; 24 GPU tests ran, none skipped) | yes |

## Hygiene

- **Attribution**: none in any message of `f57a6fd..HEAD`.
- **fixed_params**: absent from `src/` and `strategies/`. Remaining hits are the test asserting its removal.
- **Debug leftovers**: no TODO, FIXME or breakpoint. Prints in `walk_forward_layer.py:347,378,487` match the
  surrounding layer logging style; the calibration test prints its measurement summary. Acceptable.
- **CLAUDE.md on the diff**: typed results on new interfaces, no conditional imports beyond the cupy pattern in
  `gpu_backend.py:26`, no new bare `import cupy`. See N2 and N3 for the literal deviations.

## Findings

### BLOCKING

None.

### WARNING

- **W1. Spec keeps the pre-ratification C.5 reading.** `specs/validation-decision-gates/spec.md` (panel L2 requirement
  and the "Min-trades invalidation counts against attrition" scenario) says a replicate whose min-trades gate
  "invalidates one asset's column" counts as invalid. D-005 and design §4 ratified: invalid only when the
  portfolio-wide gate leaves zero admissible columns; there is no per-asset gate. The test
  (`tests/unit/test_permutation_layer.py:284`) pins the ratified reading, so spec text and test disagree.
- **W2. Besag-Clifford p-value formula contradicts the spec.** `specs/gpu-execution-parity/spec.md` requires "a valid
  `(b+1)/(m+1)` estimate". Design §7 and `src/simulation/resampling.py:191` report `h/L` on early stop, and
  `h/n_valid` when replicates fail (apply-progress Slice E deviation 6).
- **W3. Per-asset warm-up scenario is stronger than what was built.** The spec requires each asset's own warm-up of at
  least its lookback. The code uses one uniform warm-up (`min(oos_start, warmup_bars)`,
  `tests/unit/test_walk_forward_layer.py:107`). The per-asset lookback API is out of scope in the proposal, but no
  decision-log entry or spec text records the narrowing.
- **W4. Spec miscounts the pinned engine sites.** GP1 lists four randomness-drawing sites. The code and
  `tests/unit/test_panel_kernel.py:76` pin six literal `use_gpu=False` calls (walk-forward 2, wf_permutation 2,
  permutation 2, including panel L2's own permutation engine). Apply-progress Slice E deviation 7 records it; the
  spec does not.
- **W5. Ratified additions are absent from the spec.** Near-tie CPU re-score within 1e-12, the {-1,0,1} int8 position
  refusal (D-007) and the L4 stitching fix (D-006) have tests but no spec requirement. The re-score guarantee rests
  on a measured parity bound that CPU-only CI cannot re-verify (design §7 notes this).

### NOTE

- **N1.** `apply-progress.md` lines 3-13 ("Checkpoint (shutdown wrap-up)") still say slices B2-F are not started. It
  contradicts the DONE sections below it.
- **N2.** New modules use relative imports (`panel_grid_evaluator.py`, `panel_kernel.py`, layer files). CLAUDE.md says
  no relative imports, but every pre-existing sibling module does the same.
- **N3.** `tests/unit/test_walk_forward_layer.py:341` defines a function inside a test function. `Dict[str, Any]`
  appears on `PanelParameterGrid.combos` and `PanelOptimizationLayerResult.best_params`, matching the pre-existing
  strategy-params convention.
- **N4.** Design §3 says panel L1 is descriptive via `DESCRIPTIVE_PANEL_LAYERS`. The tuple stays `(3,)` and L1 resolves
  to DESCRIPTIVE through status resolution (`src/core/validation/orchestrator.py:994-1001`,
  `tests/unit/test_orchestrator.py:93`). Behavior matches the spec; the design sentence is stale.
- **N5.** D.30 used 5 assets x 240 bars x 3 windows (Slice D deviation 3); P >= 36 and >= 200 histories hold. The D-006
  carried concern stands: any panel L4 verdict on a log-space universe before 60724df is suspect.

## Ratified deviations and where they are documented

| Deviation | Decision | Spec text | Design text |
|---|---|---|---|
| C.5: invalid replicate means zero admissible columns | D-005, apply-progress C dev 1 | contradicts (W1) | design §4, consistent |
| C.12: telescoping holds per asset, not for the grid statistic | D-005, apply-progress C dev 2 | not stated | proposal criterion note only |
| Global `panel_l2_replicate_search` token | D-005 | n/a | design §9, listed |
| L4 stitching fix 60724df | D-006, apply-progress D dev 1 | absent (W5) | not in design; docs/STATISTICAL_FRAMEWORK.md covers it |
| Never-trading combo gated, not raised (C1) | design resolutions | proposal criterion annotated | design Contradictions C1 |
| Near-tie CPU re-score | D-007 | absent (W5) | design §7 |
| int8 position refusal | D-007, apply-progress E dev 3 | absent (W5) | not in design |
| Besag-Clifford guard fix 6736c85, `h/n_valid` | D-007, apply-progress E dev 6 | contradicts (W2) | design §7 states `h/L` |
| Six pinned engine sites, not four | apply-progress E dev 7 | contradicts (W4) | design §7 |
| GP1: only the new kernel is GPU-gated (G1) | design resolution 2026-09-22 | corrected, consistent | design §7 |

## Verdict

Implementation is complete, every spec scenario has a passing test, and all gates are green. No blocker. The five
warnings are spec-text drift to reconcile in the change artifacts before archive.

### Reconciliation after verify

- **W1**: the panel L2 requirement and scenario now say a replicate is invalid only when the portfolio-wide
  min-trades gate leaves zero admissible columns (D-005); a counter-scenario was added.
- **W2**: `gpu-execution-parity` states both Besag-Clifford branches as implemented: stopped gives `h / L_valid`
  (invalid replicates leave the denominator, stay in `n_attempted`), not stopped gives the fixed-R
  `(b + 1) / (m + 1)` of `resampling_p_value`. Design §7 corrected from `h/L` to `h/L_valid`.
- **W3**: the warm-up scenario is narrowed to one uniform length, `min(oos_start, warmup_bars)`; recorded as D-008.
- **W4**: GP1 now says six pinned sites and lists them by file:line (walk_forward 454, 1134; wf_permutation 368,
  689; permutation 412, 677).
- **W5**: added requirements with one scenario each: near-tie CPU re-score and Layer 4 stitching in the observed
  space (`validation-decision-gates`), int8 position refusal (`gpu-execution-parity`).
- **N1**: apply-progress opening checkpoint replaced by a status pointer.
- **N3**: the closure in `tests/unit/test_walk_forward_layer.py` was hoisted to a module-level helper.
- **N4**: design §3 now names status resolution (`orchestrator.py:994-1001`) as the mechanism.
- N2 and N5 unchanged (documented, no action).
