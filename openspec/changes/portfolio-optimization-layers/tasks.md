# Tasks: Panel optimization layers (L1/L2), per-window re-optimization, GPU batching

> Scope note: this change ships as **6 chained work units in slice order** (design §11: A
> Prerequisites → B1 Evaluator → B2 Panel L1 → C Panel L2 → D L3 re-opt + L4/L5 → E GPU +
> Besag-Clifford), plus a docs/gate closer (F). Design's own total (≈1,090-1,630 production
> lines) exceeds this session's 800-line single-pr budget at every point in the range, so the
> **530-word tasks-artifact budget is exempted** for the same reason the archived
> `portfolio-scanner-validation` change exempted it: exclusive file ownership per slice IS the
> coordination contract for a change this size. Strict TDD is binding (project CLAUDE.md): every
> behavioral task starts from a RED assertion against a spec scenario, a calibration measurement,
> or a byte-identical regression fixture — never against the embedded implementation.

## Review Workload Forecast

| Slice | Production lines (design §11) | Test lines (estimate, separate — never counted against budget) |
|---|---|---|
| A Prerequisites | 60-100 | ~120-180 |
| B1 Evaluator | 220-300 | ~250-350 |
| B2 Panel L1 | 180-260 | ~200-280 |
| C Panel L2 | 220-320 | ~220-300 |
| D L3 re-opt + L4/L5 | 230-330 | ~280-380 |
| E GPU + Besag-Clifford | 180-320 | ~180-260 |
| F Docs + gate | 0 (docs only) | 0 |
| **Total production** | **≈1,090-1,630** | **≈1,250-1,750 (separate, not budget-counted)** |

400-line budget risk: High
Chained PRs recommended: Yes
Chain strategy: n/a — single PR
Decision needed before apply: No — RESOLVED (user, 2026-09-22): `size:exception` approved; delivered as ONE PR (delivery_strategy=exception-ok). Slices stay as internal work units/commits, not separate PRs.

The session's actual ceiling is **800** production lines (SESSION PREFLIGHT), not the skill's
generic 400 — even the LOW end of the design's own estimate (≈1,090) exceeds 800 by ~36%, and the
high end (≈1,630) is over double. `delivery_strategy=single-pr` means, per the review-workload
guard, the orchestrator MUST require an explicit `size:exception` before apply if it stays a single
PR — but a single 1,090+ line PR is not a reasonable review unit regardless of exception status.
**Recommendation to the user**: switch to `stacked-to-main`, one PR per slice, in table order
(A→B1→B2→C→D→E→F), mirroring the precedent's successful pattern
(`archive/2026-09-20-portfolio-scanner-validation/tasks.md`). `Chain strategy: pending` until the
user confirms `stacked-to-main` vs. `feature-branch-chain` vs. accepting `size:exception` on fewer,
larger PRs.

### Suggested Work Units

| Unit | Goal | PR | Focused test command | Runtime harness | Rollback boundary |
|---|---|---|---|---|---|
| A | Prerequisites: batch-failure raise + gpu gating | PR 1 | `venv/bin/pytest tests/unit/test_strategies.py tests/unit/test_position_sizing.py tests/unit/test_strategy_validation_analysis_grids.py` | `venv/bin/pytest -m fast -n auto` | Additive error type + raise-instead-of-swallow only; `git revert` restores swallowing behavior, no other slice depends on the OLD behavior |
| B1 | Batched evaluator: `resolve_positions_batch`, accessors, `aggregate_cross_sectional`, `PanelGridEvaluator` | PR 2 | `venv/bin/pytest tests/unit/test_panel_grid_evaluator.py tests/unit/test_strategies.py tests/unit/test_backtest.py tests/unit/test_portfolio_return_series.py` | `venv/bin/pytest tests/integration/test_single_asset_regression.py` | New files/methods only, no existing dispatch touched; revert leaves `PanelObjective.evaluate` as the sole panel-eval path |
| B2 | Panel L1: grid optimizer, diagnostics, orchestrator wiring, `fixed_params` removal | PR 3 | `venv/bin/pytest tests/unit/test_optimization_layer.py tests/unit/test_config_classes.py tests/unit/test_orchestrator.py` | `venv/bin/pytest tests/integration/test_portfolio_pipeline.py` | `context.universe is not None` dispatch lock unchanged; revert removes panel L1 only, L3/L4/L5 keep working on whatever param source Slice D has landed |
| C | Panel L2: permutation re-search, seed, result type | PR 4 | `venv/bin/pytest tests/unit/test_permutation_layer.py tests/unit/test_wf_permutation_layer.py::TestDerivePanelL2Seed` | `venv/bin/pytest tests/unit/test_panel_optimizer_calibration_size.py -m calibration_fast` | Additive panel branch in `permutation_layer.py`; revert leaves Panel L1 (B2) fully functional standalone |
| D | L3 per-window re-opt, causality guard, L4/L5 readers, docstrings, `fixed_params` migration | PR 5 | `venv/bin/pytest tests/unit/test_walk_forward_layer.py tests/unit/test_wf_permutation_layer.py tests/unit/test_position_sizing_layer.py` | `venv/bin/pytest tests/integration/test_portfolio_pipeline.py tests/integration/test_single_asset_regression.py` | Largest, most load-bearing unit; revert requires re-verifying B2/C still pass without per-window selections (they degrade to their pre-D behavior, not a hard break) |
| E | GPU kernel + Besag-Clifford | PR 6 | `venv/bin/pytest tests/unit/test_panel_kernel.py tests/unit/test_permutation_layer.py::TestGPUParity` | `venv/bin/pytest tests/unit/test_panel_kernel.py -k gpu` (skipped, not failed, on a CPU-only host) | Pure performance unit with no statistical dependency on B2/C/D (design explore.md risk 3); revert leaves every prior slice's CPU-only correctness untouched |
| F | Docs + end-of-change gate | PR 7 (or folded into PR 5/6) | N/A (docs) | `venv/bin/pytest -m fast -n auto && venv/bin/pytest tests/integration/` | Docs-only; trivially revertible |

## Ownership manifest (exclusive per slice, mirrors the archived precedent's coordination contract)

| Slice | Exclusive source paths | Exclusive test paths |
|---|---|---|
| A | `src/core/strategies.py` (default + MA batch), `strategies/simple_ma_crossover.py`, `strategies/cvx_rsi_range/strategy/rsi_range_strategy.py`, `src/core/position_sizing.py` | `tests/unit/test_strategies.py`, `tests/unit/test_position_sizing.py`, `tests/unit/test_strategy_validation_analysis_grids.py` (new) |
| B1 | `src/core/strategies.py` (`resolve_positions_batch`), `src/core/backtest.py` (accessors), `src/core/portfolio_return_series.py` (`aggregate_cross_sectional`), `src/core/panel_grid_evaluator.py` (new) | `tests/unit/test_panel_grid_evaluator.py` (new), plus additions to `test_strategies.py` / `test_backtest.py` / `test_portfolio_return_series.py` |
| B2 | `src/core/validation/base/config_classes.py` (`PortfolioValidationConfig`), `src/core/validation/base/execution_context.py`, `src/core/validation/layers/optimization_layer.py`, `src/core/result_types/optimization_results.py`, `src/core/validation/orchestrator.py` (dependencies/`DESCRIPTIVE_PANEL_LAYERS`) | `tests/unit/test_optimization_layer.py`, `tests/unit/test_config_classes.py`, `tests/unit/test_orchestrator.py`, edits to `tests/integration/test_portfolio_pipeline.py` |
| C | `src/core/validation/layers/permutation_layer.py` (panel branch), `src/core/validation/layers/wf_permutation_layer.py` (`derive_panel_l2_seed`/`PANEL_L2_STREAM` only), `src/core/validation/results/permutation_results.py` | `tests/unit/test_permutation_layer.py`, `tests/unit/test_panel_optimizer_calibration_size.py` (new, interim) |
| D | `src/core/validation/layers/walk_forward_layer.py`, `src/core/validation/layers/wf_permutation_layer.py` (Layer 4 body, excl. C's seed helper), `src/core/validation/layers/position_sizing_layer.py`, `src/core/validation/base/config_classes.py` (docstring only) | `tests/unit/test_walk_forward_layer.py`, `tests/unit/test_wf_permutation_layer.py`, `tests/unit/test_position_sizing_layer.py`, `tests/integration/test_portfolio_pipeline.py`, `tests/unit/test_panel_optimizer_calibration_size.py` (final gate) |
| E | `src/core/panel_kernel.py` (new, xp-generic), `src/core/backtest.py` (`_matrix_backtest_core` kernel call), `src/core/portfolio_return_series.py` (xp-generic `aggregate_cross_sectional`), `src/simulation/resampling.py` (Besag-Clifford, new), `src/core/validation/base/config_classes.py` (`sequential_stop_h` field only) | `tests/unit/test_panel_kernel.py` (new) |
| F | `docs/STATISTICAL_FRAMEWORK.md`, `docs/FACTORY_RISKS.md`, `docs/OPEN_QUESTIONS.md` | none |

**Binding rule**: no file appears in two slices except where explicitly scoped above (e.g. C and D
both touch `wf_permutation_layer.py` but own disjoint regions). A slice needing a file outside its
manifest STOPS and escalates.

## Traceability legend

| Tag | Capability spec | Requirement | Count |
|---|---|---|---|
| `PEC1`, `PEC2` | `specs/execution-contract/spec.md` (delta) | Batch raises on failure; algo token bumped | 2 |
| `PSD1` | `specs/parameter-scope-declaration/spec.md` (delta) | PS1 on batched grid path | 1 |
| `VDG1`, `VDG2`, `VDG3` | `specs/validation-decision-gates/spec.md` (delta) | Panel L2 DG17-equiv; panel causality guard; L4 conditional | 3 |
| `SC-P1` | `specs/statistical-calibration/spec.md` (delta) | Panel optimizer size/power | 1 |
| `PVP-M1`, `PVP1..PVP6` | `specs/portfolio-validation-pipeline/spec.md` | 1 MODIFIED + 6 ADDED | 7 |
| `VT-P1` | `specs/validation-transparency/spec.md` (delta) | Panel L1 diagnostics labeled | 1 |
| `GP1..GP4` | `specs/gpu-execution-parity/spec.md` | Device gating; CPU parity; float64; sequential stopping | 4 |

All 19 requirements covered below.

## Known spec/design conflict — RESOLVED 2026-09-22 (gpu-execution-parity GP1 corrected to the ratified G1 design: only the new panel kernel is GPU-gated; the 4 engine sites stay CPU)

`specs/gpu-execution-parity/spec.md`'s `GP1` requirement text lists five sites that must gate on
`gpu_device_available()` and "MUST NOT hardcode `use_gpu=False`": the walk-forward `BootstrapEngine`
call, the two `wf_permutation` replicate calls, the `permutation_layer` replicate call, and the
panel L1/2 optimizer batch. `design.md` §7 (Contradiction G1, ratified 2026-09-22) explicitly keeps
the FIRST FOUR of those sites hardcoded CPU-only forever, because their randomness is drawn via
`cp.random` and gating them would change the RNG stream on a GPU host, breaking the byte-identical
single-asset regression requirement. Only the FIFTH item (the new panel L1/2 batch, which draws no
randomness of its own beyond what Slice C's host-side numpy RNG already produces) is actually gated.
Unlike `validation-transparency` and `portfolio-validation-pipeline`, this spec was **not** corrected
after design validation. Tasks below implement the ratified DESIGN, not GP1's literal text for the
four old sites (see task E.1). **This conflict needs a spec correction before or during apply** —
out of scope for this phase (`openspec/specs/` may not be modified here).

**Update 2026-10-01 (Slice F):** the paragraph above describes the spec as it read at planning time. As
checked in Slice F, `specs/gpu-execution-parity/spec.md` GP1 now reads as corrected: it gates only the
new panel Layer 1/2 batch kernel on `gpu_device_available()` and requires the four pre-existing
randomness-drawing engine sites to stay pinned to CPU. The statement that this spec was not corrected
is stale; no spec edit is pending.

## Definition of Done — every slice

1. `venv/bin/pytest -m fast -n auto` green plus the slice's own unit tests green.
2. `venv/bin/ruff check . && venv/bin/ruff format --check .` clean.
3. Calibration evidence attached where the slice produces it (C: interim L2 size; D: final L2+L4
   size plus power).
4. Adversarial dual-judge review passed on the PR (per project SDD convention).

---

## Slice A — Prerequisites

Design §8. Depends on `main`. Budget: 60-100 production lines.

- [x] A.1 RED `tests/unit/test_strategies.py`: a param combo whose `generate_signals()` raises inside
      the default `Strategy.generate_signals_batch` (`strategies.py:227-273`) propagates the
      exception — no all-zero column, no print-and-continue. `PEC1`
- [x] A.2 Add `ParameterCombinationError(ValueError)` (index, params, `from` cause) to
      `src/core/strategies.py`; make the default `generate_signals_batch` raise it instead of the
      `try/except Exception as e: print(...)` at `:269-271`. `PEC1`
- [x] A.3 RED same file: the `MovingAverageCrossStrategy` batch override (`:403-404`, `:423-425`,
      currently swallowing) raises `ParameterCombinationError` on a crashing combo. `PEC1`
- [x] A.4 Fix the MA override per A.3.
- [x] A.5 RED tests for `strategies/simple_ma_crossover.py`'s batch override (`:212-216`,
      `:230-235`): a crashing combo raises, not swallowed. `PEC1`
- [x] A.6 Fix `strategies/simple_ma_crossover.py` per A.5.
- [x] A.7 RED tests for `strategies/cvx_rsi_range/strategy/rsi_range_strategy.py`'s batch override
      (`:301-304`, `:313-318`, `:369-372`, `:430-433`): (a) a crashing combo raises; (b) an invalid
      `openness` value raises INSTEAD of silently substituting the default threshold (design
      Contradiction C4). `PEC1`
- [x] A.8 Fix `rsi_range_strategy.py` per A.7: remove the default-threshold substitution, raise
      `ParameterCombinationError` on invalid `openness` and on any other per-combo crash. `PEC1`
- [x] A.9 RED `tests/unit/test_position_sizing.py`: on a host where `gpu_device_available()` is
      `False`, `_gpu_matrix_optimized` never attempts `import cupy`, and dispatch at `:228-231`
      selects the CPU path.
- [x] A.10 Gate `position_sizing.py:710`'s `_gpu_matrix_optimized` on `gpu_device_available()`
      (`src/simulation/gpu_backend.py`); import `cp` at module top from `gpu_backend`; delete the
      `except ImportError` at `:856` (today it masks a CUDA-error crash on a cupy-installed,
      device-less host as if cupy were absent).
- [x] A.11 RED a fresh-interpreter import check (`subprocess` running
      `python -c "import src.core.position_sizing"` with no prior imports): no `ImportError` or
      circular-import failure from the new top-level `gpu_backend` import.
- [x] A.12 RED `tests/unit/test_strategy_validation_analysis_grids.py` (new): every
      `optimization_grid` declared under `strategies/*/config/strategy_config.json` (consumed by
      `src/scripts/strategy_validation_analysis.py::resolve_param_grid`) runs
      `generate_signals_batch` for every combo without raising, now that A.2/A.4/A.6/A.8 make
      failures loud.
- [x] A.13 If A.12 finds a bad combo, fix the offending strategy config's grid; if none found, this
      is a pure regression guard. RESULT: no bad combo found in any grid (built-ins or
      `cvx_rsi_range`) — pure regression guard, no grid edits needed.
- [x] A.14 Phase gate — Slice A: A.1-A.13 green, DoD 1-2.

## Slice B1 — Batched evaluator

Design §1-2. Depends on A. Budget: 220-300 production lines.

- [x] B1.1 RED `tests/unit/test_strategies.py`: `resolve_positions_batch(market, combos, allow_long,
      allow_short)` returns a (T,P) DataFrame whose column p equals `resolve_positions` computed
      independently for `combos[p]`, for all 5 built-in strategies (MovingAverageCross, Breakout,
      MeanReversion, RSIRange, SimpleMA). `PVP4`
- [x] B1.2 Implement `Strategy.resolve_positions_batch` in `src/core/strategies.py` beside
      `resolve_positions` (`:140-175`): `SIGNALS_ARE_EVENTS=True` uses `generate_signals_batch` +
      column-wise `events_to_positions`; `SIGNALS_ARE_EVENTS=False` uses per-combo
      `generate_holding_signals`, because `resolve_positions` never calls `generate_signals_batch`
      for that case (Contradiction C3). `PVP4`
- [x] B1.3 RED `tests/unit/test_backtest.py`: `Backtester.net_bar_returns_matrix()` returns the
      (T,P) columns cached by the last `_matrix_backtest_core` call; `Backtester.trade_counts()`
      equals `extract_trades(...).num_trades` per column (property test against `extract_trades`,
      not a re-derivation), including the trade still open at series end.
- [x] B1.4 Add `net_bar_returns_matrix()` and `trade_counts()` to `src/core/backtest.py` next to
      `net_bar_returns` (`:333-356`).
- [x] B1.5 RED `tests/unit/test_portfolio_return_series.py`: a pure `aggregate_cross_sectional`
      function reproduces today's `_all_bars`'s `@`-matrix output bar-for-bar on the SAME inputs,
      BEFORE the switch to ordered accumulation (regression before the extraction is trusted).
- [x] B1.6 Extract `aggregate_cross_sectional(per_asset_log_returns, weights) -> np.ndarray` as a
      pure function in `src/core/portfolio_return_series.py`: `log1p(Σ_i w_i·expm1(R_i))` via an
      ORDERED accumulation over assets (not `@`); make `_all_bars` (`:95-117`) delegate to it.
      Document the ≤1 ULP output shift versus the old `@` path (bumps `portfolio_return_series` to
      v2, task B1.15). `PVP4`
- [x] B1.7 RED `tests/unit/test_panel_grid_evaluator.py` (new): `PanelGridEvaluator.evaluate(grid)`
      produces, for EVERY θ in the grid and every one of the 5 built-in strategies, an objective
      value bit-identical (`==`, not `np.isclose`) to `PanelObjective.evaluate(θ)` called once per θ
      — the exact-equality anchor from design §2. `PVP4`
- [x] B1.8 RED same file: `PanelGridEvaluator`'s per-column trade count equals `Σ_i trade_counts_i`
      from B1.3/B1.4, matching `PanelObjective`'s own trade-count definition.
- [x] B1.9 RED same file: a combo that crashes inside `resolve_positions_batch` for one asset
      propagates `ParameterCombinationError` through `PanelGridEvaluator` (inherits Slice A's
      contract) — distinct from a combo that legitimately never trades (zero signal, no crash),
      which is gated to `-inf` and counted in `n_gated_out`, never raised (Contradiction C1). `PEC1`
- [x] B1.10 RED same file: a grid containing a per-asset-scoped parameter override is rejected at
      `PanelParameterGrid.from_param_grid` construction, before any compute. `PSD1`
- [x] B1.11 Create `src/core/panel_grid_evaluator.py` (NEW, sibling of `portfolio_objective.py`,
      imports no validation module): `PanelParameterGrid`, `PanelGridEvaluator`, `PanelGridEvaluation`.
      Per asset in symbol order: `resolve_positions_batch` (B1.2) → ONE `_matrix_backtest_core` call
      (B1.4's accessors) → combine via `aggregate_cross_sectional` (B1.6); N core calls total, never
      P×N; one `Backtester` reused sequentially per asset. Make `_reject_per_asset_scope`
      (`portfolio_objective.py:44-57`) public and call it from `from_param_grid`; each combo is also
      validated through `strategy_class(combo)`, collecting every invalid combo into ONE raised
      `ParameterCombinationError` before any compute; DG22 gates never-trading combos to `-inf` per
      B1.9. `PVP4` `PSD1` `PEC1`
- [x] B1.12 RED same file: grid iteration order is `itertools.product` over the param dict's
      insertion order (matches `optimization.py:248-252`) — pinned with a fixture whose insertion
      order differs from sorted order.
- [x] B1.13 RED same file: gating a combo to `-inf` for having zero trades — as opposed to a code
      crash — never raises, only reduces the column's objective and increments `n_gated_out`
      (Contradiction C1, negative case complementing B1.9).
- [x] B1.14 Register `signals_batch_contract v1`, `panel_grid_evaluator v1`,
      `portfolio_return_series v1→v2` via `register_algo_token()` from the modules that own them
      (never editing `algo_registry.py` directly). `PEC2`
- [x] B1.15 RED `tests/integration/test_single_asset_regression.py` (existing): re-run after B1.6's
      accumulation-order change; unchanged (single-asset path never calls `resolve_positions_batch`
      / `PanelGridEvaluator`). `PVP6`
- [x] B1.16 Phase gate — Slice B1: B1.1-B1.15 green, DoD 1-2, `test_single_asset_regression.py`
      byte-identical.

## Slice B2 — Panel Layer 1

Design §3. Depends on B1. Budget: 180-260 production lines.

- [x] B2.1 RED `tests/unit/test_config_classes.py`: `PortfolioValidationConfig` has no `fixed_params`
      field; it has `param_grid: Dict[str, List[Any]]` (required) and
      `objective: MetricType = MetricType.TOTAL_RETURN`; any objective other than `TOTAL_RETURN`
      over `ALL_BARS` raises.
- [x] B2.2 Remove `fixed_params` from `PortfolioValidationConfig` (`config_classes.py:171-187`), add
      `param_grid`/`objective` per B2.1. No alias field is kept.
- [x] B2.3 RED (execution-context test module): `LayerExecutionContext.get_insample_universe()`
      returns `universe.slice_by_index(insample_start, insample_end)`; raises if
      `len(universe.index) != data_boundaries["total_rows"]`.
- [x] B2.4 Implement `get_insample_universe()` per B2.3.
- [x] B2.5 RED `tests/unit/test_optimization_layer.py`: with 2 admissible and 1 gated-to-`-inf`
      combo, argmax picks the lowest grid index among ties; `np.isfinite(values).any()` is checked
      before argmax; a grid with zero admissible combos raises `PanelAdmissionRefusedError`. `PVP1`
- [x] B2.6 Add the panel dispatch branch to `OptimizationLayer._execute_layer`
      (`optimization_layer.py:45`): builds `PanelParameterGrid` from `config.param_grid`, runs
      `PanelGridEvaluator` (B1) on `context.get_insample_universe()`, applies the DG22 gate
      (`max(2, compute_portfolio_min_trades(slice))`), argmax with B2.5's tie rule. `PVP1`
- [x] B2.7 RED same file: the selected θ, re-evaluated through `PanelObjective.evaluate` (the
      runtime oracle), matches the grid-selected total return and trade count; a deliberately
      mismatched fixture raises.
- [x] B2.8 Wire B2.7's runtime-oracle cross-check into the panel branch.
- [x] B2.9 RED same file: `PanelSelectionDiagnostics.dsr` and `.n_eff` are both computed on the SAME
      basis (per-bar, non-annualized, portfolio `ALL_BARS` returns) and both carry that basis as an
      explicit unit label; `n_eff` reuses the T-1 assert from `optimization.py:636`. `VT-P1`
- [x] B2.10 Create `PanelOptimizationLayerResult`/`PanelSelectionDiagnostics` in
      `src/core/result_types/optimization_results.py`: `best_params`, `best_objective` (log), grid,
      `n_admissible`, `n_gated_out`, `min_trades_threshold`, `dsr`/`n_eff`
      (`metrics.py:512`/`622`)/`mbl_years` (`metrics.py:581`) per B2.9 — no verdict field. `PVP1`
      `VT-P1`
- [x] B2.11 RED same file: when `config.objective != MetricType.SHARPE_RATIO`, the result discloses
      that `dsr` describes an argmax-Sharpe selection, not the actual configured selection. `VT-P1`
- [x] B2.12 Wire B2.11's disclosure onto `PanelOptimizationLayerResult`.
- [x] B2.13 RED `tests/unit/test_orchestrator.py`: panel dependencies resolve to `{1: [], 2: [1],
      3: [], 4: [3], 5: [3]}`; panel Layer 1 is registered in `DESCRIPTIVE_PANEL_LAYERS`.
- [x] B2.14 Update `src/core/validation/orchestrator.py` (`:230-238`) per B2.13.
- [x] B2.15 RED `tests/integration/test_portfolio_pipeline.py`: plant a fake `layer_1_optimization`
      entry in `memory_cache` before running panel L3, assert L3's pooled OOS stream is
      byte-identical to a run where L1 never executed (interim — L3 still reads its pre-Slice-D
      parameter source at this point; extended to L4/L5 in Slice D). `PVP1`
- [x] B2.16 Retire the assertion at `tests/integration/test_portfolio_pipeline.py:87`
      (`test_layer_1_is_never_invoked_on_the_panel_path`), replaced by B2.15's
      `test_panel_oos_layers_never_read_layer_1`, per design §10.
- [x] B2.17 RED: a completed `PanelOptimizationLayerResult` carries no PASS/FAIL field when
      serialized/rendered. `PVP1`
- [x] B2.18 Phase gate — Slice B2: B2.1-B2.17 green, DoD 1-2.

## Slice C — Panel Layer 2

Design §4. Depends on B2. Budget: 220-320 production lines.

- [x] C.1 RED `tests/unit/test_wf_permutation_layer.py::TestDerivePanelL2Seed`:
      `derive_panel_l2_seed(root, r)` uses `SeedSequence(root, spawn_key=(PANEL_L2_STREAM, r))` with
      `PANEL_L2_STREAM = 2**32-1`, and never collides with any `(window, r)` key
      `derive_permutation_seed` can produce for L4.
- [x] C.2 Add `derive_panel_l2_seed`/`PANEL_L2_STREAM` beside `derive_permutation_seed`
      (`wf_permutation_layer.py:240-259`).
- [x] C.3 RED `tests/unit/test_permutation_layer.py`: for a replicate with N assets and P grid
      columns, the SAME permutation index array from
      `generate_portfolio_permutation_batch(..., n_permutations=1, scheme=TIME_ALIGNED_JOINT,
      seed=derive_panel_l2_seed(root, r))` is applied to every asset AND every grid column (one
      shared draw). `VDG1`
- [x] C.4 Add the panel branch to `PermutationLayer._execute_layer` (`:~330-460`): per replicate r,
      one `generate_portfolio_permutation_batch` call (C.2/C.3), run `PanelGridEvaluator.evaluate`
      (B1) over the FULL grid (never reduced), statistic = max over admissible θ. `VDG1`
- [x] C.5 RED same file: a replicate where the panel min-trades gate invalidates one asset's column
      contributes to `MAX_INVALID_PERMUTATION_FRACTION`'s attrition count exactly like a fully
      invalid replicate. `VDG1`
- [x] C.6 RED same file: a replicate with zero admissible θ becomes `NaN` (never `0` or `-inf`).
- [x] C.7 Wire C.5/C.6's invalid-replicate accounting, reusing `MAX_INVALID_PERMUTATION_FRACTION`
      (`:33`) and the degenerate-null guard (`:456`) as-is. `VDG1`
- [x] C.8 RED same file: `resampling_p_value(observed=L1.best_objective, null, GREATER,
      n_attempted=R)` is called unmodified from the existing primitive.
- [x] C.9 Wire C.8's p-value call into the panel branch (`:435-437` pattern).
- [x] C.10 RED same file: two grid columns tied at max_θ resolve via the SAME deterministic rule as
      B2.5 (lowest grid index), independent of iteration order. `VDG1`
- [x] C.11 Reuse B2.5/B2.6's tie rule inside the panel L2 loop (no second implementation).
- [x] C.12 RED same file: per-asset buy-and-hold total-return telescoping invariance (established by
      the merged scanner change's SC12 study) still holds unchanged under the panel L2 grid-based
      statistic — regression only, not new implementation.
- [x] C.13 Create `PortfolioPermutationEvidence`/`PortfolioPermutationLayerResult` panel fields in
      `src/core/validation/results/permutation_results.py` (scheme, shared-draw digest per
      replicate, grid size, degenerate-null flag).
- [x] C.14 Bump the algo token covering panel L2 re-optimization into the `config_hash` (§9). `PEC2`
- [x] C.15 RED `tests/unit/test_panel_optimizer_calibration_size.py` (NEW file — mirrors the
      established pattern in the already-merged `tests/unit/test_panel_calibration_size.py`: real
      machinery, Clopper-Pearson, `CALIBRATION_FAST` tier, never asserted by principle; do NOT edit
      that file, it is Slice-1-of-the-archived-change's exclusive ownership): on a no-edge N6 panel
      at ρ=0.5, P≥36, ≥200 histories, run L1→L2 only (L3/L4 not required at this slice), Layer 2's
      rejection rate at α lies inside the Clopper-Pearson interval — interim measurement; the final
      L2+L4-with-per-window-re-selection gate is Slice D's D.28. `SC-P1`
- [x] C.16 Extend the calibration harness (`src/simulation/calibration/`) as needed for C.15,
      reusing `N6PanelOHLCAdapter`/`null_generators.n6_asset_panel` at ρ∈{0,0.5,0.9}, P≥36, ≥200
      histories.
- [x] C.17 Phase gate — Slice C: C.1-C.16 green, DoD 1-3 (C.15 attached as interim evidence).

## Slice D — L3 per-window re-optimization, causality guard, L4/L5 readers

Design §5-6. Depends on B1 (config/orchestrator surface shared with B2 — sequence after B2; suggested
linear chain also sequences it after C). Budget: 230-330 production lines.

- [x] D.1 RED `tests/unit/test_walk_forward_layer.py`: for each window,
      `selection_w = argmax(PanelGridEvaluator.evaluate(universe.slice(train_start, train_end)))`
      depends ONLY on bars inside `[train_start, train_end)` — a perturbation test alters bars ≥
      `oos_start` and asserts every θ̂_w is unchanged. `PVP-M1`
- [x] D.2 RED same file: window construction still sets `train_end == oos_start`
      (`panel_windows.py:100-101`, no purge/embargo gap inserted) after the re-optimization change —
      `purge_bars()` remains unused/dead on this path, per the corrected spec (purge belongs to the
      out-of-scope B7 opt-in mode). `PVP-M1`
- [x] D.3 RED same file: the existing per-asset (uniformly-sized) warm-up before OOS start is
      unaffected by the re-optimization change — regression only, no new warm-up mechanism is built
      (per-asset lookback declaration is out of scope). `PVP-M1`
- [x] D.4 Replace the single pre-loop `PanelObjective(...).evaluate(fixed_params)` admission gate +
      one `strategy_class(fixed_params)` instantiation (`walk_forward_layer.py:264-292`) with the
      per-window loop from D.1: DG22 computed on each window's TRAIN span, B2.5's tie rule. A window
      with no admissible θ becomes `PanelWindowSelection(admitted=False)`. `PVP-M1`
- [x] D.5 RED same file: if zero windows are admitted, `PanelAdmissionRefusedError` is raised.
- [x] D.6 Wire D.5's all-windows-rejected raise.
- [x] D.7 RED same file: a non-admitted window is symmetrically excluded from the L3 pooled stream,
      the L4 observed/null sums, and L5.
- [x] D.8 Replace `_panel_fixed_params` with `_panel_window_selections: Dict[int,
      PanelWindowSelection]` (panel analogue of `_optimization_cache`); `_panel_allow_long/short`
      read `strategy_class.ALLOW_*` directly. Add `_panel_oos_decided_positions: Dict[int, Dict[str,
      pd.Series]]` holding θ̂_w positions for `[oos_start, oos_end)`. `PVP-M1`
- [x] D.9 RED same file: with INCREMENTAL windows (train_start=0 for every window), prefix reuse
      (`resolve_positions_batch` run once per asset over the full history, each window reading rows
      `[0, train_end)`) produces the SAME per-window selections as running `PanelGridEvaluator` cold
      on each window's slice independently.
- [x] D.10 Implement INCREMENTAL prefix reuse per D.9; FIXED windows always run cold (no reuse), per
      design §6.
- [x] D.11 RED same file: before trusting prefix reuse on a non-built-in strategy, the evaluator
      checks `full[0:b] == cold([0,b))` for all assets and θ at the first window's boundary `b`; a
      mismatch raises `PanelCausalityViolationError` and refuses BOTH the reuse and the run.
- [x] D.12 Wire D.11's causal-audit prefix check.
- [x] D.13 RED same file: a deliberately non-causal test strategy (signal at bar t depends on bar
      t+1) makes the 1-bar-extension guard raise `PanelCausalityViolationError`; the same strategy
      made causal (offending shift removed) passes. `VDG2`
- [x] D.14 Add `PanelCausalityViolationError` beside `PanelAdmissionRefusedError` (`:173-180`); port
      the 1-bar-extension check (`:689-707`) into `_score_panel_window` (`:428`): when `oos_end < n`
      and `enable_causality_check`, extend the warm slice by one bar, re-run
      `resolve_universe_positions`, compare per asset, raise on mismatch. `VDG2`
- [x] D.15 RED same file: for a causal strategy, altering bars ≥ `oos_start` never changes θ̂_w with
      the causality guard active (combined leak-argument test, design §5).
- [x] D.16 RED `tests/unit/test_wf_permutation_layer.py`: Layer 4 instantiates the strategy PER
      WINDOW from `_panel_window_selections[period_idx].params`; a non-admitted window is skipped
      entirely. `VDG3` `PVP2`
- [x] D.17 Rewire `wf_permutation_layer.py` (`:318`, `:339`) per D.16: drop the single up-front
      `_panel_fixed_params` read; no re-selection call happens inside the replicate loop (Layer 4
      stays conditional). `VDG3` `PVP2`
- [x] D.18 RED same file: Layer 4's observed criterion equals Layer 3's pooled OOS statistic
      bit-for-bit, for the same run. `PVP5`
- [x] D.19 Confirm D.18 holds by construction after D.17 (both read the same cache); add the
      bit-for-bit assertion as a permanent regression test. `PVP5`
- [x] D.20 RED `tests/unit/test_position_sizing_layer.py`: Layer 5's pooled OOS stream is the ordered
      concatenation of `_panel_oos_decided_positions` (D.8) in window order, with non-admitted
      windows contributing a flat segment. `PVP3`
- [x] D.21 Rewire `position_sizing_layer.py` (`:151`, `:164-174`) per D.20: consume
      `_panel_oos_decided_positions` instead of `_panel_fixed_params`; bootstrap stream stays L3's
      pooled cache. `PVP3`
- [x] D.22 RED `tests/integration/test_portfolio_pipeline.py` (extends B2.15/B2.16): planting a fake
      `layer_1_optimization` leaves L4's observed statistic AND L5's pooled stream unchanged too
      (full L1-never-read coverage across L3/L4/L5). `PVP1`
- [x] D.23 RED same file: on a full L1→L4 panel run, tracing the parameters used to score EVERY OOS
      window shows none originate from the full-history L1 selection. `PVP1`
- [x] D.24 RED `tests/unit/test_config_classes.py`: the `PortfolioValidationConfig` docstring
      documents `param_grid` as "the flat global grid searched by panel L1, every L2 replicate and
      every L3 TRAIN slice; PS1 applies" (docstring-content assertion pinning the rewrite).
- [x] D.25 Rewrite the `config_classes.py:175-179` docstring per D.24 and design §10.
- [x] D.26 Rewrite the `walk_forward_layer.py:250-252` docstring: θ̂_w is re-selected per window on
      TRAIN, DG22 applies per window, the causality guard runs, L1 is never read (design §10).
- [x] D.27 Repo-wide grep: no remaining reference to `fixed_params` on the panel path outside removed
      code; migrate every caller/fixture/test that constructed
      `PortfolioValidationConfig(fixed_params=...)` to `param_grid=...` — no compatibility alias.
- [x] D.28 Bump the persistent-cache algo token(s) covering panel per-window/per-replicate
      re-optimization (`panel_window_selection v1`) so pre-change panel cache entries miss. `PEC2`
- [x] D.29 RED a cache-token test: a panel cache entry computed under the pre-re-optimization scheme
      misses after D.28's bump and is recomputed. `PEC2`
- [x] D.30 RED `tests/unit/test_panel_optimizer_calibration_size.py` (from Slice C): full L1→L4
      pipeline with per-window re-selection, no-edge N6 panels at ρ∈{0,0.5,0.9}, P≥36, ≥200
      histories — Layer 2 AND Layer 4 rejection rates both lie inside the Clopper-Pearson interval
      at nominal α. `SC-P1`
- [x] D.31 Extend the calibration harness so D.30 exercises the real per-window `PanelGridEvaluator`
      selection end-to-end, reusing C.16's scaffolding.
- [x] D.32 Report-only power measurement: run a common-factor known-edge N6 panel through the same
      full pipeline, record Layer 4's rejection rate; assert nothing (no gate, no minimum target).
      `SC-P1`
- [x] D.33 RED `tests/integration/test_single_asset_regression.py`: re-confirm byte-identical after
      all Slice D changes. `PVP6`
- [x] D.34 Phase gate — Slice D: D.1-D.33 green, DoD 1-3 (D.30/D.32 evidence attached), D.33
      byte-identical.

## Slice E — GPU batching + Besag-Clifford

Design §7. Depends on C. Budget: 180-320 production lines.

> This slice does NOT gate the 4 pre-existing hardcoded `use_gpu=False` sites — see "Known
> spec/design conflict" above. It gates ONLY the new deterministic kernel used by Slice C's L2
> replicate loop.

- [x] E.1 RED a pinning test: forcing `gpu_device_available()` to return `True` does NOT change the
      RNG stream or engine dispatch at the 4 pre-existing sites (`walk_forward_layer.py`'s two
      `BootstrapEngine`/replicate calls, `permutation_layer.py`'s non-panel replicate call,
      `wf_permutation_layer.py`'s two replicate calls) — they remain hardcoded CPU per ratified
      design §7/G1. This documents the GP1-vs-design conflict; it does not implement GP1's literal
      text for these 4 sites. `GP1` (partial — see conflict note)
- [x] E.2 RED `tests/unit/test_panel_kernel.py` (new): the CPU (`xp=numpy`) kernel invocation
      produces output bit-identical to today's `_matrix_backtest_core` (`:268-297`) on a fixed
      fixture — extraction changes no numbers.
- [x] E.3 Extract the core P&L arithmetic of `_matrix_backtest_core` into a pure `xp`-generic kernel
      (`xp ∈ {numpy, cupy}`, optional leading replicate axis) in `src/core/panel_kernel.py` (new);
      `_matrix_backtest_core` calls it with `xp=numpy`. Positions live as int8, cast to float64 at
      the multiply.
- [x] E.4 RED same file: `aggregate_cross_sectional` and the `TOTAL_RETURN` reducer are also
      `xp`-generic and bit-identical to their pre-extraction CPU form.
- [x] E.5 Extend `aggregate_cross_sectional`/the reducer to be `xp`-generic per E.4.
- [x] E.6 RED same file: any cumulative log-return sum computed through the GPU path accumulates in
      float64, matching the CPU float64 result within float64 rounding error on a multi-year
      fixture. `GP3`
- [x] E.7 Ensure every accumulation in the kernel's GPU path runs in float64 per E.6. `GP3`
- [x] E.8 RED same file: gating for the NEW kernel's batched dispatch (panel L1/L2 loop only) uses
      `gpu_device_available()` — the only sanctioned probe — never an unguarded `import cupy`. `GP1`
      (new-site scenario, no conflict)
- [x] E.9 Wire Slice C's panel L2 replicate loop to dispatch the kernel with `xp=cupy` when
      `gpu_device_available()` is true, else `xp=numpy`; VRAM chunking:
      `bytes_per_replicate = N·T·P·(1+3·8)`, `chunk = floor(0.5·free_mem / bytes_per_replicate)`.
      `GP1`
- [x] E.10 RED same file: per replicate, `|max_gpu - max_cpu| <= 1e-12*max(1, |x|)` on the observed
      statistic, and reported p-values are identical between a CPU-only run and a GPU-enabled run on
      the same fixture. `GP2`
- [x] E.11 Assert E.10 as a permanent CPU/GPU parity regression test, run when a GPU device is
      present (skipped, not failed, when absent). `GP2`
- [x] E.12 RED same file: L1 and L3 selection (argmax identity) always run on CPU regardless of
      `gpu_device_available()`.
- [x] E.13 Enforce E.12 by construction (B2/D's argmax calls never pass through the xp-generic kernel
      dispatch).
- [x] E.14 RED `src/simulation/resampling.py` tests (new): replicates run in seed order; the loop
      stops at the first L with h valid exceedances and reports `p = h/L`; otherwise
      `p = (g+1)/(R+1)`; stopping early still returns a valid resampling p-value. `GP4`
- [x] E.15 Implement Besag-Clifford sequential stopping as a new sibling primitive in
      `src/simulation/resampling.py` per E.14; stateless per-replicate seeds make the first L
      replicates independent of R. `GP4`
- [x] E.16 RED same file: with Besag-Clifford stopping active, every attempted replicate still
      evaluates the FULL grid — the null side's grid is never shrunk relative to the observed
      statistic's full-grid search. `GP4`
- [x] E.17 Wire `PermutationLayerConfig.sequential_stop_h: Optional[int]` (opt-in) into Slice C's
      panel L2 loop, enforcing E.16 by construction; attrition counted on replicates attempted.
      `GP4`
- [x] E.18 RED same file: `sequential_stop_h=None` (default) reproduces today's fixed-`R`-replicate
      p-value computation unchanged.
- [x] E.19 Phase gate — Slice E: E.1-E.18 green, DoD 1-2, E.10/E.11 parity evidence attached (or
      explicitly skipped with a stated reason if no GPU device is present in the gating
      environment).

## Slice F — Docs and end-of-change gate

Depends on D, E. Budget: docs only (0 production lines counted). All three files below are
pre-existing Spanish-language project docs — write these updates in Spanish, matching each file's
established language; this constraint applies only to the doc files, not to this tasks.md artifact.

- [ ] F.1 Update `docs/STATISTICAL_FRAMEWORK.md`: add a panel L1/L2 section (grid optimizer, the
      DG17-equivalent permutation re-search, the causality guard, the per-window θ̂_w rule), mirroring
      the existing "Portafolio" section's style from the merged scanner change.
- [ ] F.2 Update `docs/FACTORY_RISKS.md` R6: distinguish "parameter-grid selection bias" (now
      measured for the panel path by Panel L2's full-grid permutation re-search, this change) from
      "position-sizing f-search selection bias" (R6's original subject, still open and unaffected) —
      do not merge the two into one closed risk.
- [ ] F.3 Review `docs/OPEN_QUESTIONS.md` for any item premised on "the panel path has no L1/L2" or
      "grid-selection bias is never measured" (proposal Intent); update that item's status without
      deleting its history.
- [ ] F.4 End-of-change gate: `venv/bin/pytest -m fast -n auto` AND the full
      `venv/bin/pytest tests/integration/` green; `venv/bin/ruff check . && venv/bin/ruff format
      --check .` clean; every checkbox in `proposal.md`'s Success Criteria verified against a task
      above and checked off; `tests/integration/test_single_asset_regression.py` and
      `tests/integration/test_portfolio_pipeline.py` both green.
