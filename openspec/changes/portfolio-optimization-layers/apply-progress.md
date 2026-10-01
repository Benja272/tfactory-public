# Apply progress: portfolio-optimization-layers

## Checkpoint (shutdown wrap-up)

Working tree is clean — nothing uncommitted, nothing mid-RED. HEAD is `1ddda30` on
`feat/portfolio-optimization-layers` in the `pol` worktree. Per-task status:

- Slice A (A.1-A.14): **all done**, all committed (see below).
- Slice B1 (B1.1-B1.16): **all done**, all committed (see below).
- Slice B2-F: **not started**.

Resume from: **B2.1** (`tests/unit/test_config_classes.py`: `PortfolioValidationConfig` has
no `fixed_params` field — design.md §3).

## Slice A — Prerequisites (DONE)

Tasks A.1-A.14 complete (see `tasks.md`, all checked). Strict TDD followed: every
behavioral change was preceded by a RED test observed failing before the fix, then GREEN
after.

### What changed

- `src/core/strategies.py`: added `ParameterCombinationError(ValueError)` (`index`,
  `params`, `from cause`). The default `Strategy.generate_signals_batch` and the
  `MovingAverageCrossStrategy` override now raise it instead of printing and leaving an
  all-zero column.
- `strategies/simple_ma_crossover.py`: `generate_signals_batch`'s invalid
  `fast_period >= slow_period` combo and its outer `except` now raise
  `ParameterCombinationError` instead of returning an all-zero/empty column.
- `strategies/cvx_rsi_range/strategy/rsi_range_strategy.py`: `generate_signals_batch`'s
  four swallow points (RSI precompute, threshold precompute, frequency precompute, final
  per-combo except) now raise `ParameterCombinationError`. The invalid-`openness`
  default-threshold substitution `(30, 70)` (design Contradiction C4) is removed — an
  invalid `openness` now raises instead of silently using default thresholds.
- `src/core/position_sizing.py`: GPU dispatch (`n_combinations > 1000`) now also requires
  `gpu_device_available()` before calling `_gpu_matrix_optimized`. `cp` is imported once
  at module top from `src.simulation.gpu_backend` (single source of truth); the local
  `import cupy as cp` inside `_gpu_matrix_optimized` and its wrapping
  `try/except ImportError` CPU fallback are removed — a cupy-installed, device-less host
  can no longer reach this function at all (dispatch already refused it), so a real CUDA
  error there is no longer masked as "cupy not available."
- New test file `tests/unit/test_strategy_validation_analysis_grids.py`: parametrized
  regression guard — every `optimization_grid` (the 3 built-ins in
  `get_default_strategies()` plus `cvx_rsi_range`'s `strategy_config.json`) runs
  `generate_signals_batch` for every combo without raising. Result: **no bad combo found**
  in any existing grid; A.13 is satisfied as a pure regression guard, no grid edited.

### Deviations from tasks.md (both documented, neither changes behavior)

1. `strategies/simple_ma_crossover.py`'s `SimpleMAStrategy` has no
   `generate_holding_signals` implementation and so cannot be instantiated at all (the
   ABC forbids it) — a pre-existing bug, out of Slice A's stated scope (raise-on-crash
   only). Worked around in the test with a minimal test-local subclass that supplies the
   missing abstract method so the REAL `generate_signals_batch` under test still runs
   unmodified. Flagged as a risk below; not fixed here (not in tasks.md, not owned by
   PEC1's contract).
2. `ParameterCombinationError.__init__` accepts `index: Optional[int]`, not `int`. Three
   of `rsi_range_strategy.py`'s four swallow points (RSI precompute, threshold precompute,
   frequency precompute) fail on a *shared, per-unique-value* precomputation loop (keyed
   by `rsi_period`/`openness`/`frequency_lookback`, not by a combo index), so there is no
   single combo index to attach — `index=None` with the offending sub-dict in `params` is
   used there instead. The fourth point (the outer per-combo loop) always has a real
   integer index.

### Verification

- Focused: `venv/bin/pytest tests/unit/test_strategies.py tests/unit/test_position_sizing.py tests/unit/test_strategy_validation_analysis_grids.py` — 51 passed (19 + 28 + 4).
- Fast gate: `venv/bin/pytest -m fast -n auto` — 1677 passed (baseline 1664 + 13 new tests), 0 failed.
- `venv/bin/ruff check .` — all checks passed (repo-wide).
- `venv/bin/ruff format --check .` — 238 files already formatted (repo-wide, after
  reformatting `position_sizing.py`'s one line-length reflow from the dedent).

### Commits

- `fix(strategies): raise ParameterCombinationError instead of swallowing batch failures`
- `fix(core): gate GPU matrix dispatch in position_sizing on gpu_device_available()`
- `test(strategies): add regression guard for every declared optimization grid`
- `docs(openspec): tick Slice A tasks and record apply progress`

## Slice B1 — Batched evaluator (DONE)

Tasks B1.1-B1.16 complete (see `tasks.md`, all checked). Strict TDD followed for every
behavioral task: a RED test was observed failing (either against the not-yet-existing
production code, or — for `panel_grid_evaluator.py`, written whole in one pass because its
pieces are interdependent — by temporarily moving the finished module aside, confirming
`ModuleNotFoundError`, then restoring it) before each GREEN.

### What changed

- `src/core/strategies.py`: added `Strategy.resolve_positions_batch(data, param_combinations,
  allow_long, allow_short)` beside `resolve_positions`. `SIGNALS_ARE_EVENTS=True` calls
  `generate_signals_batch` once and converts every column through `events_to_positions`
  (column-wise, no state bleed). `SIGNALS_ARE_EVENTS=False` loops
  `generate_holding_signals` per combo instead, because `resolve_positions` never routes
  through `generate_signals_batch` for that case (Contradiction C3). Also normalizes a
  `List[pd.Series]` return from a subclass's `generate_signals_batch` override (observed
  in `strategies/simple_ma_crossover.py`, out of this slice's file ownership) into a
  DataFrame before conversion, rather than trusting every override's declared contract.
  Registers the `signals_batch_contract` v1 algo token.
- `src/core/backtest.py`: added `Backtester.net_bar_returns_matrix()` (all columns of the
  cached `net_returns_matrix`) and `Backtester.trade_counts()` (per-column trade-entry
  count from the cached held-position matrix: `sum((H != prev(H)) & (H != 0), axis=0)`),
  both next to `net_bar_returns`. `trade_counts()` is pinned equal to
  `extract_trades(...).num_trades` per column, including a trade still open at series end,
  by a property test.
- `src/core/portfolio_return_series.py`: extracted `aggregate_cross_sectional(per_asset_log_returns,
  weights) -> np.ndarray` — the ONE cross-sectional formula
  `log(1 + sum_i(w_i * (exp(r_i) - 1)))`, via an ORDERED accumulation over assets (not
  `@`), shape-agnostic so both `_all_bars` (T,) columns and the batched panel path's (T,P)
  columns share it. `_all_bars` now delegates to it. Verified empirically: bit-identical to
  the old `@` path at N=2 assets, ~1e-18 absolute drift at N=26 (the documented ≤1 ULP
  shift). Bumps `portfolio_return_series` v1→v2.
- `src/core/portfolio_objective.py`: `_reject_per_asset_scope` renamed to public
  `reject_per_asset_scope` (PS1), same behavior, so the batched grid path reuses the exact
  same check instead of a second implementation.
- New `src/core/panel_grid_evaluator.py` (sibling of `portfolio_objective.py`, imports no
  validation module): `PanelParameterGrid` (with `from_param_grid`, validating PS1 +
  per-combo `strategy_class(combo)` construction BEFORE any compute, collecting every
  invalid combo into ONE raised `ParameterCombinationError` with `index=None` and every
  offending combo listed in `params["invalid_combos"]`), `PanelGridEvaluator` (N core calls
  total — one `resolve_positions_batch` + one `_matrix_backtest_core` call per asset, never
  P×N — combining per-asset (T,P) return matrices via `aggregate_cross_sectional`), and
  `PanelGridEvaluation` (objective_values, trade_counts, min_trades_threshold,
  n_admissible, n_gated_out). Registers `panel_grid_evaluator` v1.
- New test file `tests/unit/test_panel_grid_evaluator.py`: the exact-equality oracle test
  (`==`, not `np.isclose`) against `PanelObjective.evaluate(θ)` for all 5 built-in
  strategies (parametrized), a per-asset crash propagation test, a legitimate
  never-trades-gated-not-raised test, a PS1-at-construction rejection test, and a grid
  iteration-order pin.

### Verification

- Focused: `venv/bin/pytest tests/unit/test_panel_grid_evaluator.py tests/unit/test_strategies.py tests/unit/test_backtest.py tests/unit/test_portfolio_return_series.py` — 67 passed (9 + 25 + 23 + 10).
- Runtime harness: `venv/bin/pytest tests/integration/test_single_asset_regression.py` — 2 passed, byte-identical (single-asset path never calls `resolve_positions_batch`/`PanelGridEvaluator`, so `_all_bars`'s `@`→ordered-accumulation switch does not reach it).
- Fast gate: `venv/bin/pytest -m fast -n auto` — 1697 passed (baseline 1677 + 20 new tests), 0 failed.
- `venv/bin/ruff check .` — all checks passed (repo-wide).
- `venv/bin/ruff format --check .` — 240 files already formatted (repo-wide).

### Deviations from tasks.md

None — implementation matches design.md §1-2 and tasks.md B1.1-B1.16 as written. The
`List[pd.Series]` normalization inside `resolve_positions_batch` (see above) is an
implementation detail needed to make B1.1's own SimpleMA equality test pass; it does not
touch `strategies/simple_ma_crossover.py` (out of this slice's file ownership) and changes
no observable behavior of `resolve_positions`/`generate_signals_batch`.

### Commits

- `feat(core): add batched panel evaluator building blocks`
- `feat(core): add PanelGridEvaluator batched panel grid evaluator`
- `docs(openspec): tick Slice B1 tasks and record apply progress`

## Slice B2 — Panel Layer 1 (DONE)

Tasks B2.1-B2.18 complete (see `tasks.md`, all checked). Strict TDD followed for
every behavioral task: a RED test was observed failing (against the not-yet-changed
config field, the not-yet-existing panel dispatch branch, or the not-yet-existing
`get_insample_universe()`/diagnostics) before each GREEN.

### What changed

- `src/core/validation/base/config_classes.py`: `PortfolioValidationConfig.fixed_params`
  is REMOVED with no alias. It gains `param_grid: Dict[str, List[Any]]` (required,
  first field) and `objective: MetricType = MetricType.TOTAL_RETURN`, validated in
  `__post_init__` (raises on anything but `TOTAL_RETURN`, per DG17: L1/L2/L3 must
  search under the same objective). Added `single_combo()`: the pre-Slice-D interim
  accessor for callers (`walk_forward_layer.py`) that still score every window
  under ONE global parameter set instead of running `PanelGridEvaluator` per window
  -- raises if `param_grid` does not resolve to exactly one combination.
- `src/core/validation/base/execution_context.py`: added
  `LayerExecutionContext.get_insample_universe()`, the panel analogue of
  `get_insample_data()` -- slices `self.universe` on the SAME `data_boundaries`
  every layer shares; raises without a declared universe, raises without configured
  boundaries, raises if the universe's calendar length disagrees with
  `data_boundaries["total_rows"]`.
- `src/core/panel_grid_evaluator.py` (B1's file, extended): `PanelGridEvaluation`
  gains a `bar_returns: NDArray[np.float64]` (T, P) field -- the per-bar
  cross-sectional matrix `objective_values` already summed over columns, needed so
  panel L1's DSR/N_eff/MBL diagnostics can read the per-bar series without
  re-deriving it (a second full grid pass). Necessary, minimal extension outside
  B2's own exclusive files -- flagged under Deviations below.
- `src/core/result_types/optimization_results.py`: added `PanelSelectionDiagnostics`
  (`basis`, `dsr: Optional[DeflatedSharpeResult]`, `n_eff: Optional[ParticipationRatioResult]`,
  `mbl_years: Optional[float]`, `dsr_selection_caveat: Optional[str]`) and
  `PanelOptimizationLayerResult` (`best_params`, `best_objective`, `grid`,
  `n_admissible`, `n_gated_out`, `min_trades_threshold`, `diagnostics`) -- NO
  verdict field (B2.17). `grid: "PanelParameterGrid"` uses a `TYPE_CHECKING`-only
  import (same pattern as `fingerprint.py`) to avoid a real cycle:
  `optimization_results.py` -> `panel_grid_evaluator.py` -> `optimization.py` ->
  `optimization_results.py`.
- `src/core/validation/layers/optimization_layer.py`: panel dispatch branch at the
  top of `_execute_layer` (`context.universe is not None`), delegating to new
  `_execute_panel_layer`: builds `PanelParameterGrid` from `pconfig.param_grid`,
  runs `PanelGridEvaluator` on `context.get_insample_universe()`, checks
  `np.isfinite(values).any()` before `np.argmax` (raises `PanelAdmissionRefusedError`
  -- imported from `walk_forward_layer.py`, not redefined -- when every combo is
  gated out), cross-checks the selected θ against `PanelObjective.evaluate` (the
  runtime oracle -- exact equality, mismatch raises `RuntimeError`), and computes
  `PanelSelectionDiagnostics` (dsr/n_eff/mbl_years, all `None` when not computable,
  mirroring `optimization.py`'s L1 grid-search skip conditions -- never a
  fabricated value). `dsr_selection_caveat` fires whenever
  `pconfig.objective != MetricType.SHARPE_RATIO` (always true in v1, since v1
  accepts only `TOTAL_RETURN`).
- `src/core/validation/orchestrator.py`: added `PANEL_LAYER_DEPENDENCIES = {1: [],
  2: [1], 3: [], 4: [3], 5: [3], 6: []}` (its OWN mapping, not the single-asset one
  with Layer 1 stripped out); `get_layer_dependencies` now returns from this
  mapping whenever `context.universe is not None`. `_resolve_layer_status` now
  recognizes `PanelOptimizationLayerResult` and always returns
  `DESCRIPTIVE_LAYER_STATUS` for it (same precedent as the panel Layer 5 fix).
  `_create_validation_summary`'s `executed_panels` count now also includes any
  `FORMAL_GATE_LAYERS` member that resolved DESCRIPTIVE (panel Layer 1, and --
  previously uncounted -- panel Layer 5) by reading which formal-gate layers
  `_resolved_gate_statuses` already excluded, rather than re-resolving status a
  second time. `DESCRIPTIVE_PANEL_LAYERS = (3,)` itself is UNCHANGED (kept as a
  static class attribute, not a property) -- `tests/unit/test_consistency_panel.py`
  (not owned by B2) accesses it as a bare class attribute
  (`ValidationOrchestrator.DESCRIPTIVE_PANEL_LAYERS`), which a property would break.
- `src/core/validation/layers/walk_forward_layer.py` (Slice D's file, touched
  minimally): the 6 `pconfig.fixed_params` reads in `_execute_panel_layer` are
  replaced with one `single_combo = pconfig.single_combo()` computed once at the
  top and reused -- SAME values, only the accessor changed, because B2.2 removes
  `fixed_params` with no alias and this file's own Slice-D rewrite has not landed
  yet. No other behavior in this file changed.
- Migrated every `PortfolioValidationConfig(fixed_params=SCANNER_STRATEGY_PARAMS)`
  call site to `param_grid=SCANNER_STRATEGY_GRID` (a new
  `{key: [value] ...}`-reshaped constant added to `tests/fixtures/synthetic_scanner.py`):
  `tests/unit/test_orchestrator.py`, `tests/unit/test_wf_permutation_layer.py`,
  `tests/unit/test_position_sizing_layer.py`, `tests/unit/test_portfolio_report_generator.py`,
  `tests/integration/test_portfolio_pipeline.py`. `fixed_params` no longer appears
  anywhere as a `PortfolioValidationConfig`/`config` attribute access repo-wide
  (repo-wide grep confirmed; the 2 remaining hits are local variable names reading
  the unchanged `_panel_fixed_params` memory-cache key).
- New test files: `tests/unit/test_config_classes.py` (B2.1, B2.3/B2.4 --
  `PortfolioValidationConfig` field/validation/`single_combo()` tests,
  `get_insample_universe()` tests), `tests/unit/test_optimization_layer.py`
  (B2.5, B2.7, B2.9, B2.11 -- tie rule, admission refusal, runtime-oracle
  cross-check, diagnostics basis/N_eff exact value, DSR selection caveat, using a
  test-only `_VariantStrategy` for exact deterministic control over ties/gating
  that a real strategy cannot reliably reproduce).
- Extended `tests/unit/test_panel_grid_evaluator.py` (B1's file) with
  `TestBarReturnsMatrixSumsToObjective`, pinning the new `bar_returns` field's
  shape and column-sum identity against the already-tested `objective_values`.
- `tests/unit/test_orchestrator.py`: added `TestPanelDependenciesWithLayer1`
  (B2.13 -- asserts the full `{1: [], 2: [1], 3: [], 4: [3], 5: [3]}` dependency
  dict and that a real panel Layer 1 run resolves `DESCRIPTIVE` via
  `_resolve_layer_status`).
- `tests/integration/test_portfolio_pipeline.py`: retired
  `test_layer_1_is_never_invoked_on_the_panel_path` (B2.16), replaced by
  `test_panel_oos_layers_never_read_layer_1` (B2.15) -- plants a fake
  `layer_1_optimization` cache entry before running panel L3 and asserts the
  `_panel_oos_bar_returns_cache` is byte-identical (`np.array_equal` per window)
  to a run where L1 never executed.
- Fixed a REGRESSION the new dispatch check exposed in two PRE-EXISTING,
  not-B2-owned single-asset Layer 1 tests: `tests/unit/test_l1_not_validatable_cuts_run.py`
  and `tests/unit/test_optimization_layer_honest_logging.py` both build their
  execution context via a bare `MagicMock()`, whose auto-generated `.universe`
  attribute is truthy (not `None`) -- the new panel dispatch lock
  (`context.universe is not None`) misrouted them into the panel branch. Fixed
  by adding one explicit `ctx.universe = None` line to each file's context
  builder (documents the single-asset path, doesn't touch anything else in
  either file). `tests/unit/test_optimization_layer_report_kwargs.py` also uses a
  bare `MagicMock()` but calls `_generate_phase_report` directly, never
  `_execute_layer` -- unaffected, left untouched.

### Deviations from tasks.md

1. **`src/core/panel_grid_evaluator.py` (B1's exclusive file) was extended**,
   adding `PanelGridEvaluation.bar_returns`. Design §3's diagnostics
   (`PanelSelectionDiagnostics.dsr`/`.n_eff`) need the SELECTED column's and
   every admissible column's per-bar returns, not only `objective_values`' already-
   summed totals -- computing them from a second, separate grid pass would
   duplicate the evaluator's N-core-calls-per-grid logic and could silently drift
   from it. Extending the SAME evaluator's return type is the smaller, safer
   change; it is purely additive (`bar_returns` is a new dataclass field, nothing
   removed or reshaped) and covered by a new regression test in the SAME
   evaluator's test file. No other B1 file or behavior touched.
2. **`src/core/validation/layers/walk_forward_layer.py` (Slice D's exclusive
   file) was touched minimally**: B2.2 removes `PortfolioValidationConfig.fixed_params`
   with NO alias and explicitly instructs "migrate every caller" starting in B2.
   This file's panel Layer 3 body reads `pconfig.fixed_params` 6 times and would
   not otherwise compile/run. The fix is the smallest possible: one
   `pconfig.single_combo()` call replacing all 6 reads, preserving IDENTICAL
   values and behavior -- Slice D's own per-window re-optimization rewrite
   (task D.4 onward) still fully replaces this code later.
3. **`DESCRIPTIVE_PANEL_LAYERS` was intentionally left as the SAME static
   `(3,)` class attribute**, not extended to include panel Layer 1 and not
   converted to a per-instance property, because `tests/unit/test_consistency_panel.py`
   (owned by an earlier, already-archived change, not B2) reads it as a bare
   class attribute (`ValidationOrchestrator.DESCRIPTIVE_PANEL_LAYERS`) and even
   copies it onto a plain stub class -- a property would return the descriptor
   object itself in that context, breaking an unrelated, already-passing test.
   `_create_validation_summary`'s `executed_panels` count was fixed differently
   (see What changed) to reach the same correct accounting without touching that
   shared constant.
4. **Bonus correctness fix, not required by any B2 task**: the same
   `executed_panels` fix also makes panel Layer 5's DESCRIPTIVE result count
   toward `descriptive_panels_executed` for the first time -- it already resolved
   DESCRIPTIVE via `_resolved_gate_statuses`'s exclusion (Judgment Day round 2),
   but was never added to the panel-count side of the summary. No test asserted
   the old (undercounting) behavior, so nothing broke; not separately tested here
   beyond the existing Layer 1 coverage, since it falls out of the same one-line
   fix mechanically.
5. **Runtime-oracle cross-check placement**: B2.7/B2.8 are implemented as a
   private helper method (`_cross_check_against_runtime_oracle`) called from
   `_execute_panel_layer`, rather than inlined -- purely a code-organization
   choice to keep `_execute_panel_layer` readable; no behavior difference from a
   single inlined block.

### Verification

- Focused: `venv/bin/pytest tests/unit/test_optimization_layer.py tests/unit/test_config_classes.py tests/unit/test_orchestrator.py` — 28 passed (6 + 10 + 12).
- Also ran (touched B1/shared files + full migration surface):
  `venv/bin/pytest tests/unit/test_panel_grid_evaluator.py tests/unit/test_wf_permutation_layer.py tests/unit/test_position_sizing_layer.py tests/unit/test_portfolio_report_generator.py` — 44 passed (10 + 13 + 12 + 9).
- Runtime harness: `venv/bin/pytest tests/integration/test_portfolio_pipeline.py` — 3 passed, including the new `test_panel_oos_layers_never_read_layer_1` (B2.15/B2.16).
- Fast gate: `venv/bin/pytest -m fast -n auto` — 1719 passed (baseline 1697 + 22 new), 0 failed. (Two pre-existing MagicMock-based tests initially broke by the new dispatch lock, fixed per "What changed" above; the known `test_report_visibility_fields.py` flake did not appear this run.)
- `venv/bin/ruff check .` — all checks passed (repo-wide).
- `venv/bin/ruff format --check .` — 242 files already formatted (repo-wide, after reformatting the 3 files this slice touched most heavily).

### Commits

(recorded after this apply batch's commits land — see git log for exact SHAs)

### Status

All Slice B2 tasks (B2.1-B2.18) complete. Ready for Slice C (Panel Layer 2), which
depends on B2.

---

## Session handoff (2026-09-29)

State at handoff: branch `feat/portfolio-optimization-layers` in the worktree
`.claude/worktrees/pol`, HEAD `075cba4`, 12 commits over `origin/main` (`f57a6fd`),
working tree clean, NOT pushed, no PR opened.

### Done

| Slice | Status | Commits |
|---|---|---|
| A Prerequisites | done | f118f00, a0a43d0, 7e86a98, 0f8c2bd, e57925d |
| (contract fix) | done | 2fdfd80 — `generate_signals_batch` overrides return the declared DataFrame; the `resolve_positions_batch` shim is gone |
| B1 Batched evaluator | done | e5d85cb, 1ddda30, acd5459 |
| B2 Panel Layer 1 | done | 3830974, 075cba4 |
| C, D, E, F | not started | — |

Resume point: Slice C (Panel Layer 2), task C.1 in `tasks.md`.

### Health at handoff

- Fast gate `venv/bin/pytest -m fast -n auto`: 1719 passed, 0 failed.
- `venv/bin/ruff check .` and `ruff format --check .`: clean repo-wide.
- Full `tests/integration/`: 5 failed / 87 passed on this branch vs 7 failed / 85 passed on
  `origin/main` — every remaining failure is pre-existing (3 persistent-cache tests,
  `test_lsm_position_sizing_validation::test_statistical_significance_validation`,
  `test_comprehensive_robustness_pipeline::test_tester_bar_permutation_functionality`).
  This branch fails strictly fewer tests than main.
- Order-dependent quirk, pre-existing:
  `test_comprehensive_robustness_pipeline::test_comprehensive_robustness_pipeline` fails when
  run alone or under `-x`, passes in a full-suite run.
- Known flake under `-n auto`, pre-existing:
  `test_report_visibility_fields.py::TestMonkeyTestReportGenerator::test_generate_phase_report_writes_html_file`
  (passes in isolation).

### Process notes for the next session

- The `gentle-ai sdd-attempt` ledger holds ONE objective per change. Settling a slice with
  `--outcome passed` sets `complete: true`, after which `acquire` returns `{"state":"complete"}`
  for every later work unit. Each remaining slice therefore needs a maintainer-approved
  `reset` first. Benjamin asked to be ASKED before each one (2026-09-27).
- Flags: `--request-id` must be lowercase-canonical; `settle` needs `--evidence-revision`
  (`sha256:<hex>`), `--diagnosis`, `--harness-disposition` (`reused` on a passing run —
  `invalidated` yields `blocked`), `--cleanup-evidence`, `--process-evidence`;
  `--max-changed-lines` counts the TOTAL diff (tests + docs + re-indentation), so set it
  generously; `reset` needs `--expected-revision` (the error prints the current one),
  `--reason`, `--actor`.
- Commits carry NO AI attribution (user rule). The pre-commit hook runs ruff plus the fast
  suite; never bypass it. Stage interdependent files together — a partially staged cluster
  can break the hook's own test run.
- Delivery: `size:exception` approved by the user, so the whole change ships as ONE PR;
  the slices are internal work units, not separate PRs.

### Open items carried forward (not blockers)

- `SimpleMAStrategy` has no `generate_holding_signals`, so it is abstract and uninstantiable.
  Slices A, B1 and the contract fix each worked around it with a test-local subclass.
  Deserves its own ticket.
- `_panel_fixed_params` is still a single cache entry read by L4
  (`wf_permutation_layer.py:318`) and L5 (`position_sizing_layer.py:151`). Slice D turns it
  into the per-window θ̂_w cache; until then the panel OOS layers still score with one
  parameter set.
- `test_panel_oos_layers_never_read_layer_1` currently covers Layer 3 only; Slice D extends
  it to Layers 4 and 5.

---

## Slice C — Panel Layer 2 (DONE)

Tasks C.1-C.17 complete (see `tasks.md`, all checked). Mode: **Strict TDD**. Delivery:
`size:exception` (single PR, slices are internal work units). Work unit ledger acquired by the
orchestrator (`slice-c-panel-layer-2`).

### What changed

- `src/core/validation/layers/wf_permutation_layer.py` (C's region only): `PANEL_L2_STREAM =
  2**32-1` and `derive_panel_l2_seed(root, r)` =
  `SeedSequence(root, spawn_key=(PANEL_L2_STREAM, r))`, beside `derive_permutation_seed`.
- `src/core/validation/layers/permutation_layer.py`: panel dispatch lock
  (`context.universe is not None`) after the config overrides, delegating to new
  `_execute_panel_layer`. Per replicate r: ONE `generate_portfolio_permutation_batch(insample,
  n_permutations=1, TIME_ALIGNED_JOINT, preserve_trend, seed=derive_panel_l2_seed(root, r))`, the
  replicate converted back to the observed markets' space, then `PanelGridEvaluator.evaluate`
  over panel Layer 1's OWN `PanelParameterGrid` (the full grid, never reduced), statistic = max
  over admissible columns via the shared tie rule; a replicate with no admissible column is NaN.
  Guards that raise: missing/non-panel Layer 1 result, `param_grid` differing from the grid Layer 1
  searched, a non-`TIME_ALIGNED_JOINT` `portfolio_config.scheme` (VDG1 MUST), a replicate gated at
  a different DG22 threshold than Layer 1, a replicate without a shared joint digest, replicates
  disagreeing on block length, `n_permutations < 1`. p-value = `resampling_p_value(L1.best_objective,
  null, GREATER, n_attempted=R)` unmodified. The degenerate-null guard is extracted into
  `is_degenerate_null(null_std, invalid_fraction)` (+ `DEGENERATE_NULL_STD_TOLERANCE = 1e-12`) and
  the single-asset body now calls it too (same semantics). Decision rule `p < alpha`, as in the
  single-asset Layer 2 it ports. Registers `panel_l2_replicate_search v1` (PEC2). Root seed via
  `WFPermutationLayer._resolve_seed` (same helper L4 uses).
- `src/core/panel_grid_evaluator.py` (B1's file, minimal): `PanelGridEvaluation.best_index()` — the
  ONE tie rule (lowest grid index among the maxima, `None` when every column is gated, raises on a
  NaN objective because `np.argmax` would select it).
- `src/core/validation/layers/optimization_layer.py` (B2's file, minimal): panel Layer 1 selects
  through `evaluation.best_index()` instead of its inline `np.isfinite(...).any()` + `np.argmax`.
- `src/core/validation/results/permutation_results.py`: `PortfolioPermutationLayerResult` (frozen):
  observed statistic, p-value, p_min, alpha, is_significant, recommendation, n_valid/n_invalid,
  invalid_fraction, degenerate_null, null_statistics, selected_indices, grid_size,
  min_trades_threshold, scheme, root_seed, one shared-draw digest per replicate, n_assets,
  preserve_trend, block_size, n_permutations_attempted, compound_null_declaration. The orchestrator
  resolves it through its `recommendation` attribute (no orchestrator edit).
- `src/simulation/calibration/panel_optimizer_study.py` (NEW, C.16): `PANEL_CALIBRATION_GRID` (6x6 =
  36), `PanelMomentumCalibrationStrategy` (causal long/flat momentum, vectorized
  `generate_signals_batch`), `run_panel_l2_history` (one N6 history through the production
  `OptimizationLayer` + `PermutationLayer`), `measure_panel_l2_size` (histories in a `spawn`
  `ProcessPoolExecutor`). Reuses `n6_asset_panel` + `N6PanelOHLCAdapter`; rho is a parameter.
- Tests: new `tests/unit/test_permutation_layer.py` (29 tests), new
  `tests/unit/test_panel_optimizer_calibration_size.py` (3 fast contract tests + 3 calibration
  studies), `TestDerivePanelL2Seed` (4) in `tests/unit/test_wf_permutation_layer.py`. Four
  single-asset Layer 2 test builders on a bare `MagicMock()` context got one `ctx.universe = None`
  line (B2's precedent) — the new dispatch lock misrouted them otherwise:
  `test_l2_replicate_fidelity.py`, `test_permutation_layer_threshold_fields.py`,
  `test_permutation_layer_degenerate_null.py`, `test_return_series.py`.

### TDD Cycle Evidence

| Task | Test file | Layer | Safety net | RED | GREEN | Triangulate | Refactor |
|---|---|---|---|---|---|---|---|
| C.1/C.2 | `test_wf_permutation_layer.py::TestDerivePanelL2Seed` | Unit | 74/74 (touched-file baseline) | ImportError `PANEL_L2_STREAM` | 4 passed | 3 roots, 200 replicates, 40x200 L4 keys | none needed |
| C.3/C.4 | `test_permutation_layer.py::TestPanelLayer2SharedDrawFullGrid` | Unit (real machinery) | new file | ImportError `PortfolioPermutationLayerResult` | 6 passed | digests, exact null, varying winners, 3 refusal guards | docstring |
| C.5/C.7 | `::TestPanelLayer2GateInvalidatedReplicates` | Unit | 74 + new | AttributeError `n_invalid`/`invalid_fraction` | passed after guard extraction | minority (0<k<R/2) and majority (>50% → NOT_VALIDATABLE) | `is_degenerate_null` shared with single-asset |
| C.6 | same class | Unit | — | passed on first run: C.4's minimal branch already wrote NaN (recorded, not hidden) | passed | majority case + NaN/None pattern | — |
| C.8/C.9 | `::TestPanelLayer2PValue` | Unit | — | fake-it p=NaN failed `== primitive` | 3 passed | primitive, by-hand formula, zero-invalid panel | — |
| C.10/C.11 | `::TestGridTieRule` | Unit | L1 tests 6/6 | AttributeError `best_index` (4 tests) | 35 passed incl. B2 tie tests | reversed grid order, NaN raises, all-gated None | L1 + L2 both route through `best_index()` |
| C.12 | `::TestBuyAndHoldTelescopingInvariance`, `::TestZeroSpreadNullIsRefused` | Unit | — | first draft FAILED (measured: grid statistic not invariant, see Deviations) | 4 passed | price-space gap panel + log-space N6 panel | — |
| C.13 | `::TestPanelLayer2ResultEvidence`, `::TestPanelLayer2Orchestrator` | Unit + orchestrator | — | AttributeError `compound_null_declaration`; later `n_assets`/`preserve_trend` | passed | pickle round trip after `test_cupy_optional` reload | engine objects → plain fields |
| C.14 | `::TestPanelLayer2AlgoToken` | Unit | — | `None == 'v1'` | passed | — (structural: one token) | — |
| C.15/C.16 | `test_panel_optimizer_calibration_size.py` | Calibration | new file | ModuleNotFoundError harness | contract 3 passed; size study below | rho 0, 0.5, 0.9 | assertion moved from admissible count to grid size |

### Work Unit Evidence

| Evidence | Value |
|---|---|
| Focused test command | `venv/bin/pytest tests/unit/test_permutation_layer.py tests/unit/test_wf_permutation_layer.py::TestDerivePanelL2Seed` — 33 passed (29 + 4) |
| Runtime harness | `venv/bin/pytest tests/unit/test_panel_optimizer_calibration_size.py -m calibration_fast` — 3 passed, 3 deselected in 164.50s (all three rho asserted) |
| Rollback boundary | Revert the Slice C commits: the panel branch, `derive_panel_l2_seed`, `PortfolioPermutationLayerResult`, the harness module and the new tests go; `best_index()` + the `is_degenerate_null` extraction revert with them and panel L1 / single-asset L2 return to their inline (identical-behavior) code. |

### C.15 interim evidence (SC-P1, L1 -> L2 only)

N6 no-edge panels, 5 assets x 60 daily bars, P = 36, `CALIBRATION_FAST` (200 histories, B = 99,
alpha = 0.05), Clopper-Pearson level 0.001, data and permutation seeds on disjoint
`SeedSequence(20260929)` children.

| rho | Rejections (layer PASS) | Measured size | Clopper-Pearson (level 0.001) | alpha inside | NOT_VALIDATABLE | min n_valid | min L1 admissible / grid |
|---|---|---|---|---|---|---|---|
| 0.0 | 11/200 | 0.0550 | (0.0163, 0.1285) | yes | 0 | 99/99 | 33 / 36 |
| 0.5 | 9/200 | 0.0450 | (0.0113, 0.1144) | yes | 0 | 99/99 | 26 / 36 |
| 0.9 | 8/200 | 0.0400 | (0.0090, 0.1072) | yes | 0 | 99/99 | 23 / 36 |

rho = 0.5 is the task's required point; rho 0 and 0.9 are measured with the same seeds (common
random numbers) and asserted the same way. `CALIBRATION_FAST` detects roughly 2x size inflation
only; these intervals do not exclude a modest conservative or liberal bias. The decision rule is
`p < alpha` (as in single-asset Layer 2), so p = 0.05 exactly reads FAIL.

Wall clock: 2 min 47 s for the three rho values (about 55 s each) on 28 cores (spawn process pool). Over `CALIBRATION_FAST`'s nominal 60 s,
so the file carries `calibration_fast` + `slow` (same markers as `test_panel_calibration_size.py`)
and stays out of the pre-commit fast set.

### Deviations from tasks.md

1. **C.5 reading.** "A replicate where the panel min-trades gate invalidates one asset's column"
   is implemented as design §4 states it: a replicate is invalid when the portfolio-wide DG22 gate
   leaves NO admissible column. There is no per-asset gate on the panel path (DG22 counts pooled
   trades). Invalidating a whole replicate because ONE column is gated would make the null search
   differently from the observed Layer 1 run (which tolerates gated columns), contradicting the
   same requirement's first MUST (same procedure, DG17). The test uses a strategy that trades on one
   asset only, so the gate is decided by that asset's column, which matches the scenario literally.
2. **C.12 is false as worded for the grid statistic.** Per-asset buy-and-hold PRICE total return
   stays invariant on every Layer 2 replicate (tested on both spaces). The panel Layer 2 STRATEGY
   statistic of a buy-and-hold column is NOT invariant: Contract A holds bar 0 flat, so the first
   movement is never scored and the entry cost lands on the first held bar. Verified exactly: the
   statistic equals the pooled telescoping total minus that unscored movement (1e-12). The test
   pins that measured fact instead of the false invariance, and the zero-variance half of the
   degenerate guard is tested on a constant-drift panel instead.
3. **Files outside C's manifest, minimal**: `panel_grid_evaluator.py` (B1) gains
   `best_index()` and `optimization_layer.py` (B2) calls it. C.11 requires ONE tie rule and B2 had
   it inline, so it had to be extracted. Behavior unchanged (B2's own tie tests pass). Four
   single-asset test files got the one-line `ctx.universe = None` (B2 precedent).
4. **Scheme is enforced, not inherited**: panel Layer 2 raises on a non-`TIME_ALIGNED_JOINT`
   `portfolio_config.scheme` rather than silently using it (VDG1 MUST) or silently overriding it.
   A panel configured `INDEPENDENT_PER_ASSET` for Layer 4 cannot run Layer 2.
5. **Result evidence as plain fields**: `PortfolioPermutationEvidence` objects are NOT stored on the
   result; their digest/scheme/block size are copied into typed fields. `test_cupy_optional`
   re-imports `monte_carlo_engine`, after which pickling an engine-class instance fails in the same
   worker (reproduced deterministically; it rejected the first commit attempt).
6. **Budget**: production lines ≈ 330 (layer + results + seed + tie rule) + ≈ 200 (calibration
   harness) vs the 220-320 forecast; covered by the approved `size:exception`.

### Verification

- Focused: 33 passed (29 + 4)
- Fast gate: `venv/bin/pytest -m fast -n auto` — 1755 passed, 0 failed (baseline 1719 + 36 new fast tests)
- Ruff: `ruff check .` all checks passed; `ruff format --check .` 245 files already formatted
- Also green: `tests/integration/test_single_asset_regression.py` + `tests/integration/test_portfolio_pipeline.py` (5 passed) after the guard extraction.

### Commits

- `2250b9e` feat(validation): add panel Layer 2 permutation re-search over the full grid (C.1-C.14)
- `5036438` test(validation): measure panel Layer 2 size on no-edge N6 panels (C.15-C.16)
- docs tick commit (this file + `tasks.md`)

### Open items (not blockers)

- `PermutationLayerConfig.metric` (default SHARPE_RATIO) is ignored on the panel path by design
  (the objective is `portfolio_config.objective`); documented in the docstring, not warned.
- No panel Layer 2 section in the HTML portfolio report yet (design §11 lists "report" under C; no
  C task covers it).
- `derive_permutation_seed` does not reject `period_idx == PANEL_L2_STREAM`; unreachable with real
  window counts, owned by Slice D's region.
- The panel null excludes gate-invalidated replicates from the denominator (existing convention,
  bounded by the 50% attrition floor). C.15 measures its size; the effect is not separately studied.

### Status

All Slice C tasks (C.1-C.17) complete. Resume point: Slice D, task D.1 in `tasks.md`.

---

## Slice D — per-window re-optimization (DONE)

Tasks D.1-D.34 complete (see `tasks.md`). Mode: **Strict TDD**. Delivery: `size:exception` (single
PR, slices are internal work units). Work unit built by a prior worker (D.1-D.29, D.31, D.33) and
finished on resume (D.30, D.32, D.34 plus this record).

### What changed (per commit)

- `392b387` feat(validation): re-select panel parameters per walk-forward window. Panel Layer 3
  runs the full `PanelGridEvaluator` grid on every window's TRAIN span, DG22 at that span's own
  threshold, shared `best_index()` tie rule. A window with no admissible θ becomes
  `PanelWindowSelection(admitted=False)` and is excluded from the L3 pooled stream, the L4
  observed/null sums and L5 (flat segment); zero admitted windows raise
  `PanelAdmissionRefusedError`. INCREMENTAL windows reuse one positions resolve per asset after a
  prefix audit against a cold resolve at the first boundary; FIXED windows run cold. The 1-bar
  extension causality guard is ported into `_score_panel_window` and raises
  `PanelCausalityViolationError`, as does a failed prefix audit. L4 instantiates the strategy per
  window from `_panel_window_selections`; L5 backtests `_panel_oos_decided_positions`. Neither
  reads Layer 1.
- `b706e0c` feat(validation): pin the per-window selection contract and bump its cache token.
  Removes the interim `PortfolioValidationConfig.single_combo()`, rewrites the config / L3 /
  orchestrator docstrings, registers `panel_window_selection v1`, extends the never-read-L1
  integration coverage to L4 and L5 with a per-window parameter trace.
- `60724df` fix(validation): stitch panel L4 null replicates in the observed markets' space (see
  Deviations 1).
- `d65dc9e` test(validation): size study of panel L2 and L4 through the full per-window pipeline
  (D.30, D.31, D.32 scaffold). Harness: `run_panel_pipeline_history`, `measure_panel_pipeline`,
  `common_factor_momentum_panel`, `pipeline_universe`; adapter gains a raw log-return entry point.
- `9bd3af0` test(validation): single-asset L3-L5 pinned byte-identical to the build before
  per-window selection (D.33, PVP6).
- docs commit (this file + `tasks.md`): D.30, D.32, D.34 ticks and this section.

### TDD Cycle Evidence

| Tasks | Evidence |
|---|---|
| D.1-D.29, D.31, D.33 | Inherited from `392b387`, `b706e0c`, `60724df`, `d65dc9e`, `9bd3af0`; tests observed green on resume (fast gate 1792 passed; D.33 file 3 passed; harness contract tests 10 passed). RED observations were made by the prior worker and are not re-claimed here. |
| D.30 | Test scaffold inherited from `d65dc9e`; the size study observed green on resume (below). No code added. |
| D.32 | Report-only test inherited from `d65dc9e` (asserts only `n_sim`); observed green on resume. No code added. |
| D.34 | Gate commands run on resume (Verification). |

### D.30 evidence: SC-P1 final gate (L1 -> L4, per-window re-selection)

No-edge N6 panels, 5 assets x 240 daily bars, in-sample 120, 3 INCREMENTAL windows
(train 120, step 40, OOS >= 40, warm-up 25), P = 36, `CALIBRATION_FAST` (200 histories, B = 99,
alpha = 0.05), Clopper-Pearson level 0.001, disjoint data/permutation seeds from
`SeedSequence(20260930)`. 0 NOT_VALIDATABLE, min n_valid 99/99, all 3 windows admitted in every
history, mean distinct θ̂_w per history about 1.9-2.0 of 3 (re-selection is real).

| rho | Layer | Rejected | Size | Clopper-Pearson | alpha inside |
|---|---|---|---|---|---|
| 0.0 | L2 | 10/200 | 0.0500 | (0.0137, 0.1215) | yes |
| 0.0 | L4 | 12/200 | 0.0600 | (0.0190, 0.1354) | yes |
| 0.5 | L2 | 3/200 | 0.0150 | (0.0008, 0.0678) | yes |
| 0.5 | L4 | 10/200 | 0.0500 | (0.0137, 0.1215) | yes |
| 0.9 | L2 | 5/200 | 0.0250 | (0.0032, 0.0844) | yes |
| 0.9 | L4 | 15/200 | 0.0750 | (0.0276, 0.1555) | yes |

Command: `venv/bin/pytest tests/unit/test_panel_optimizer_calibration_size.py -m "calibration_fast and slow" -k Pipeline -p no:cacheprovider -s`
-> 4 passed in 646 s (28 cores). Caveat: `CALIBRATION_FAST` only detects roughly 2x size inflation.
Layer 2 at rho 0.5 (0.015) and 0.9 (0.025) sits below nominal; the intervals still contain alpha,
and a conservative L2 is the safe direction, but it is not shown to be exactly nominal.

### D.32 evidence: power, report-only

Common-factor AR(1) momentum panel (rho = 0.5, phi = 0.3, per-asset lag-1 autocorrelation
rho*phi), same pipeline and seeds, nothing asserted.

| Layer | Rejected | Rate | Clopper-Pearson (level 0.001) |
|---|---|---|---|
| L2 | 47/200 | 0.2350 | (0.1453, 0.3451) |
| L4 | 48/200 | 0.2400 | (0.1494, 0.3506) |

0 NOT_VALIDATABLE, 3/3 windows admitted. Power is modest by design of the weak edge (phi = 0.3 on
240 bars); no target was set (D.32).

### Deviations from tasks.md

1. **`60724df` fixes a pre-existing defect in panel L4, found by D.30.** The replicate loop
   converted every engine replicate to price space before stitching it onto the OBSERVED warm-up and
   prior bars. On a log-space universe those bars are log space, so each replicate carried a level
   jump of about one log unit at the junction, the null sat far above the observed statistic, and L4
   could never reject (size measured near 0 would have passed a naive check; power would have been
   zero). Fix: convert only when the observed market is in price space, matching single-asset L4 and
   panel L2. Pinned by a held-long panel on both spaces (every replicate's pooled total telescopes to
   the observed total). No task text covers it; it lives in `wf_permutation_layer.py`, a Slice D
   file. Single-asset L4 is untouched (D.33 byte-identical confirms).
2. **L4 window count.** The result's `n_windows` now counts pooled (admitted) windows, not planned
   windows, to match the symmetric exclusion (D.7).
3. **D.30 panel shape.** Tasks require P >= 36 and >= 200 histories; the study uses 5 assets, 240
   bars, 3 windows (chosen by the prior worker; the study took about 11 minutes on 28 cores).
   Panel width is not a task requirement.
4. **Removed `single_combo()`** (interim accessor from B2) instead of keeping an alias, per D.27's
   no-compatibility-alias rule.

### Cache algo tokens registered in this change

| Token | Version | Meaning |
|---|---|---|
| `panel_grid_evaluator` | v1 | Batched grid evaluator numerics. |
| `portfolio_permutation_joint` | v1 | TIME_ALIGNED_JOINT permutation engine semantics. |
| `panel_l2_replicate_search` | v1 | Panel L2 re-searches the full grid per replicate (Slice C); global, changes single-asset config hashes once (D-005). |
| `panel_window_selection` | v1 | Panel per-window re-selection on TRAIN (Slice D); pre-change panel entries miss (PEC2). |

### Verification

- Fast gate `venv/bin/pytest -m fast -n auto`: 1792 passed, 0 failed (the pre-commit hook runs the same set).
- `venv/bin/ruff check .`: all checks passed; `ruff format --check .`: 247 files already formatted.
- `tests/integration/test_single_asset_regression.py`: 3 passed (D.33 byte-identical).
- `rg -n "fixed_params" src/`: no matches (D.27 recheck).
- Not re-run here: full `tests/integration/` (known pre-existing failures per the handoff are unchanged by this slice).

### Open items (not blockers)

- L2 size at rho 0.5/0.9 is conservative (0.015, 0.025); a tier above `CALIBRATION_FAST` would be needed to claim exact nominal size.
- The size study uses a small panel (5 assets, 3 windows); behavior at larger N / more windows is unmeasured.
- Carried: panel L2/L4/L5 sections in the HTML portfolio report, `SimpleMAStrategy` abstractness, `derive_permutation_seed` not rejecting `PANEL_L2_STREAM`.

### Status

All Slice D tasks (D.1-D.34) complete. Resume point: Slice E (GPU batching + Besag-Clifford), task E.1.

---

## Slice E — GPU batching + Besag-Clifford (DONE)

Tasks E.1-E.19 complete (see `tasks.md`). Mode: **Strict TDD**. Delivery: `size:exception` (single
PR, slices are internal work units). Work unit `slice-e-gpu-besag-clifford`. Gating host: RTX 4060
Laptop GPU (8 GB), cupy 13.4.1, so every GPU test ran for real (none skipped).

### What changed (per commit)

- `abdebf9` feat(core): kernel + device dispatch (E.1-E.13).
  - `src/core/panel_kernel.py` (new): `net_bar_returns(xp, positions, log_returns, cost)` (Contract A
    shift, transition costs, optional leading replicate axis, positions cast to float64 at the
    multiply), `trade_counts`, `reduce_total_return` (float64 sum over T), `select_array_module`
    (the only reader of `gpu_device_available()`), `bytes_per_replicate` = N·T·P·(1+3·8),
    `replicate_chunk_size` = floor(0.5·free/bytes, raises when 0), `device_free_bytes`, `to_host`,
    `PARITY_RELATIVE_TOLERANCE = 1e-12`. No cupy import: `cp` comes from `gpu_backend`.
  - `src/core/backtest.py`: `_matrix_backtest_core` and `trade_counts()` call the kernel with
    `xp=numpy`; `align_positions_and_returns` (the one alignment rule) and
    `Backtester.cost_per_position_unit()` extracted.
  - `src/core/portfolio_return_series.py`: `aggregate_cross_sectional(..., xp=np)` xp-generic, inputs
    cast to float64.
  - `src/core/panel_grid_evaluator.py`: `score_replicate_batch(grid, evaluators, positions, xp)` scores
    C replicates in one kernel pass (int8 positions on a leading axis), DG22 on the host;
    `score_grid_positions` IS that function with `xp=numpy`, C=1 (L1 and every L3 window).
  - `permutation_layer.py` panel L2: device chosen by `select_array_module()`, chunk 1 on numpy,
    VRAM chunk on a device; permutation draws stay host-side numpy (engine pinned `use_gpu=False`).
    Device maxima within 1e-12 of the observed statistic are re-scored on the CPU.
- `5f3bbfd` feat(simulation): Besag-Clifford (E.14-E.18).
  - `src/simulation/resampling.py`: `_at_least_as_extreme` (the ONE exceedance rule, now also used by
    `resampling_p_value`), `count_valid_exceedances`, `besag_clifford_stop_point`,
    `besag_clifford_p_value` -> `SequentialResamplingPValue`.
  - `PermutationLayerConfig.sequential_stop_h: Optional[int] = None`; refused when < 1 and on the
    single-asset path. `PortfolioPermutationLayerResult` gains `n_permutations_planned`,
    `sequential_stop_h`, `sequential_stop_reached`.
- docs commit: this section + `tasks.md` ticks.

### TDD Cycle Evidence

| Task | Test | RED observed | GREEN | Triangulate / notes |
|---|---|---|---|---|
| E.1 | `test_panel_kernel.py::TestPreExistingEngineSitesStayOnCpu` (AST pin of 6 literal `use_gpu=False` calls + forced-probe engine flags + forced-probe stream equality, 128 perms x 200 bars so the GPU branch would trigger) | collection ImportError only; the pin passed on first run (documents existing behaviour, no production change) | 5 passed | 3 modules, MC + bootstrap engines |
| E.2/E.3 | `::TestKernelMatchesTheEngine` vs a frozen copy of the pre-extraction formula | ImportError `panel_kernel` | 5 passed, `np.array_equal` | P=1 and P=7, replicate axis, trade counts |
| E.4/E.5 | `::TestAggregationAndReducerAreXpGeneric` | TypeError `xp`, AttributeError `reduce_total_return` | passed | shapes (T,), (T,P), (C,T,P); GPU aggregation |
| E.6/E.7 | `::TestAccumulationsAreFloat64` | float32 in -> float32 out (same run) | passed | 10-year fixture; float32 error > 100x tolerance (discriminating) |
| E.8 | `::TestDeviceGating` | AttributeError `select_array_module` | passed | probe asked per call; no `import cupy` in 3 sources |
| E.9 | `::TestReplicateChunking`, `::TestBatchScoring`, `test_permutation_layer.py::TestPanelLayer2Dispatch` | ImportError `score_replicate_batch`; layer AttributeError | passed | 3 chunk cases + refusal; cost/shape/{-1,0,1} refusals; CPU pin sha256 of the pre-Slice-E null |
| E.10/E.11 | `test_panel_kernel.py::TestGpuParity`, `test_permutation_layer.py::TestGPUParity` | layer test passed before wiring (both runs CPU then); meaningful after E.9 | passed on device | near-observed re-score test written after its code: RED shown by mutating the method to a no-op (1 failed), restored GREEN |
| E.12/E.13 | `::TestBatchScoring::test_layer_1_and_layer_3_selection_never_probe_the_device` | AttributeError on the spy target | passed | INCREMENTAL and FIXED windows; probe forced True, never called |
| E.14/E.15 | `test_resampling_primitive.py::TestBesagCliffordStopPoint`, `::TestBesagCliffordPValue` | ImportError `SequentialResamplingPValue` | 14 passed | ties, NaN, LESS/TWO_SIDED, overrun invariance, stop at L=R, size under the null |
| E.16/E.17 | `test_permutation_layer.py::TestPanelLayer2SequentialStopping` | TypeError `sequential_stop_h` (9) | 9 passed | full-grid spy, prefix of fixed run, R-independence, never-stop branch, attrition, device chunks, refusals |
| E.18 | `::TestFixedReplicateDefaultIsUnchanged` | AttributeError on config/result | 2 passed | pinned sha256 + p from pristine HEAD 6a248a5 |

### Work Unit Evidence

| Evidence | Value |
|---|---|
| Focused tests | `venv/bin/pytest tests/unit/test_panel_kernel.py tests/unit/test_permutation_layer.py tests/unit/test_resampling_primitive.py tests/unit/test_config_classes.py` — 115 passed, 0 skipped (GPU host) |
| Runtime harness | `venv/bin/pytest tests/integration/test_portfolio_pipeline.py tests/integration/test_single_asset_regression.py tests/unit/test_panel_optimizer_calibration_size.py -m "not slow"` — 18 passed |
| Rollback boundary | Revert `5f3bbfd` removes Besag-Clifford only (default path is bit-identical). Revert `abdebf9` restores the per-asset engine path; no B2/C/D statistic depends on the kernel (CPU outputs are bit-identical). |

### E.10/E.11 parity evidence (this RTX 4060)

| Fixture | Max relative deviation, `|gpu - cpu| / max(1, |cpu|)` |
|---|---|
| Kernel, momentum panels N=4 T=320 P=9, C=64 replicates, replicate max | 4.2e-17 (all columns 1.7e-16) |
| Kernel, synthetic design scale N=26 T=1500 P=100, C=8, replicate max | 1.9e-15 (all columns 3.0e-15) |
| Layer 2, trend panel R=40 | 4.2e-17; p 0.926829268292683 on both |
| Layer 2, N5 T240 P36 R=99 | 1.4e-17; p 0.9 on both |
| Layer 2, same panel, Besag-Clifford h=10 | 1.0e-17; L=11, p 0.9090909090909091 on both |

All three orders of magnitude inside the 1e-12 contract. Device chunk at design scale on 7.6 GB free:
39 replicates.

### Besag-Clifford behaviour evidence

- Size under an exchangeable null (20,000 trials, R=99, h=5): rejection rate 0.0097 / 0.0494 / 0.0998
  / 0.252 / 0.5003 at alpha 0.01 / 0.05 / 0.1 / 0.25 / 0.5; 95% of trials stop early, mean L = 19.5.
- Panel L2 trend fixture, h=2: the stopped null is the exact seed-order prefix of the fixed-R null;
  R=40 and R=400 give identical results.

### Wall clock (design §7 asks to measure)

| Run | CPU | GPU |
|---|---|---|
| Kernel only, N=26 T=1500 P=100 C=8 | 0.330 s | 0.027 s |
| Panel L2 end to end, N5 T240 P36 R=99 | 2.60 s | 2.78 s |
| Same, Besag-Clifford h=10 (L=11) | 0.29 s | 0.96 s |

End to end the GPU gives no gain at this scale: CPU signal generation (pandas) dominates, as design §7
predicted. Besag-Clifford is the real saving (about 9x here).

### Deviations from tasks.md / design

1. **Files outside E's manifest, minimal**: `panel_grid_evaluator.py` (B1: `score_replicate_batch`,
   `score_grid_positions` delegates), `permutation_layer.py` and `permutation_results.py` (C: E.9/E.17
   wiring, three result fields), and layer-level tests in `test_permutation_layer.py` /
   `test_resampling_primitive.py` (helpers live there).
2. **One C.4 assertion relaxed to the GP2 contract**: the layer null vs an independent CPU null was
   exact equality; on a device host it now holds within `1e-12·max(1,|x|)` (still exact on CPU hosts).
3. **Panel positions must be in {-1, 0, 1}** (int8 transport): the panel scoring path raises
   `ValueError` otherwise, on both devices. Before, a fractional or NaN position was scored silently.
   Single-asset path untouched.
4. **Near-observed CPU re-score (addition)**: makes "identical p-values" hold by construction, not
   only on the fixture.
5. **Besag-Clifford pass size**: under `sequential_stop_h`, a kernel pass is at most
   `h - exceedances so far` replicates, so no replicate past the stop point is ever scored. The
   primitive still ignores any overrun.
6. **Besag-Clifford with failed replicates**: `p = h / n_valid` among the first L attempted
   (DG2: failures leave the denominator), `n_attempted = L` for attrition. Identical to `h/L` when no
   replicate fails.
7. **E.1 site count**: 6 literal `use_gpu=False` engine calls are pinned (walk-forward 2,
   wf_permutation 2, permutation 2 including panel L2's own permutation engine).
8. **Budget**: src 591 insertions / 143 deletions (docstrings included) vs the 180-320 forecast;
   covered by `size:exception`.

### Cache algo tokens registered in this change

| Token | Version | Meaning |
|---|---|---|
| `signals_batch_contract` | v1 | Batch signal generation raises `ParameterCombinationError` instead of swallowing (Slice A, PEC2). |
| `panel_grid_evaluator` | v1 | Batched grid evaluator numerics (B1). |
| `portfolio_return_series` | v1 -> v2 | `_all_bars` uses the ordered accumulation of `aggregate_cross_sectional` (B1, may move 1 ULP). |
| `portfolio_permutation_joint` | v1 | TIME_ALIGNED_JOINT permutation engine semantics. |
| `panel_l2_replicate_search` | v1 | Panel L2 re-searches the full grid per replicate (C); global (D-005). |
| `panel_window_selection` | v1 | Panel per-window re-selection on TRAIN (D). |

**Slice E registers no token.** The kernel extraction and the CPU dispatch change no number (pinned
bit-identical), so `execution_contract` stays `contract_a_v1`. Device results differ by at most 1e-12
relative with identical p-values. Besag-Clifford changes the replicate set only when opted in, it is
refused on the single-asset path, the panel persistent cache is disabled (`StrategyCache` only when
`universe is None`), and `PermutationLayerConfig` is not part of `generate_config_hash`. No cached
statistic can therefore go stale; a global bump would only cost a one-time miss. If panel caching is
ever enabled, `sequential_stop_h` must enter the panel Layer 2 key.

### Verification

- Fast gate `venv/bin/pytest -m fast -n auto`: 1862 passed, 0 failed.
- `venv/bin/ruff check .`: all checks passed; `ruff format --check .`: 249 files already formatted.
- Integration subset above: 18 passed (single-asset regression byte-identical).

### Open items (not blockers)

- GPU end-to-end gain is nil at tested scale; a larger panel or batched signal generation is needed
  to benefit. Device-host `null_statistics` are not bitwise equal to CPU-host ones (within 1e-12).
- `specs/gpu-execution-parity/spec.md` GP1 already reads as corrected (the four sites stay CPU); the
  tasks.md "Known spec/design conflict" note saying it was not corrected looks stale. Slice F to check.
- Besag-Clifford is not exercised by the panel calibration study (primitive size measured only).

### Fix after gate: degenerate-null guard on an early-stopped prefix

The fresh-context gate found that the zero-variance half of `is_degenerate_null` ran on the
Besag-Clifford stopped prefix. With `sequential_stop_h=1` and replicate 1 above the observed
statistic, the prefix holds one finite value (std 0), so the layer returned NOT_VALIDATABLE with
p = NaN instead of FAIL with p = h / L = 1. The std test was designed for a full-R sample, where it
detects a broken resampler. When stopping fires, the stop itself proves the null is not collapsed, so
the std half is skipped and only the invalid-fraction half applies, over the first L attempted
replicates. When stopping does not fire (`sequential_stop_h=None`, or R reached), the guard is
unchanged and the E.18 pin test passes untouched. Regression test:
`test_an_early_stop_on_the_first_replicate_is_not_a_degenerate_null`.

### Status

All Slice E tasks (E.1-E.19) complete. Resume point: Slice F (docs and end-of-change gate), task F.1.

---

## Slice F — Docs and end-of-change gate (DONE)

Tasks F.1-F.4 complete. Docs only, no production code. Work unit `slice-f-docs-end-gate`.

### What changed

- `docs/STATISTICAL_FRAMEWORK.md` (Spanish): new section 7 covering panel L1 (pooled DG22 gate), panel
  L2 (full-grid re-search under one shared joint draw, invalid-replicate and degenerate-null accounting,
  Besag-Clifford opt-in), the per-window theta_w rule for L3 and the L4/L5 readers, the Slice D finding
  that panel L4 could not reject on log-space universes (earlier verdicts suspect), GPU dispatch with
  float64 and near-tie CPU re-scoring, and the calibration evidence (C.15, D.30, D.32, Besag-Clifford).
- `docs/FACTORY_RISKS.md` R6: split into grid selection bias (measured on the panel path) and the
  f-search selection bias (still open). R6 not closed.
- `docs/OPEN_QUESTIONS.md`: one dated status line under A1 (history kept).
- `design.md` section 9: all six cache tokens with meaning; section 7: near-tie re-score rests on the
  measured parity bound (max 1.9e-15 against 1e-12), parity tests skip on CPU-only hosts.
- `tasks.md`: dated update below the "Known spec/design conflict" note: GP1 already reads corrected.
- `proposal.md`: all 8 Success Criteria ticked with task references.

### F.4 gate

- `venv/bin/pytest -m fast -n auto`: 1863 passed, 0 failed.
- `venv/bin/ruff check .` clean; `venv/bin/ruff format --check .`: 249 files already formatted.
- Full `venv/bin/pytest tests/integration/ -p no:cacheprovider`: 6 failed, 89 passed in 690 s.
  Failures: `test_comprehensive_robustness_pipeline::test_comprehensive_robustness_pipeline`,
  `test_comprehensive_robustness_pipeline::test_tester_bar_permutation_functionality`,
  `test_lsm_position_sizing_validation::test_statistical_significance_validation`, and three in
  `test_persistent_cache_integration` (`test_comprehensive_validation_caching`,
  `test_cache_hit_miss_behavior`, `test_cache_performance_improvement`).
- All six are pre-existing. The first one is the known order-dependent test (handoff: passes only in some
  full runs); this run it failed, and a detached `origin/main` (f57a6fd) checkout fails the same two
  `test_comprehensive_robustness_pipeline` tests with "Expected 5 total layers, got 2".
- `test_single_asset_regression.py` and `test_portfolio_pipeline.py` passed in that run.
