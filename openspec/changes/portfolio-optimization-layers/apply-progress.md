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

## Slice B2 — not started

Depends on Slice B1 (done). Next `sdd-apply` invocation should pick up B2.1 onward.
