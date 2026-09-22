# Apply progress: portfolio-optimization-layers

## Checkpoint (shutdown wrap-up)

Working tree is clean — nothing uncommitted, nothing mid-RED. HEAD is `0f8c2bd` on
`feat/portfolio-optimization-layers` in the `pol` worktree. Per-task status:

- Slice A (A.1-A.14): **all done**, all committed (see below).
- Slice B1-F: **not started**.

Resume from: **B1.1** (`tests/unit/test_strategies.py`: `resolve_positions_batch` matches
`resolve_positions` per-column for all 5 built-in strategies — design.md §1-2).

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

## Slice B1 — not started

Depends on Slice A (done). Next `sdd-apply` invocation should pick up B1.1 onward.
