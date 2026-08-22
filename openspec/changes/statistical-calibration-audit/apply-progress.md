# Apply Progress — `statistical-calibration-audit`

> Filesystem mirror of the project notes topic `sdd/statistical-calibration-audit/apply-progress`.
> This file covers the **P6 / F7 work unit only**. The project notes artifact is cumulative across all
> phases (P2, P3, P8, P6-F7) and remains the authoritative merged record.

## Work unit: P6 follow-up F7 — tasks 6.6-F7, 6.6a, 6.6b

**Date**: 2026-08-22
**Branch / PR**: `feat/p6-position-sizing` (PR #6), worktree `agent-a855aaff339422efa`
**Mode**: Strict TDD
**Delivery**: auto-chain, `stacked-to-main`
**Design authority**: design.md P6 row — weak-spots verdict **A+C** (2026-08-21);
`weak-spots-evidence/T3_EVIDENCE.md`

### Status

| Task | State | Summary |
|---|---|---|
| 6.6-F7 | Complete | `_target_n_sims` numerics unchanged; documentation restated as RANK precision; `err < (1-p)/2` guard raises |
| 6.6a | Complete | 12 unit RED tests + 1 calibration coverage study, all RED before implementation |
| 6.6b | Complete | Exact order-statistic CI fields; `confidence` split into `quantile_level` / `ci_level`; max_dd p99 sized; cache token bumped |
| 6.10 | **Still open** | Dual-judge re-judge of the F7 delta is required before merge and has NOT run |

### What changed

**Rank vs value precision (6.6-F7).** The binomial sizing `n = (z/err)^2 * p(1-p)` controls the
**rank** of the estimate — the realized `F(q̂)` lands within `± err` of the target `p`. It does not
control precision in drawdown units, which costs `err / f(q_p)` and therefore scales with the tail
density (T3 measured 0.16×–2.44× of the nominal `err` across heavy-tail regimes). The docstring, the
`n_sims_target_car` field doc, and the runtime `n_sims_rationale` string now say exactly that, and
the old "pin down that specific quantile" claim is gone. Numerics are untouched: at the defaults the
targets are still 9603 (ruin) and 1824 (CAR), and `n_simulations` is still 9603.

**Guard (6.6-F7).** `_validate_rank_error(quantile_level, error)` raises `ValueError` naming both
values when `error >= (1 - quantile_level)/2`, plus a `error > 0` check. It is invoked at the
**public** entry point `vince_drawdown_risk`, not only inside `_target_n_sims`, because
`_cpu_sequential_processing` / `_cpu_batch_processing` catch per-array exceptions and convert them
into zeroed empty results — a guard raised deeper down would have been silently swallowed.

**Exact order-statistic CI (6.6a/6.6b).** New public primitive:

```
quantile_order_statistic_ci(values, quantile_level, ci_level) -> (lower, upper)
```

With `B ~ Binomial(n, p)`, `P(X_(l) <= q_p < X_(u)) = F_B(u-1) - F_B(l-1)`; ranks are chosen so
`F_B(l-1) <= alpha/2` and `F_B(u-1) >= 1 - alpha/2`. Coverage is at least `ci_level` for any
continuous distribution — no normal approximation, no density estimate, no bootstrap. Bounds are
observed sample values, never interpolated. Ranks clamp to `[1, n]` when the binomial mass runs off
the sample. Wired on both the CPU and GPU paths (the GPU path does `cp.asnumpy` and calls the same
numpy code — no cupy-specific logic and no invented cupy test).

**Level split (6.6b).** `confidence` conflated the reported quantile with the interval/sizing
confidence. `vince_drawdown_risk` now takes explicit `quantile_level` and `ci_level`
(`_resolve_levels`), and `VinceDrawdownRiskResult.confidence_level` is **replaced** by
`quantile_level` + `ci_level`. `max_dd` keeps `MAX_DD_QUANTILE_LEVEL = 0.99` and is now sized
explicitly via `n_sims_target_max_dd` (same rank formula at p=0.99); `n_simulations` is the max of
the three targets. Cache token bumped to `v3_order_stat_ci`.

### TDD Cycle Evidence

| Task | Test file | Layer | Safety net | RED | GREEN | Triangulate | Refactor |
|---|---|---|---|---|---|---|---|
| 6.6-F7 | `tests/unit/test_position_sizing_sampling.py` | Unit | 20/20 pre-existing P6 tests green | Yes — 3 tests failed | Yes | Yes — admissible/inadmissible pair | Guard hoisted to the public entry point |
| 6.6a/6.6b (CI primitive) | `tests/unit/test_position_sizing_sampling.py` | Unit | same | Yes — `ImportError` | Yes | Yes — 3 cases (n=20 closed form, order-statistic membership, ci_level monotonicity) | Extracted as a pure public function |
| 6.6a/6.6b (result fields) | `tests/unit/test_position_sizing_sampling.py` | Unit | same | Yes | Yes | Yes — 2 cases | None needed |
| 6.6b (level split) | `tests/unit/test_position_sizing_sampling.py` | Unit | same | Yes | Yes | Yes — 4 cases | None needed |
| 6.6a (coverage) | `tests/calibration/test_p6_stability.py` | Calibration (deep) | 3/3 pre-existing stability tests green | Yes — `TypeError` | Yes | Two independent quantiles (p95, p99) | None needed |

RED messages captured before implementation:

- `test_inadmissible_rank_error_raises` — `TypeError: vince_drawdown_risk() got an unexpected keyword argument 'quantile_level'`
- `test_admissible_rank_error_below_the_limit_still_sizes` — same `TypeError`
- `test_rationale_states_rank_precision_and_its_value_caveat` —
  `AssertionError: rationale must state RANK precision, got: n_simulations = max(n_sims_target_ruin_risk, n_sims_target_car); ruin_risk sized via the proportion formula at the conservative p=0.5; car sized via the quantile-precision criterion at p=confidence.`
- whole 6.6a unit batch — `ImportError: cannot import name 'quantile_order_statistic_ci' from 'src.core.position_sizing'`
- `test_order_statistic_ci_covers_the_heavy_tail_reference_quantiles` — `TypeError: vince_drawdown_risk() got an unexpected keyword argument 'quantile_level'`

### Work Unit Evidence

| Evidence | Result |
|---|---|
| Focused test command | `venv/bin/pytest tests/unit/test_position_sizing_sampling.py tests/unit/test_position_sizing.py -q` → **36 passed** (was 20+16 with 8 failing mid-cycle) |
| Calibration study | `venv/bin/pytest tests/calibration/test_p6_stability.py -m calibration_deep -q` → **4 passed in 4.06s** |
| Measured CI coverage | Student-t(3) trades, 100k-path reference, 300 replicates × 2000 paths: **CAR p95 289/300 = 0.963**, **max_dd p99 289/300 = 0.963**; mean CI width 0.0213 (CAR) / 0.0367 (max_dd) in drawdown units vs the ±0.01 nominal *rank* error — the value-vs-rank gap made visible |
| Full fast suite | `venv/bin/pytest -m fast -n auto -q` → **795 passed** (was 783 before this unit; +12 new unit tests) |
| Lint | `venv/bin/ruff check .` → All checks passed; `venv/bin/ruff format --check .` → 159 files already formatted (2 files formatted during the cycle) |
| Runtime harness | The calibration study IS the runtime harness for this unit — it exercises the full public `vince_drawdown_risk` path end to end |
| Rollback boundary | Revert the 7 files listed below. Nothing outside `position_sizing*` + its tests changes behaviour; `tests/unit/test_optimization.py`'s single `error` value is the only edit outside the P6 manifest |

### Files changed

| File | Action | What |
|---|---|---|
| `src/core/position_sizing.py` | Modified | `_resolve_levels`, `_validate_rank_error`, rewritten `_target_n_sims`, new public `quantile_order_statistic_ci`, level plumbing through CPU/GPU/empty paths, token bump |
| `src/core/result_types/position_sizing_results.py` | Modified | `confidence_level` → `quantile_level` + `ci_level`; added `n_sims_target_max_dd`, `car_ci_lower/upper`, `max_dd_ci_lower/upper`; new validations |
| `src/core/validation/layers/position_sizing_layer.py` | Modified | Passes `quantile_level=config.car_confidence` explicitly |
| `tests/unit/test_position_sizing_sampling.py` | Modified | +12 tests (rank-precision contract, CI primitive, CI fields, level split) |
| `tests/calibration/test_p6_stability.py` | Modified | +1 coverage study; `_N` 1000 → 2000; estimators use the split keywords |
| `tests/unit/test_position_sizing.py` | Modified | `confidence_level` → `quantile_level`/`ci_level`; 3 `_gpu_matrix_optimized` call sites |
| `tests/unit/test_optimization.py` | Modified (manifest extension) | `error=0.1` → `error=0.02`, now rejected by the guard |

### Deviations from design

1. **`confidence` was not deleted.** The design says split it; the split is implemented, but the
   legacy `confidence` keyword survives as a seed for both levels because
   `src/core/metrics.py` (4 call sites) and `src/core/optimization.py` (1 call site) pass
   `confidence=` and are outside P6's exclusive manifest. Tracked as follow-up **F7-a**.
2. **The `err < (1-p)/2` guard is applied to the caller-chosen `(quantile_level, error)` pair
   only, not to the fixed `MAX_DD_QUANTILE_LEVEL = 0.99` target.** Applying it there would demand
   `error < 0.005` and would therefore reject the default `error=0.01` on *every* call, which
   contradicts "keep `_target_n_sims` numerics unchanged". The p99 term is documented as
   informational: it is ~380 against the p=0.5 term's 9603 at the defaults and never governs
   `n_simulations`, and the p99 estimator's real uncertainty is what the new order-statistic
   interval reports. This is the one place where the literal joint reading of the two instructions
   is self-contradictory; the assumption is stated here and in the `_target_n_sims` docstring.
3. **Two out-of-manifest test edits** (follow-up **F7-b**), both forced by the guard doing its job:
   `test_optimization.py`'s `error=0.1` (rank band [0.85, 1.05]) and `test_p6_stability.py`'s
   `_N = 1000` (`_error_for_n_sims(1000) = 0.031 >= 0.025`).

### Issues found

- The per-array processing loops in `position_sizing.py` swallow every exception into a zeroed
  empty result (`print(f"Skipping array {i}: {e}")`). This is why the guard had to move to the
  public entry point. The swallow itself is pre-existing and out of scope for F7, but it violates
  the project rule "no swallowing errors without throwing" and is worth a follow-up.
- `tests/unit/test_strategies.py::TestBreakoutStrategy::test_breakout_detection_accuracy` failed
  once under `-n auto` and passed on every subsequent run (isolated ×3 and in the full parallel
  suite). Transient, unrelated to P6.

### Review budget

- **This work unit: 624 changed lines (547 additions / 77 deletions) — over the ≤300 target.**
- Breakdown: production 268 (`position_sizing.py` 281 with 52 deletions,
  `position_sizing_results.py` 43, `position_sizing_layer.py` 5); tests 356
  (`test_position_sizing_sampling.py` 178, `test_p6_stability.py` 91,
  `test_position_sizing.py` 21, `test_optimization.py` 5).
- PR #6 total against `main`: **1028 changed lines** (486 already committed for 6.1–6.9 + 542 net
  new here) against a `review_budget_lines` of 800.
- The overage is structural, not padding: 6.6-F7 *is* a documentation task, and 6.6a mandates the
  RED tests. The natural cut point if a split is wanted is the calibration coverage study
  (`test_p6_stability.py`, 91 lines) plus its dependency on the CI fields.
- **Decision needed from the orchestrator**: accept `size:exception` for PR #6, or split.
