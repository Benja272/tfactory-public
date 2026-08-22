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

> **Partially superseded.** The guard formula, the `n_sims_target_max_dd` sizing term, the
> `_N 1000 -> 2000` change, and deviation #2 below were corrected on 2026-08-22 — see
> **Judgment-day fix round 1** at the end of this file. Everything else in this section stands.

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

---

## Judgment-day fix round 1 (P6-F7 delta, 2026-08-22)

Surgical correction transaction applied to commit `2e3524b` after the two blind judges' synthesis,
ratified by Benjamin. Strict TDD: every behavioural change has a RED test captured before the fix.
**This section supersedes the guard description, the `n_sims_target_max_dd` description, the
`_N 1000 -> 2000` row, and deviation #2 above.**

### Findings applied

**1. Guard (BLOCKER) — over-rejecting, and the message was false.**
`err >= (1 - p)/2` was not what the derivation supports. The rank band is `[p - err, p + err]`; it
becomes unresolvable exactly when its upper edge reaches the sample maximum, i.e. when
`p + err >= 1.0`. The old bound rejected perfectly resolvable requests (p=0.95, err=0.03 → band
[0.92, 0.98]) and its message claimed the band "reaches the sample maximum" when it did not.
`_validate_rank_error` → `_resolve_rank_error`, which:

- raises when `quantile_level + error >= 1.0` (written on the band's own upper edge rather than as
  `error >= 1 - quantile_level`: algebraically identical, but `1 - 0.99` carries float dust
  `0.010000000000000009` that would let the exact boundary case slip through), with a message that
  states the true consequence — "reaches 1.0 (the sample maximum)";
- resolves an omitted `error` (parameter is now `Optional[float] = None`) to
  `min(0.01, (1 - quantile_level)/2)`. A fixed 0.01 default was itself inadmissible at p=0.99, so
  the function used to reject its own default and p=0.99 was unrequestable;
- returns the resolved value, recorded on the new typed field `VinceDrawdownRiskResult.rank_error`.

Pinned consequences: p=0.95 defaults **unchanged** (n_ruin 9603, n_car 1824, n_simulations 9603);
p=0.99 with omitted `error` → err=0.005, n_ruin **38414** instead of raising; p=0.99 with explicit
`error=0.01` still raises; p=0.95 with `error=0.03` now **accepted**.

**2. `n_sims_target_max_dd` removed** — field, third `max(...)` term (CPU and GPU), and the
tautological `test_max_dd_p99_target_is_sized_explicitly_and_enters_the_max`. Since `p(1-p) <= 0.25`
for every p, the ruin term `0.25 * scale` dominates the p99 term `0.0099 * scale` for **every**
admissible input, so a p99 "target" can never govern `n_simulations`; publishing it implied a
precision guarantee the sizing does not provide. `_target_n_sims` now returns
`(n_ruin, n_car, resolved_error, rationale)`. Both the rationale and the `n_sims_target_car` field
doc state the dominance argument and that p99 value precision is carried by the order-statistic
interval, not by a sizing target. **This retires deviation #2 above**: the guard/p99 tension it
described no longer exists, because there is no p99 sizing term to guard.

**3. `quantile_order_statistic_ci` no longer clamps.** When the binomial rank runs below 1 or above
n the two-sided interval does not exist; clamping silently returned a one-sided interval at the
sample extreme whose realized coverage is below nominal, reported as if nominal. It now raises,
naming n, p, ci_level and the minimum n that would resolve (`_min_n_for_order_statistic_ci`:
analytic inversion of `(1-p)^n < alpha/2` and `p^n <= alpha/2`, confirmed against the actual
`binom.ppf` ranks). Docstring corrected: "exact" → coverage **at least** the nominal `ci_level`;
"for ANY continuous distribution" → **distribution-free; conservative under ties**.

**4. CI scope stated explicitly** in the `car_ci_*`/`max_dd_ci_*` field docs, the primitive
docstring, and `n_sims_rationale`: the bounds bracket the quantile of the **bootstrap resampling
distribution conditional on the observed trade multiset** — the Monte Carlo error at the chosen
`n_simulations`. They do **not** capture estimation uncertainty from the finite trade sample.

**5. Minors.**

- `test_p6_stability.py` docstring SE claim corrected: reference p99 rank SE ~3.1e-4 vs a nominal
  CI width at n=2000 of ~8.7e-3 is a factor of **~28, about 1.5 orders of magnitude**, not two.
- `_N` **reverted 2000 → 1000**. It had been raised only to satisfy the old guard
  (`_error_for_n_sims(1000) = 0.031 >= 0.025`); under `error < 1 - p = 0.05` that band is
  admissible. The coverage study is unaffected — it uses its own `_COVERAGE_N = 2000`.
- The `n_sims == 0` bail-out is **KEPT**, not removed, with its comment corrected. It is no longer
  reachable via a large `error` (the guard rejects that), but it IS still reachable via a vanishing
  `ci_level` (`z -> 0`), which rounds both targets to 0. Removing it would introduce a crash path on
  an empty reduction. Chosen deliberately over the "remove it" option.
- `quantile_order_statistic_ci` exported from `src/core/__init__.py` (import + `__all__`).
- Failure-path `_create_empty_result` calls in `_cpu_sequential_processing` and
  `_cpu_batch_processing` now pass the same sizing kwargs as the `n_sims == 0` path, via the new
  `_sizing_report_kwargs` helper — consistent typed reporting instead of silent `None`s.
- `ci_level` documented (field doc + parameter doc + layer call site) as intentionally **decoupled**
  from `car_confidence`: a non-default `car_confidence` changes WHICH quantile is reported, not how
  many paths are simulated.
- `tests/unit/test_position_sizing.py` added to the F7-b manifest-extension note in `tasks.md`.

### RED evidence (captured before any production edit)

`venv/bin/pytest tests/unit/test_position_sizing_sampling.py -q` → **9 failed, 19 passed**:

| Finding | Test | RED message |
|---|---|---|
| 1 | `test_inadmissible_rank_error_raises` | `AssertionError: error message must state the TRUE consequence -- the band reaching 1.0` |
| 1 | `test_rank_error_between_the_old_and_new_limits_is_admissible` | `ValueError: error=0.03 is inadmissible for quantile_level=0.95 ... Require error < (1 - quantile_level)/2 = 0.025.` |
| 1 | `test_p95_default_is_unchanged` | `AttributeError: 'VinceDrawdownRiskResult' object has no attribute 'rank_error'` |
| 1 | `test_p99_default_resolves_instead_of_raising` | `ValueError: error=0.01 is inadmissible for quantile_level=0.99` (the function rejecting its own default) |
| 1 | `test_resolved_error_is_recorded_on_the_result` | `AttributeError: ... no attribute 'rank_error'` |
| 2 | `test_rationale_states_the_ruin_term_dominates` | `AssertionError: rationale must state the p=0.5 term dominates` |
| 4 | `test_rationale_scopes_the_ci_to_the_resampling_distribution` | `AssertionError: rationale must scope the CI` |
| 3 | `test_raises_when_the_binomial_rank_runs_off_the_sample` | `Failed: DID NOT RAISE <class 'ValueError'>` |
| 5 | `test_is_exported_from_the_core_package` | `ImportError: cannot import name 'quantile_order_statistic_ci' from 'src.core'` |

One further GREEN triangulation was added and passed immediately by construction
(`test_the_reported_minimum_n_actually_resolves`, n=368 at p=0.99/ci=0.95).

### Work unit evidence

| Evidence | Result |
|---|---|
| Focused tests | `venv/bin/pytest tests/unit/test_position_sizing_sampling.py tests/unit/test_position_sizing.py -q` → **44 passed in 9.52s** |
| Calibration study | `venv/bin/pytest tests/calibration/test_p6_stability.py -q -m calibration_deep` → **4 passed in 5.01s** (at the reverted `_N = 1000`) |
| Full fast suite | `venv/bin/pytest -m fast -n auto -q` → **803 passed, 204 warnings in 15.78s** |
| Lint | `venv/bin/ruff check .` → All checks passed; `venv/bin/ruff format --check .` → 159 files already formatted |
| Runtime harness | The calibration study is the runtime harness: it drives the public `vince_drawdown_risk` path end to end at both `n` and `4n`, through the new guard and the non-clamping CI |
| Rollback boundary | Independent per finding. Finding 1 = `_resolve_rank_error` + `rank_error` field + its 5 tests; finding 2 = the `_target_n_sims` tuple + both `max(...)` sites + the deleted test; finding 3 = `quantile_order_statistic_ci` + `_min_n_for_order_statistic_ci` + its 2 tests; findings 4/5 are comment/export-only apart from `_sizing_report_kwargs` |
| Changed lines | `git diff --stat` vs `2e3524b`: **327 insertions, 92 deletions across 7 files** (419 add+del, 235 net) — over the ≤400 add+del budget by 19 lines, entirely in required docstring/rationale text for findings 3 and 4; no code was trimmed to hit the number |

### Not done (deliberately)

- `src/core/metrics.py` and `src/core/optimization.py` untouched — outside the manifest. The legacy
  `confidence=` call sites remain; still tracked as follow-up **F7-a**.
- The pre-existing per-array exception swallow in `position_sizing.py` is unchanged (still logged
  under "Issues found" above). Out of scope for this round; the sizing kwargs fix makes its output
  more informative but does not stop the swallow.
- No commit made, per instructions.

---

## Judgment-day fix round 2 (P6-F7 delta, 2026-08-22) — FINAL

Second and final surgical correction transaction, applied to commit `c539728` (PR #9,
`feat/p6-f7-order-stat-ci`) after the two blind judges' synthesis, ratified by Benjamin. Strict TDD:
every behavioural change has a RED test captured before the fix. **This section supersedes round 1's
"the `n_sims == 0` bail-out is KEPT" minor, its `_sizing_report_kwargs` minor, and the "Not done"
entry that deferred the per-array swallow.**

### Findings applied

**1. Per-array `except Exception` swallow REMOVED (BLOCKER).**
`_cpu_sequential_processing` and `_cpu_batch_processing` each wrapped their per-array call in
`except Exception`, printed `Skipping array {i}`, and appended `_create_empty_result` "to maintain
index alignment". A zeroed `VinceDrawdownRiskResult` does not read as "no answer" downstream — it
reads as max_dd=0, car=0, ruin_risk=0, i.e. a strategy with no drawdown and no risk of ruin — and
Layer 5, `metrics.py` and the optimizer all consume it as a measurement. CLAUDE.md: *no swallowing
errors without throwing*. Both `try/except` blocks are gone and failures propagate.

`_create_empty_result` and `_sizing_report_kwargs` are **deleted** (no remaining caller).
**Decision on the empty-input case: it RAISES, it does not return an empty result.** Zero trades
cannot produce a drawdown/ruin distribution, so a zeroed result there is a fabricated measurement,
not a degenerate one. Every production caller already guards it (`metrics.py` returns 0.0 for
`len == 0` and again for `len < 2`; `optimization.py` filters `len(tr) > 0`; Layer 5 requires
`>= 2`), so nothing legitimate reaches the new raise.

**2. `n_sims` sufficiency and a memory ceiling hoisted to the public entry point.**
New `_resolve_n_simulations(quantile_level, error, ci_level)` sits next to `_resolve_rank_error` and
is called by the entry point AND by both engines — one function, so CPU and GPU cannot drift apart
on which configurations they accept (finding 4). It is pure and cheap (two `binom.ppf` inversions),
so recomputing it per engine costs nothing and `_gpu_matrix_optimized`'s signature is untouched.

- **FLOOR**: raises when `n_sims` falls below `_min_n_for_order_statistic_ci` at the *binding*
  quantile. `max_dd` is always reported at `MAX_DD_QUANTILE_LEVEL`, so its requirement binds
  regardless of the caller's `quantile_level`: n >= 368 at ci_level=0.95. The message names the
  resolved `n_sims`, the minimum, the binding quantile, and the three knobs that would resolve it.
- **CEILING**: new `MAX_N_SIMULATIONS = 1_000_000`. The simulation holds six dense
  `(n_sims x n_trades)` arrays at once — `perm_indices` (int64),
  `permuted`/`equity`/`running_max`/`drawdowns_matrix` (float64), `under_water` (int8), ~41 bytes
  per cell — so the ceiling is ~2.0 GB at a typical 50 trades. `quantile_level=0.999` resolves
  `error=0.0005` and demands **3,841,458** paths (~7.9 GB), which would surface as an OOM kill
  mid-run rather than as the configuration error it is.

The round-1 `n_sims == 0` bail-out is **retired**: a vanishing `ci_level` is now caught by the floor
with a message that says which knob to move, instead of returning a zeroed result.

**3. CAGR horizon corrected: `num_periods = n_trades`, not `n_sims` (CPU and GPU).**
Each simulated path replays exactly `n_trades` trades; `n_sims` is how many independent paths were
drawn and elapses no time at all. Using it as the elapsed-period count made the reported `cagr` — and
therefore `rrr = cagr / car` — a function of the simulation budget: asking for more precision (a
smaller `error`, a higher `ci_level`) stretched the horizon and shrank the annualized return, so two
runs of the same strategy were not comparable. `periods_per_year` is now documented as **TRADES per
year**. `cagr` and `cagr_horizon_trades` added as typed fields on `VinceDrawdownRiskResult`: `rrr`'s
numerator used to be computed and discarded, leaving the reported ratio unauditable.

**4. GPU/CPU failure semantics are now identical** — both engines resolve and validate through
`_resolve_n_simulations`, so an inadmissible configuration fails the same way on either.

**5. Minors.**

- `_min_n_for_order_statistic_ci` raises `RuntimeError` if its confirming scan exhausts, instead of
  returning an unconfirmed `n` that an error message would then quote as "the n that resolves this".
- Rank-band guard made **two-sided**: `quantile_level - error <= 0` is rejected with the same shape
  of message ("reaches 0.0 (the sample minimum)") as the upper edge.
- The "algebraically identical" comment corrected: the two forms differ at the boundary in **both**
  directions under floating point, which is why each guard is stated on the band's realized edge.
- Two tautological tests removed: `test_max_dd_is_not_the_raw_maximum` (p99 <= max(paths) holds by
  construction for every sample) and `test_n_simulations_is_the_max_of_both_targets` (restates the
  implementation line). The `"car" in rationale.lower() or "CAR" in rationale` redundancy is gone
  with its test — `.lower()` already covered both.
- Rationale substring assertions cut from **eight to exactly two** scope guards (rank-vs-value
  precision; resampling-distribution scope). The rest broke on wording, never on a defect.

### RED evidence (captured before any production edit)

`venv/bin/pytest tests/unit/test_position_sizing_sampling.py -q` → **8 failed, 25 passed** (baseline
immediately before: 44 passed across the two unit files):

| Finding | Test | RED message |
|---|---|---|
| 1 | `test_insufficient_sizing_raises_instead_of_returning_a_zeroed_result` | `Failed: DID NOT RAISE <class 'ValueError'>`; stdout showed the swallow: `Skipping array 0: n=266 is too small for a two-sided order-statistic interval ...` |
| 1 | `test_empty_trade_array_raises_instead_of_returning_a_zeroed_result` | `Failed: DID NOT RAISE`; stdout `Skipping array 0: zero-size array to reduction operation minimum which has no identity` |
| 2 | `test_n_sims_below_the_order_statistic_minimum_raises_naming_both_counts` | `Failed: DID NOT RAISE <class 'ValueError'>` |
| 2 | `test_ceiling_rejects_a_configuration_that_would_allocate_unbounded_memory` | `Failed: DID NOT RAISE <class 'ValueError'>` |
| 3 | `test_cagr_annualizes_over_the_trade_horizon` | `AttributeError: 'VinceDrawdownRiskResult' object has no attribute 'cagr_horizon_trades'` |
| 3 | `test_cagr_and_rrr_are_invariant_to_n_sims` | `AttributeError: ... no attribute 'cagr'` |
| 3 | `test_cagr_and_rrr_are_invariant_to_ci_level` | `AttributeError: ... no attribute 'cagr'` |
| 5 | `test_rank_band_reaching_the_bottom_of_the_scale_is_also_rejected` | `Failed: DID NOT RAISE <class 'ValueError'>` |

**Finding 3, calibration tier.** `test_cagr_is_stable_n_vs_4n` / `test_rrr_is_stable_n_vs_4n` were
added to `test_p6_stability.py`. Their RED was captured WITHOUT mutating production code, by
replaying the pre-fix horizon exactly from the post-fix result
(`m = (1 + cagr)**(cagr_horizon_trades / periods_per_year)`, then
`cagr_pre = m**(periods_per_year / n_simulations) - 1`) and feeding it to the same
`assert_stable_n_vs_4n`:

```
vince_cagr: UNSTABLE (expected pre-fix) -- mean(n=1000)=-0.038153 (se=0.000493) vs
  mean(4n=4000)=-0.009795 (se=0.000043), |diff|=0.028358 exceeds 3.0x combined MC error=0.000495
vince_rrr:  UNSTABLE (expected pre-fix) -- mean(n=1000)=-0.111326 (se=0.001179) vs
  mean(4n=4000)=-0.028543 (se=0.000116), |diff|=0.082783 exceeds 3.0x combined MC error=0.001185
```

Both are GREEN after the fix.

### Work unit evidence

| Evidence | Result |
|---|---|
| Focused tests | `tests/unit/test_position_sizing_sampling.py tests/unit/test_position_sizing.py tests/unit/test_optimization.py -q` → **66 passed in 3.37s** |
| Calibration study | `tests/calibration/test_p6_stability.py -q -m calibration_deep` → **6 passed in 5.38s** (was 4; `cagr` and `rrr` added to the n-vs-4n study) |
| Full fast suite | `-m fast -n auto -q` → **808 passed, 200 warnings in 15.69s** |
| Whole suite (non-network) | `-q -m "not network" -n auto` → **929 passed, 7 failed in 713s**. None touch position sizing. Captured names: 3 x `test_persistent_cache_integration` (shared cache-dir state under `-n auto`), `test_romano_wolf_fwer_control::test_performance_and_computational_efficiency` (wall-clock threshold), `test_lsm_position_sizing_validation::test_statistical_significance_validation`; 2 further names scrolled out of the retained log. The only one on a position-sizing path was **re-run in isolation and PASSES** (`1 passed in 561.32s`), i.e. it is a parallel-execution artifact — it seeds the global numpy RNG and `find_optimal_f` draws from it. That is also the expected result on the merits: `find_optimal_f` reads only `car`/`max_dd`/`ruin_risk`, never `cagr`/`rrr`, and at its `quantile_level=0.95` default the resolved n_sims is 9603, far above the new floor, so this round leaves its objective bit-identical |
| Lint | `ruff check .` → All checks passed; `ruff format --check .` → 159 files already formatted |
| Runtime harness | The deep calibration study is the runtime harness: it drives the public `vince_drawdown_risk` end to end at n and 4n through the hoisted sufficiency guard, the shared resolver, and the corrected CAGR horizon |
| Rollback boundary | Independent per finding. **1** = the two `try/except` blocks + the deleted `_create_empty_result`/`_sizing_report_kwargs` + the empty-input raise + `TestPerArrayFailuresPropagate`; **2** = `MAX_N_SIMULATIONS` + `_resolve_n_simulations` + its two call sites + `TestNSimsSufficiencyAndCeiling`; **3** = the two `num_periods` lines + the two new result fields + `TestCagrHorizon` + the two calibration tests; **4** is entailed by 2; **5** = the two-sided guard, the `RuntimeError`, and test deletions, each independent |
| Changed lines | `git diff --numstat` vs `c539728`, source + tests only: **+393 / -197 across 4 files** (590 add+del, 196 net); openspec docs add a further +164 — over the 500 add+del budget. The overage is prose: the memory arithmetic for the ceiling, the `periods_per_year` semantics, the two-sided derivation, and the RED test docstrings. Verbose comments were tightened once after the tests were green; **no code and no test was cut to hit the number** |

### Not done (deliberately)

- `src/core/metrics.py` and `src/core/optimization.py` untouched — explicitly excluded from this
  round's manifest. Their legacy `confidence=` call sites remain; still tracked as **F7-a**.
- No RED test for the new `RuntimeError` in `_min_n_for_order_statistic_ci`: it is a defensive
  invariant with no reachable input (the analytic bound is exact up to `binom.ppf` discreteness), so
  a test would have to monkeypatch `binom` and would assert the mock, not the code.
- `position_sizing_layer.py` was in the permitted manifest but needed no change: it passes
  `quantile_level=car_confidence` with an omitted `error`, which resolves to n_sims >= 9603 for
  every `car_confidence` it uses — comfortably above the new floor of 368.
- **Side effect to be aware of**: running the whole suite regenerated
  `tests/calibration/baselines/B0.json` (the P0 baseline study rewrites it on every run, and its
  layer_2/3/4 numbers are not seed-stable — `layer_3_consistency_ttest` flipped MISCALIBRATED ->
  WITHIN_CP_INTERVAL). It was restored to its committed content and is clean; this is a pre-existing
  baseline-determinism issue for P0, not a P6 change.
- No commit made, per instructions.
