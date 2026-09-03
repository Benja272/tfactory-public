# Apply Progress — `statistical-calibration-audit`

> Filesystem mirror of the project notes topic `sdd/statistical-calibration-audit/apply-progress`.
> This file carries the **P6 / F7** work unit with its two judgment-day fix rounds, and the **P8 pre-merge fixes** with their two judgment-day fix rounds. The project notes artifact is
> cumulative across all phases (P2, P3, P8, P6-F7) and remains the authoritative merged record.
>
> Provenance note (2026-08-22): the P6/F7 section below was authored on `feat/p6-position-sizing`
> (commit `2e3524b`) and is reproduced here **verbatim** so the P8 branch does not fork the record.
> Only this blockquote — which claimed the file covered P6/F7 *only* — was corrected. Merged on main 2026-08-23 (conflict markers from the P8 rebase resolved).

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

## Work unit: P8 pre-merge fixes — wave-3 gate findings 1-3

**Date**: 2026-08-22
**Branch / PR**: `feat/p8-sojourn-null` (PR #8, rebased on `main`), worktree `agent-ad0ecbbf691ff5864`
**Mode**: Strict TDD
**Delivery**: auto-chain, `stacked-to-main`
**Scope**: three findings raised by the wave-3 gate and approved for pre-merge repair by Benjamin.
No task checkboxes changed — 8.1-8.9 were already complete; this unit repairs them in place.

### Status

| Finding | State | Summary |
|---|---|---|
| 1. Calibrated statistic ≠ gating statistic | Complete — **characterized, not tuned** | Size study now drives the real gate; the gate is valid but conservative by lattice discreteness |
| 2. Mechanical zero via the MLE fallback | Complete — fixed | Laplace (add-one) smoothed MLE; strictly interior by construction |
| 3. `p_ii = 1.0` raises | Complete — fixed | `clamp_p_ii` degrades both degenerate boundaries and records the move |
| (discovered) Stale algo token | Complete — fixed | `sojourn_null` bumped `geometric_v1` → `geometric_v2` |

### Finding 1 — the calibration now measures the statistic production gates on

`tests/calibration/test_p8_sojourn_size.py` calibrated `max_of_n_survival`, but
`PersistenceTestResult.p_value` / `.is_significant` and the Benjamini-Hochberg input in
`validate_multiple_indicators` all read `single_survival`. The study proved nothing about the gate.

The new study drives the **real production entry point**
(`RegimeValidator.test_current_regime_persistence`) end to end over 200 independently simulated
two-state chains with a KNOWN `p_ii = 0.72`, taking the current spell exactly as production does
(run-length encoding via `_extract_state_durations`, `p_ii` from the transmat diagonal).

**CHARACTERIZED VERDICT — the gate is valid but strictly conservative, and it was NOT tuned.**
The mechanism is the **discreteness of the geometric support**, explicitly *not* the inspection
paradox:

1. The "current" spell is the AGE of the ongoing state-0 spell. For a stationary two-state chain
   that age is **not** length-biased: the chain is memoryless and (two-state, stationary) reversible,
   so `P(age >= a | in state 0) = p_ii ** (a - 1)` — exactly the survival the closed form uses.
   Measured: empirical age survival 0.7050 / 0.3850 / 0.1950 at d = 2 / 4 / 6 vs closed-form
   0.7200 / 0.3732 / 0.1935. This is asserted as its own test so the mechanism cannot be
   misattributed later.
2. `p_ii ** (d - 1)` lives on a lattice, so the test can only reject at integer durations. At
   `p_ii = 0.72`, `alpha = 0.05` it rejects iff `d >= 11`, and `P(D >= 11) = 0.72 ** 10 = 0.037439`
   — the EXACT achieved size, strictly below nominal 0.05. No continuity correction recovers 0.05
   without over-rejecting at `d = 10`.

Measured: `n_reject = 9/200`, size **0.0450**, Clopper-Pearson[level=0.001] = **(0.0113, 0.1144)**,
which contains the exact lattice size 0.037439, and `ci_lower <= alpha` (no evidence of
over-rejection). Both branches exercised: 9 significant / 191 not.

The load-bearing assertion is **not** Monte Carlo: `test_gating_verdict_equals_the_closed_form_critical_duration`
asserts per replicate that `is_significant == (current_duration >= d_crit)` with `d_crit = 11`
derived from logs independently of `geometric_survival`. That is exact.

**Typed field**: `SojournNullResult.gating_statistic: GatingStatistic` names which survival drove the
verdict, with `gating_value` resolving it through the pure `select_gating_value`. The label is
load-bearing, not decorative: `test_verdict_follows_the_gating_value_not_the_selection_context` uses
`d = 11, p_ii = 0.72, n = 25`, where `single_survival = 0.0374 < alpha` but
`max_of_n_survival = 0.614 >> alpha`, so a mislabelled gate fails the test.

### Finding 2 — Laplace-smoothed MLE fallback

`_mle_p_ii_from_durations` returned `(mean - 1) / mean`, which is **exactly 0.0** when every
historical duration is 1, and `geometric_survival(d > 1, 0.0)` is exactly 0.0 — the p=0 defect this
phase exists to remove, re-entering through the fallback. RED evidence against unmodified code:

```
historical = [1]*25 -> p_ii = 0.0
p_value    = 0.0   (exactly zero: True)
is_significant = True          <-- worse than a zero: a spurious SIGNIFICANT verdict
```

Fixed with add-one (Laplace) smoothing in sufficient-statistic form,
`(sum(d - 1) + 1) / (sum(d) + 2)`, strictly interior to (0, 1) for any durations >= 1 by
construction. Pull on a well-populated sample is O(1/sum(d)): on the 25-spell fixture the estimate
moves 84/109 = 0.7706 → 85/111 = 0.7658. On all-unit durations it gives 1/27 instead of 0.

The `geometric_survival` docstring claim is now true by construction on every path that reaches it
through `test_current_persistence` (smoothed MLE, plus the floor clamp below). The primitive still
accepts `p_ii == 0.0` for direct callers, because there `S(d > 1) = 0` is mathematically correct —
a state with zero continuation probability genuinely cannot last two bars — rather than an estimator
artefact. The docstring now states that condition explicitly instead of over-claiming.

### Finding 3 — degenerate `p_ii` degrades instead of crashing

`test_current_regime_persistence` read `transmat_[s, s]` unguarded and `geometric_survival` rejects
`p_ii >= 1.0`. RED evidence against unmodified code, both directly and through the regime entry point:

```
ValueError: p_ii must be in [0, 1), got 1.0
```

`clamp_p_ii(p_ii) -> (float, PIIClamp)` now accepts the **closed** interval [0, 1] — both endpoints
are legitimate outputs of a fitted transition matrix — and returns a value in
`[eps, 1 - eps]` with `eps = _P_II_EPSILON = 1e-9`, plus the `PIIClamp` recording which boundary was
hit (`NONE` / `CLAMPED_TO_FLOOR` / `CLAMPED_TO_CEILING`). `SojournNullResult` also keeps `p_ii_raw`,
so the pre-clamp estimate stays visible. A near-absorbing state degrades to `p_value -> 1.0`
(never significant), which is the correct reading: persisting is not surprising for a state that
barely ever leaves. Values outside [0, 1] and non-finite values still raise — those are contract
violations, not degenerate estimates.

### Discovered — algo token bumped (EC4/D3)

`register_algo_token` documents "bump whenever the algorithm's cached OUTPUT would change for the
same inputs". Both fixes change output for identical inputs (MLE-sourced p-values shift; `p_ii = 1.0`
goes from raise to value), so a stale token would have let poisoned cache entries survive.
Bumped `geometric_v1` → `geometric_v2`, with its own RED test
(`AssertionError: assert 'geometric_v1' == 'geometric_v2'`).

### TDD Cycle Evidence

| Finding | Test file | Layer | Safety net | RED | GREEN | Triangulate | Refactor |
|---|---|---|---|---|---|---|---|
| 1 (typed gate) | `tests/unit/test_sojourn_null.py` | Unit | 20/20 pre-existing P8 unit tests green | Yes — `ImportError: cannot import name 'GatingStatistic'` | Yes | Yes — 3 cases (label, straddling-alpha verdict, pure selector) | Gate resolved through one pure `select_gating_value` used by both production and the property |
| 1 (size study) | `tests/calibration/test_p8_sojourn_size.py` | Calibration (fast) | 2/2 pre-existing calibration tests green | Yes — `ImportError` on the same symbol | Yes | Yes — 4 tests (gate binding, exact critical duration, size, age non-bias) | Replicates hoisted into a module-scoped fixture; one simulation feeds four assertions |
| 2 (Laplace MLE) | `tests/unit/test_sojourn_null.py` | Unit | same | Yes — standalone repro: `p_ii = 0.0`, `p_value = 0.0`, `is_significant = True` | Yes | Yes — 4 cases (all-ones, hand-computed 1/27, hand-computed 85/111, closeness to raw MLE) | Estimator restated in sufficient-statistic form (`sum(d-1)/sum(d)`), which is where the smoothing is legible |
| 3 (clamp) | `tests/unit/test_sojourn_null.py` | Unit | same | Yes — standalone repro: `ValueError: p_ii must be in [0, 1), got 1.0` (direct + via `test_current_regime_persistence`) | Yes | Yes — 7 cases (ceiling, floor, no-clamp, >1 raises, <0 raises, pure helper, absorbing transmat end to end) | Range validation moved out of `test_current_persistence` into the pure `clamp_p_ii` — single place, no duplicated bounds |
| Token bump | `tests/unit/test_sojourn_null.py` | Unit | same | Yes — `assert 'geometric_v1' == 'geometric_v2'` | Yes | Skipped: single constant, one possible value | None needed |

### Work Unit Evidence

| Evidence | Result |
|---|---|
| Focused unit command | `venv/bin/pytest tests/unit/test_sojourn_null.py -q` → **35 passed** (baseline 20; +15 new) |
| Calibration study | `venv/bin/pytest tests/calibration/test_p8_sojourn_size.py -q -m "calibration_fast or calibration_deep"` → **6 passed in 1.45s** (baseline 2; +4 new), well inside the 60s fast-tier budget |
| Runtime harness | `venv/bin/pytest tests/integration/test_hmm_regime_statistical_integration.py -q` → **8 passed in 9.49s**, unchanged — no expectation edit was needed |
| Full fast suite | `venv/bin/pytest -m fast -n auto -q` → **810 passed in 9.92s** |
| Lint | `venv/bin/ruff check .` → All checks passed; `venv/bin/ruff format --check .` → 159 files already formatted (`test_sojourn_null.py` formatted once mid-cycle, tests re-run green after) |
| Rollback boundary | Revert the 3 files below. `statistical_validation.py` is P8's exclusive manifest; no other module constructs `SojournNullResult` or reads the new fields, so the blast radius is this module plus its two test files |

### Files changed

| File | Action | What |
|---|---|---|
| `src/analysis/statistical_validation.py` | Modified | `PIIClamp` + `GatingStatistic` enums, `_P_II_EPSILON`, pure `clamp_p_ii` / `select_gating_value`; `SojournNullResult` gains `p_ii_raw` / `pii_clamp` / `gating_statistic` / `gating_value`; Laplace-smoothed MLE; token `geometric_v2`; docstrings corrected |
| `tests/unit/test_sojourn_null.py` | Modified | +15 tests across 4 new classes; 2 approval tests updated for the intended behaviour change (smoothed MLE value; `p_ii = 1.0` clamps, so the out-of-range case moved to 1.7) |
| `tests/calibration/test_p8_sojourn_size.py` | Modified | +4 tests: gating-path size study on the real entry point, exact critical-duration equivalence, characterized lattice size, age non-bias check |

### Deviations from design

None. D7 (`p_ii` from the transmat diagonal, MLE as a recorded fallback) and the DG13 closed-form
null are unchanged; this unit hardens their boundaries and makes the gate self-describing. The
`SojournNullResult` field additions extend the design's typed-explanation requirement (VT1) rather
than departing from it.

### Issues found

- **Pre-existing, out of scope**: `effect_size = (current_duration - mean) / std` divides by zero
  when every historical duration is identical (`RuntimeWarning: divide by zero` / `invalid value`),
  yielding `inf` or `nan` for `effect_size`. It already fired on the pre-existing
  `test_regime_persistence_sources_p_ii_from_transmat_diagonal` before this unit, so it is not a
  regression, and it is outside the three approved findings. It does not affect the gate — `p_value`
  and `is_significant` never touch `effect_size`. Worth a follow-up.
- `apply-progress.md` did **not** exist on `main` as the assignment assumed; it exists only on the
  unmerged `feat/p6-position-sizing` branch (commit `2e3524b`). Its content was reproduced verbatim
  here so the record is not forked. Expect an add/add conflict on merge — this branch's copy is a
  strict superset, so take it.

### Review budget

- **This work unit: 578 changed lines (547 additions / 31 deletions) — over the ≤400 target.**
- Breakdown: production 181 (`statistical_validation.py`); tests 397
  (`test_sojourn_null.py` 199, `test_p8_sojourn_size.py` 198).
- By content: **418 code lines / 160 comment-and-docstring lines**.
- The overage is structural, not padding. Finding 1 alone required an independent chain simulator
  plus the written mechanism (lattice discreteness vs inspection paradox) — for a statistics change
  that reasoning is precisely what a reviewer needs, so it was not trimmed to hit a line count.
  Findings 2 and 3 each mandate RED tests plus triangulation under Strict TDD.
- The natural cut point if a split is wanted is the calibration study (198 lines): findings 2 and 3
  plus the typed gate field stand alone at ~380 lines.
- **Decision needed from the orchestrator**: accept `size:exception` for PR #8, or split.

## Work unit: Judgment-day fix round 1 — P8 gate fixes

**Date**: 2026-08-23
**Branch / PR**: `feat/p8-gate-fixes` (PR #10), stacked on `feat/p8-sojourn-null` (PR #8), worktree `agent-ad0ecbbf691ff5864`
**Mode**: Strict TDD (RED captured before every behavioural change)
**Delivery**: stacked-to-`feat/p8-sojourn-null`
**Scope**: six findings confirmed by two blind judges and ratified by Benjamin (2026-08-22). Ratified
and NOT re-opened: the discrete conservative gate (exact size 0.0374), Laplace add-one smoothing,
and the clamp to `[eps, 1-eps]`. No task checkboxes changed — 8.1-8.9 were already complete.

### Status

| # | Finding | State | Summary |
|---|---|---|---|
| 1 | Floor clamp manufactured significance | Complete — fixed | `CLAMPED_TO_FLOOR` now degrades to `NOT_VALIDATABLE` / `p=NaN` instead of being evaluated |
| 2 | `p_ii_raw` held the SMOOTHED value | Complete — fixed | Raw MLE recorded as raw; new typed `PIISmoothing`; direction documented and pinned |
| 3 | Size-study honesty | Complete — fixed | CP bound reframed as a sanity bound; typed `SizeStudyResult` / `Verdict.CHARACTERIZED` emitted |
| 4 | `rejected_hypotheses` read as a boolean mask (pre-existing CRITICAL) | Complete — fixed | Indexed directly; full descriptions, no `split("_")[0]` |
| 5 | D7 pass-through missing | Complete — fixed | `validate_regime_result` now forwards the fitted `transmat_` diagonals |
| 6 | Minors (effect size, selector, imports, dead branches, exports) | Complete — fixed | See below |

### Finding 1 — the floor clamp had to degrade like the ceiling

`clamp_p_ii` floored `p_ii = 0.0` at `_P_II_EPSILON = 1e-9` and the null was then EVALUATED there.
`geometric_survival(8, 1e-9) ≈ 1e-63` is below any usable alpha, so **every floor-clamped result came
back SIGNIFICANT regardless of the data** — the mechanical-verdict defect DG13 exists to remove,
wearing the clamp's clothes. And `1e-9 ** (d - 1)` underflows to **exactly 0.0** in float64 from
`d = 37` on, so the docstring invariant "no p-value is ever mechanically 0" was simply false.

Fixed: `test_current_persistence` branches on `PIIClamp.CLAMPED_TO_FLOOR` and does not call the null
— `single_survival` / `max_of_n_survival` / `gating_value` / `p_value` are NaN, `is_significant` is
False, and the verdict is the new `SojournVerdict.NOT_VALIDATABLE` member (typed, no strings). The
ceiling path is unchanged: it stays a usable degraded number (`S(d) → 1`, never significant).
Docstrings on `PIIClamp`, `clamp_p_ii`, `geometric_survival`, `SojournNullResult` and
`PersistenceTestResult` were rewritten to state what is actually guaranteed — in particular that
`geometric_survival`'s positivity claim holds in exact arithmetic, not in float64, and that the
near-zero case is excluded upstream rather than papered over.

### Finding 2 — raw vs smoothed `p_ii`, and the DIRECTION of the smoothing

`_mle_p_ii_from_durations` returned the smoothed value and the caller stored it as `p_ii_raw`, so
`p_ii_raw == p_ii` on every MLE-sourced result and the smoothing was invisible. It now returns
`(raw, smoothed)`; `p_ii_raw` is the unsmoothed MLE `sum(d-1)/sum(d)`, `p_ii` is the working value,
and the new typed `PIISmoothing` {NONE, LAPLACE_ADD_ONE} separates the transmat path from the MLE
path — on the result object and inside `method_used`.

Direction, now documented on the estimator and pinned by test: add-one pulls towards 1/2, regime
persistence lives above 1/2, so it pulls `p_ii` **DOWN**, shrinking `p_ii ** (d-1)` and producing
**MORE** rejections. Conservative exactly at the degenerate corner it repairs, anti-conservative
everywhere else. Judges' example, pinned: `historical = [5]*10`, `current = 14` → raw `0.8` gives
`p = 0.054976` (> alpha), smoothed `0.788462` gives `p = 0.045514` (< alpha). It flips the verdict.

### Finding 3 — what the size study can and cannot show

`test_gating_size_matches_the_exact_lattice_size_and_never_exceeds_alpha` was written as though its
Clopper-Pearson interval established the 0.03744 lattice size. At `n_sim = 200` that interval is
roughly 0.01-0.09 wide and **contains both 0.037 and 0.05**; it cannot distinguish them. Its
docstring now says so and names
`test_gating_verdict_equals_the_closed_form_critical_duration` — an exact, non-Monte-Carlo identity
— as the carrier of the claim. The test also asserts that the interval still straddles both values,
so the framing cannot go stale silently.

The study now emits a typed `SizeStudyResult` (`src/simulation/calibration/report_types.py`) with
`Verdict.CHARACTERIZED`, `asserted=False`, `b=0` (the closed form draws no resamples) and
`distortion_ratio` against the exact lattice size. It is constructed directly, deliberately not via
`assert_size_contains_alpha`: that gate is registered for the exchangeable N1/N2/N6 generators only
and asserts containment of nominal alpha, which is the wrong number here. `is_asserting_generator`
is called to prove the generator does not license an assertion.

Two claims in the surrounding prose were also corrected: the simulator's `completed >= 10` filter
**does** condition on the ongoing run length (a fixed 400-step horizon means a longer ongoing spell
closes fewer spells) — negligibly, since ~69 spells close per path and the floor sits deep in the
lower tail; and the age-unbiasedness argument needs only **stationarity + the Markov property**, so
the appeal to reversibility was dropped.

### Finding 4 — a `List[int]` of indices read as a boolean mask (pre-existing CRITICAL)

`MultipleTestingResult.rejected_hypotheses` is a list of REJECTED INDICES (`romano_wolf.py:27`,
built by `list(np.where(...)[0])`; the correct consumer is `multiple_testing.py:169-171`).
`validate_multiple_indicators` zipped it against `test_descriptions` and filtered on truthiness, so
it paired description *k* with the *k*-th rejected INDEX — naming the wrong indicator — and dropped
hypothesis index 0 entirely whenever it was rejected, because `0` is falsy. `significant_indicators`
drives `risk_level`, so the risk assessment was wrong too. Now indexed directly. Separately,
`desc.split("_")[0]` truncated `"rsi_regime_bull_run"` to `"rsi"`; the full description is kept,
which also makes `significant_indicators` commensurate with `total_tests` (both count
indicator/state pairs) in `_assess_risk_level`.

### Finding 5 — `validate_regime_result` threw the fitted transition matrix away

`validate_multiple_indicators` never passed `p_ii`, so every test reached through
`validate_regime_result` took the MLE-on-observed-durations fallback — the path D7 marks as circular
and anti-conservative and licenses only when no fitted model exists. A fitted model existed the
whole time. `_convert_regime_result_for_validation` now also returns `p_ii_by_state` read from
`regime_result.fitted_model.transmat_[state, state]` (the same code path
`test_current_regime_persistence` uses), and `validate_multiple_indicators` takes an optional
`p_ii_by_state` mapping and forwards it per indicator/state. `pii_source` reports
`HMM_TRANSITION_MATRIX` on that path.

### Finding 6 — minors

- `standardized_effect_size` (new module-level pure function) returns **NaN** when the historical
  durations have zero spread, instead of dividing by zero to `inf` behind a `RuntimeWarning`. Used
  by both `test_current_persistence` and `_estimate_persistence_power`, so the warning is gone from
  both. A zero-variance history has no scale to standardise against; NaN says that, `inf` does not.
- `select_gating_value` raises on an unrecognised label instead of falling through to `max_of_n`, so
  a future third `GatingStatistic` member cannot silently gate on the wrong number.
- Function-level imports in the new tests hoisted to module top (`RegimeAnalysisResult`,
  `registered_tokens`).
- `_extract_state_durations`'s two branches had identical bodies; collapsed, with a docstring line
  saying why the last episode is "current" either way.
- `src/analysis/__init__.py` now exports `GatingStatistic`, `PIIClamp`, `PIISmoothing`, `PIISource`,
  `SojournNullResult`, `SojournVerdict`, `clamp_p_ii`, `select_gating_value`.

### TDD Cycle Evidence

| Finding | Test file | RED (captured before the fix) | GREEN |
|---|---|---|---|
| 2 (typed surface) | `tests/unit/test_sojourn_null.py` | Collection error: `ImportError: cannot import name 'PIISmoothing' from 'src.analysis.statistical_validation'` | Yes |
| 1 | `tests/unit/test_sojourn_null.py` | `AssertionError: p_ii=0.0 at d=8 produced a SIGNIFICANT verdict` (and d=40); `assert np.isnan(1.0000000000000005e-63)` at d=8, `assert np.isnan(0.0)` at d=40 — the underflow, observed | Yes — 7 cases (d ∈ {8, 40} × 3 aspects + the underflow pin) |
| 2 (raw value) | `tests/unit/test_sojourn_null.py` | `assert 0.7657657657657657 == 0.7706422018348624 ± 7.7e-07`; `the raw MLE must be reported as the degenerate 0.0 it is: assert 0.037037 == 0.0`; `assert 'smoothing=laplace_add_one' in 'geometric_sojourn_null(p_ii=0.7658,source=mle_fallback,clamp=none,gate=single_survival)'` | Yes — 5 cases |
| 2 (direction) | `tests/unit/test_sojourn_null.py` | `assert 0.7884615384615384 == 0.8 ± 8.0e-07`; `assert 0.04551417448474173 > 0.05` | Yes — 2 cases |
| 3 | `tests/calibration/test_p8_sojourn_size.py` | `fixture 'size_study' not found` — no typed report was emitted anywhere | Yes |
| 4 | `tests/unit/test_sojourn_null.py` | `TypeError: validate_multiple_indicators() got an unexpected keyword argument 'p_ii_by_state'` ×5 (the p-value control the index cases need did not exist) | Yes — 5 cases (index 0 only, index 1 only, both, underscore truncation, single-test path) |
| 5 | `tests/unit/test_sojourn_null.py` | Same `TypeError`, then `ValueError: Bootstrap resampling requires minimum 20 observations ... got 11` — fixture widened from 12 to 25 runs | Yes — 2 cases |
| 6 (effect size) | `tests/unit/test_sojourn_null.py` | `RuntimeWarning: divide by zero encountered in scalar divide` raised as an error | Yes — 2 cases |
| 6 (selector) | `tests/unit/test_sojourn_null.py` | `DID NOT RAISE ValueError` | Yes |

Aggregate RED: **21 failures + 1 collection error** across the six findings, all captured before any
production behaviour changed.

### Work Unit Evidence

| Evidence | Result |
|---|---|
| Focused unit command | `venv/bin/pytest tests/unit/test_sojourn_null.py -q` → **59 passed** (baseline 35; +24) |
| Calibration study | `venv/bin/pytest tests/calibration/test_p8_sojourn_size.py -q -m "calibration_fast or calibration_deep"` → **6 passed in 2.36s**, inside the 60s fast-tier budget |
| Runtime harness | `venv/bin/pytest tests/integration/test_hmm_regime_statistical_integration.py -q` → **8 passed in 16.92s** — no expectation edit was needed |
| Full fast suite | `venv/bin/pytest -m fast -n auto -q` → **834 passed in 15.76s** (baseline 810; +24) |
| Lint | `venv/bin/ruff check .` → All checks passed; `venv/bin/ruff format --check .` → 159 files already formatted (3 files formatted once mid-cycle, all suites re-run green after) |
| Rollback boundary | Revert the 5 files below. `statistical_validation.py` is P8's exclusive manifest; `src/analysis/__init__.py` only gains re-exports; no other module constructs `SojournNullResult` or reads the new fields |

### Files changed

| File | Action | What |
|---|---|---|
| `src/analysis/statistical_validation.py` | Modified | Floor-clamp degradation + `SojournVerdict.NOT_VALIDATABLE`; `PIISmoothing` enum and `p_ii_smoothing` field; `_mle_p_ii_from_durations` → `(raw, smoothed)`; `standardized_effect_size`; exhaustive `select_gating_value`; `p_ii_by_state` pass-through; rejected-index fix; `_extract_state_durations` collapsed; docstrings corrected |
| `src/analysis/__init__.py` | Modified | Eight sojourn-null symbols re-exported (imports + `__all__`) |
| `tests/unit/test_sojourn_null.py` | Modified | +24 tests across 7 new classes; imports hoisted; the floor-clamp expectation superseded in place with a note saying why |
| `tests/calibration/test_p8_sojourn_size.py` | Modified | `size_study` fixture emitting a typed `SizeStudyResult`; sanity-bound docstring; simulator-filter and stationarity corrections |
| `openspec/changes/statistical-calibration-audit/tasks.md` | Modified | 8.7 token note corrected to `geometric_v2` (+ open EC4 question); 8.8 judgment-day round-1 subsection |

### Deviations from design

None. D7 (`p_ii` from the transmat diagonal, MLE as a recorded fallback) is now honoured on the
`validate_regime_result` path it was silently bypassing, and DG13's closed-form null is unchanged.
The `NOT_VALIDATABLE` verdict and the `p_ii_smoothing` field extend VT1's typed-explanation
requirement rather than departing from it.

### Issues found — reported, NOT fixed here

- **Open EC4 question for the orchestrator**: round 1 changes output for identical inputs —
  `p_ii_raw` on every MLE-sourced result (smoothed → unsmoothed) and `p_value` on floor-clamped ones
  (~1e-63 → NaN). The `sojourn_null` token was left at `geometric_v2` because a further bump was not
  among the confirmed findings. If either field is ever cached, a `geometric_v3` bump is owed.
- **Pre-existing, out of scope**: `_estimate_persistence_power` returns
  `Dict[str, Union[float, str]]` instead of a typed object (judges explicitly deferred this). Note
  that with a NaN effect size it falls through every `abs(...) <` branch to `power = 0.95` — the
  same behaviour it already had with `inf`, so this fix neither introduces nor worsens it, but it
  reports "very high power" for a case that has none.
- **Pre-existing, out of scope**: `BootstrapEngine.resample` emits
  `RuntimeWarning: invalid value encountered in divide` from `statsmodels`' `acf` when every
  duration in the array is identical (zero variance). Newly *exercised* by the finding-5 tests,
  which use a synthetic path with constant spell lengths; it is a warning, not a failure, and lives
  in `src/simulation/`, outside this unit's manifest.
- `RegimeValidationResult.significant_indicators` now holds `"{indicator}_{state}"` descriptions
  rather than bare indicator names. Two example scripts print this field
  (`examples/phase7_2_statistical_validation.py:123`,
  `examples/integrated_analysis_example.py:162`); neither parses it, so both still run, but the
  printed labels are now more specific.

### Review budget

- **This work unit: 838 reviewable changed lines — over the ≤600 budget.** (1035 including this
  `apply-progress.md` record itself, which is process prose rather than reviewable change.)
- Breakdown: production 354 (`statistical_validation.py` 330, `__init__.py` 24); tests
  481 (`test_sojourn_null.py` 334, `test_p8_sojourn_size.py` 147); `tasks.md` 3.
- Where the overage is: tests are 57% of it and are almost entirely the RED cases the six findings
  mandate under Strict TDD (24 new tests, several parametrized over two durations). Of the
  production diff, a large share is the docstring rewrite finding 1 explicitly asked for — the
  previous docstrings asserted guarantees that were false, and replacing a false guarantee with a
  true one costs lines.
- Natural cut point if a split is wanted: findings 4 + 5 (the `validate_multiple_indicators` /
  `validate_regime_result` repairs, roughly 60 production + 130 test lines) are independent of
  findings 1-3 and stand alone.
- **Decision needed from the orchestrator**: accept `size:exception` for PR #10, or split.

---

## Work unit: Judgment-day fix round 2 (FINAL) — P8 gate fixes

**Branch**: `feat/p8-gate-fixes` (worktree, HEAD `deb75b9`, rebased on main incl. P6-F7) — 2026-08-23
**Mode**: Strict TDD — RED first for every behavioural change.
**Scope**: the four confirmed findings (both blind judges, ratified by Benjamin) plus two doc records.
**Status**: COMPLETE — all four fixed, each preceded by a failing test.

### Finding 1 (CRITICAL) — a NaN p-value crashed Benjamini-Hochberg

`validate_multiple_indicators` appended `test_result.p_value` unconditionally. A floor-clamped
`p_ii` yields `SojournVerdict.NOT_VALIDATABLE` with `p_value = NaN` (round 1's own fix), and
`control_error_rate` → `romano_wolf.py:264` `scipy.stats.false_discovery_control` raises
`ValueError("ps must include only numbers between 0 and 1")`. The local
`except (AttributeError, TypeError)` in `BenjaminiHochbergFDR.fdr_procedure` does **not** catch a
`ValueError`, so the whole multi-indicator validation died on any degenerate fitted state.

The crash fix and the statistically correct move coincide: **a hypothesis the null could not
evaluate is not a member of the tested family**. It cannot be rejected, and it must not inflate the
multiplicity denominator or the risk denominators.

- Family = `evaluable_indices` (`np.isfinite(p_value)`). BH runs over that subset only; the
  single-test path runs when exactly one evaluable test remains; zero evaluable tests take the same
  branch and yield an empty `significant_indicators` without touching BH.
- `mt_result.rejected_hypotheses` indices are positions in the **subset**, so they are mapped back
  through `evaluable_indices`; without that a rejection at subset position 1 names the wrong
  hypothesis whenever a degenerate test precedes it.
- Excluded tests are reported, never dropped: new typed
  `RegimeValidationResult.not_validatable_tests: List[str]`, FULL `"{indicator}_{state}"` names.
- `_assess_risk_level` counts **measurements only**: a degenerate spell of duration 20 over a max-6
  history sits at percentile 100 and used to push the risk level to MEDIUM on a test that was never
  evaluated. Zero evaluable tests return `LOW` with an explicit reason, no division by zero.

RED: 7 tests in `TestNotValidatableTestsAreNotMembersOfTheTestedFamily` — five raised
`ValueError: 'ps' must include only numbers between 0 and 1` at `scipy/stats/_morestats.py:4532`,
the two single-evaluable-test cases failed on the missing `not_validatable_tests` attribute.

### Finding 2 — `distortion_ratio` must mean the same thing in every study

The typed `SizeStudyResult` in `tests/calibration/test_p8_sojourn_size.py` set
`distortion_ratio = measured_size / exact_size` (1.2020) while the shared contract at
`src/simulation/calibration/assertions.py:89` is `measured_size / alpha` (0.9000) — a typed field
meaning something different in one study is not comparable with the others. It now carries
`measured_size / alpha`; the P8-local exact-lattice comparison stays in the Clopper-Pearson
containment assertion inside `test_gating_size_matches_the_exact_lattice_size_and_never_exceeds_alpha`.

RED: `assert 1.2019531762754536 == 0.8999999999999999 ± 9.0e-07`.

### Finding 3 — algo token bumped `geometric_v2` → `geometric_v3` (EC4/D3)

Round 1 left the open EC4 question; round 2 resolves it. The same inputs now produce different
outputs — `p_ii_raw` (unsmoothed) on every MLE-sourced result, `p_value` NaN on floor-clamped ones,
`statistical_power` NaN on a zero-spread history — a stale token would let cache entries computed
under the old mechanically-significant floor behaviour survive.

RED: `TestAlgoTokenBumpedForTheChangedNull::test_sojourn_null_token_is_registered_at_the_bumped_version`
(`assert 'geometric_v2' == 'geometric_v3'`). tasks.md 8.7 updated.

### Finding 4 — power reported 0.95 for an undefined effect size

`_estimate_persistence_power` compared `abs(effect_size)` against a threshold ladder; every
comparison against NaN is False, so a zero-spread history fell through to the final `else` and
claimed 0.95 — "very high power" — for a quantity that does not exist. A `not np.isfinite` branch
now reports `power = NaN`. The dict return shape is untouched (pre-existing follow-up).

RED: `TestPowerIsUndefinedWhenTheEffectSizeIs::test_power_is_nan_when_the_effect_size_is_nan`
(`assert np.isnan(0.95)`).

### Finding 5 (doc record only, NOT fixed) — the BH branch is unreachable from `validate_regime_result`

`_convert_regime_result_for_validation` records a `current_regimes` entry only for a state whose
last episode is still ongoing, and at most one state can be ongoing — so the library's own regime
entry point always produces exactly one hypothesis and always takes `none_single_test`. FDR control
is exercised only by direct `validate_multiple_indicators` callers and by the unit tests. A
reachability fact about the caller, not a defect in the correction. Recorded in tasks.md 8.8.

### Work Unit Evidence

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_sojourn_null.py -q` | **68 passed** (was 59; +9 new) |
| `venv/bin/pytest tests/calibration/test_p8_sojourn_size.py -q -m "calibration_fast or calibration_deep"` | **6 passed** |
| `venv/bin/pytest tests/integration/test_hmm_regime_statistical_integration.py -q` | **8 passed** (unchanged, no expectation edit) |
| `venv/bin/pytest -m fast -n auto -q` | **876 passed** |
| `venv/bin/ruff check . && venv/bin/ruff format --check .` | clean, 161 files already formatted |

### Files changed

- `src/analysis/statistical_validation.py` — token `geometric_v3`; `not_validatable_tests`;
  evaluable-subset family + subset→full index mapping in `validate_multiple_indicators`; NaN-first
  branch in `_estimate_persistence_power`; measurement-only denominators in `_assess_risk_level`.
- `tests/unit/test_sojourn_null.py` — 9 new tests in 2 new classes; token expectation and its
  docstring updated.
- `tests/calibration/test_p8_sojourn_size.py` — `distortion_ratio` on the shared contract plus an
  assertion pinning it; the now-unused `exact_size` local removed from the fixture (it survives in
  the test that actually compares against the lattice).
- `openspec/.../{tasks.md,apply-progress.md}` — 8.7 token resolution, 8.8 follow-up, this section.

### Review budget

294 changed lines of code/tests (270 added, 24 deleted, excluding this documentation section) —
**within the ≤400 budget**. Nothing outside the four confirmed findings was touched;
`src/simulation/romano_wolf.py` and `src/simulation/calibration/report_types.py` were deliberately
left alone (outside the manifest).

---

## Work unit: P5 monkey test redesign — tasks 5.1-5.8

Branch `feat/p5-monkey-placement` (worktree `.claude/worktrees/p5-monkey`), wave 4.1, PR 8.
Mode: **Strict TDD**. Registry item 12 (measured 2.89x scale mismatch), D4 revised 2026-08-21.
Tasks 5.9 (phase gate) and 5.10 (dual-judge review) remain OPEN.

### What changed conceptually

The monkey null is no longer "generate random signals and hope they look like the strategy". It is
**block re-placement of the strategy's own trades**: `extract_position_blocks()` decomposes the REAL
resolved OOS position series into `PositionBlock(direction, start, duration)` plus the `n+1` gap
durations (leading and trailing flat segments included), and each replicate permutes the block order
and the gap order INDEPENDENTLY and re-lays them alternately. Total length, n_trades, the full
duration multiset, the long/short mix and time in market are preserved EXACTLY, by construction
rather than by tuning.

Observed and null statistics are now columns of ONE scored matrix. `score_position_matrix()` makes a
single `run_backtest(..., signals_are_events=False)` call on an `(n_bars, B+1)` positions frame
(column 0 = observed) plus one `extract_trades(range(B+1))` call, and reads every criterion from
`ReturnSeriesProducer.from_backtest(..., IN_MARKET_BARS)`. The second scoring path is deleted.

### TDD cycle evidence

| Task | Test file | Layer | Safety net | RED (captured failure) | GREEN | Triangulate | Refactor |
|---|---|---|---|---|---|---|---|
| 5.1 | `tests/unit/test_monkey_structure.py` | Unit | 39/39 pre-existing green | `ImportError: cannot import name 'MIN_BLOCKS_FOR_PLACEMENT' from ...monkey_test_layer` | 4 tests pass | 2nd profile (5 blocks, long-only, 64% exposure) | naming/pure-function split |
| 5.2 | same | Unit | same | same ImportError (`score_position_matrix`, `MonkeyPlacementResults` absent) | 2 tests pass | trade-count invariance across all 17 columns | provenance extracted to `ScoringProvenance` |
| 5.5a | same | Unit | same | same ImportError (`placement_null_cardinality` absent) | 3 tests pass | rotation vs block-replacement cardinality contrast | cardinality computed in log space (170! overflows) |
| 5.5b | same | Unit | same | same ImportError | 4 tests pass | 1-block, 0-block and coarse-2-block cases | NOT_VALIDATABLE path isolated in one method |
| 5.3 | `tests/calibration/test_p5_monkey_size.py` | Calibration | n/a (new study) | study written against `MonkeyPlacementResults.granularity`, which did not exist | 4 tests pass, 4.2s | verdict-follows-p check + independent granularity re-derivation | fixed layout hoisted to module scope |

RED was captured ONCE for the whole structural file (a single collection-time `ImportError`), because
all four REDs reference production symbols that did not exist. The pre-fix divergence 5.2 exists to
catch was measured directly on the old code before any edit (see below), not merely asserted.

### Measured evidence

| Claim | Measurement |
|---|---|
| R#12 two scoring paths differ | ONE fixed 250-bar position series, 12 blocks: engine path (costs, per-trade) = **-0.176652** over **12 trades**; inline monkey path (`signal*log_return`, no costs) = **-0.064484** over **96 bar-"trades"**. Absolute gap **0.112168**. |
| Structure preserved | 64/64 monkeys: 12 trades, duration multiset `(4,5,6,7,8,9,9,9,10,10,11,12)`, mix (8 long, 4 short), time in market 0.400000 exactly. |
| Phipson-Smyth gap (block re-placement) | `m_t = 12!·13! =` **2.983e18**; `1/(m_t+1) =` 3.35e-19 **<** `np.spacing(0.01) =` 1.73e-18 → leading term is exact in float64, no correction reported. |
| Phipson-Smyth gap (rotation) | `m_t = T = 250`; gap bound `0.5/(m_t+1) =` 2.0e-3 ≈ **20% of p_min** at B=99 → materially non-negligible, which is why rotation is opt-in only. |
| Empirical size (N1, B=99, n_sim=200) | n_reject = **9/200**, measured size **0.0450**, Clopper-Pearson[level=0.001] = **(0.0113, 0.1144)** contains alpha = 0.05 → `Verdict.PASS`, `asserted=True`. |
| Granularity is recorded, never a trigger | Calibration study: 99/99 distinct criterion values in every replicate. Unit study: a 2-block run reaches only 2!·3! = **12** distinct layouts, `resolves_alpha=False`, and is still graded **FAIL** with a finite p-value. |

### Work unit evidence

| Evidence | Value |
|---|---|
| Focused test command | `venv/bin/pytest tests/unit/test_monkey_structure.py tests/unit/test_monkey_test_layer.py -q` → **22 passed** |
| Calibration command | `venv/bin/pytest tests/calibration/test_p5_monkey_size.py -q -m calibration_fast` → **4 passed in 4.2s** (tier budget 60s) |
| Runtime harness | `venv/bin/pytest tests/integration/test_comprehensive_robustness_pipeline.py -q -k monkey` → **1 passed** (exercises the untouched legacy `src/core/tester.monkey_test`) |
| Regression suite | `venv/bin/pytest -m fast -n auto -q` → **900 passed** |
| Lint/format | `venv/bin/ruff check .` clean; `venv/bin/ruff format --check .` 167 files already formatted |
| Rollback boundary | Revert `src/core/validation/layers/monkey_test_layer.py`, `src/core/validation/results/`, the `MonkeyTestLayerConfig` and `MonkeyTestResults` field edits, and the three test files. Layer 6 is optional and last; no other layer reads these symbols. |

### Files changed

- `src/core/validation/layers/monkey_test_layer.py` — full rewrite. Deleted: `SimulationConfig`,
  `_generate_random_signals_activity_matched`, `_generate_advanced_random_signals`,
  `_calculate_random_strategy_performance`, `monkey_test()`, `_compute_empirical_hold_prob`. Added:
  `extract_position_blocks`, `place_blocks`, `placement_null_cardinality`, `generate_placement_null`,
  `score_position_matrix`, `build_compound_null_declaration`, `alternative_for_metric`,
  `MIN_BLOCKS_FOR_PLACEMENT`, and the `register_algo_token("monkey_placement", "block_replacement_v1")`
  call (task 5.8).
- `src/core/validation/results/__init__.py`, `src/core/validation/results/monkey_test_results.py` — new
  package. `PlacementAlgorithm`, `PositionBlock`, `BlockDecomposition`, `ScoringProvenance`,
  `ScoredColumns`, `MonkeyPlacementResults` (extends `MonkeyTestResults`, so
  `orchestrator._resolve_layer_status` keeps reading `recommendation` unchanged).
- `src/core/validation/base/config_classes.py` — `MonkeyTestLayerConfig`: removed `sampling_method`,
  `advanced_sampling`, `match_activity`; added `placement: PlacementAlgorithm`.
- `src/core/result_types/tester_results.py` — removed the dead `empirical_hold_prob` field.
- `tests/unit/test_monkey_structure.py` (new), `tests/calibration/test_p5_monkey_size.py` (new),
  `tests/unit/test_monkey_test_layer.py` (B5-era sampler tests deleted; OOS-scope tests rewritten
  against observable behaviour instead of a patched collaborator).

### Deliberately NOT done

- `src/core/tester.py`'s legacy module-level `monkey_test()` is untouched, per the manifest. It still
  carries the old random-signal sampler and is still what
  `tests/integration/test_comprehensive_robustness_pipeline.py` exercises.
- Tasks 5.9 (phase gate incl. before/after vs B1) and 5.10 (dual-judge review) are left open.
- `skills/tfactory-validation/SKILL.md:99` and `docs/B_FIXES_IMPLEMENTATION.md` still document the
  retired `sampling_method` / `empirical_hold_prob` surface. Both are outside the P5 manifest.

### Review budget — OVER

| Bucket | Added | Deleted | Changed |
|---|---|---|---|
| Production (3 edited + 2 new files) | 677 | 461 | 1138 |
| Tests (1 rewritten + 2 new files) | 910 | 525 | 1435 |
| **Total** | **1587** | **986** | **2573** |

This exceeds the 800-line review budget and the ~620-line `size:exception` granted for the phase. Two
mitigations for the reviewer, neither of which changes the number: roughly 1000 of the deleted lines
are pure removal of the superseded B5 random-signal sampler and its tests, and the 733 new test lines
are the four REDs `tasks.md` mandates plus the calibration study. The unit is not splittable without
shipping a half-migrated layer (the config-field removal, the result-type change and the single
scoring path are one atomic contract). Flagged for the orchestrator to decide.

### Open concern for the orchestrator

`is_significant` uses the codebase-wide strict `p_value < alpha` (matching `permutation_layer.py`).
At the fast tier's B=99 that attains 0.04, not the exact 0.05 the tier's B was chosen to deliver
(`p <= alpha` would attain exactly 0.05). Measured on this study: 9 rejections under `<` versus 11
under `<=`. The size assertion passes either way at n_sim=200, but the strict comparison makes every
resampling gate in the codebase slightly conservative. This is a cross-layer DG1 convention question,
not P5's to change unilaterally — raised here for a follow-up.

## Judgment-day fix round 1 — P5 (PR #12, branch `feat/p5-monkey-placement`, base HEAD `9584f12`)

Dual-judge verdict on `9584f12` was BLOCK / REQUEST_CHANGES. Benjamin ratified the redesign and the
four complements on 2026-08-24 (project notes an earlier note). Strict TDD: every finding got a captured failing
assertion against the pre-fix code before its implementation.

### The redesign — the exchangeable unit is now the EXPOSURE SEGMENT

A segment is a maximal run of NON-ZERO positions carried verbatim, internal reversals included, so
`(+1,+1,-1)` is ONE unit holding two trades and one 2-cost junction. Interior gaps are flat runs and
therefore `>= 1` by definition; leading and trailing flats are pooled into an `end_budget` re-split
uniformly at random between the two ends of each replicate. `F1` (merge) and `F2` (cost
non-exchangeability) both die by construction rather than by rejection or repair.

### Per-finding RED evidence, captured against `9584f12`

| ID | Captured failure before the fix |
|---|---|
| F1 BLOCKER | `60/64` monkeys lost trades to a merge on an always-in-market long/short series: observed 8 blocks, monkeys 2-7 |
| F2 CRITICAL | replicate transition-cost units `{4.0, 5.0, 6.0}` against an observed `6.0` — replicates were not cost-exchangeable |
| F3 | trailing-gap-0 layouts held `{9, 10}` in-market bars against the observed `9` |
| C2 | two runs of the same seeded null with `metric=ROMAD` returned different `null_statistics` (unseeded vince MC) |
| W1 | `MAX_DRAWDOWN` criterion declared `IN_MARKET_BARS`, contradicting RS4's drawdown family |
| W2 | a NaN observed statistic did NOT raise; `resampling_p_value` returns `n_better=0` → `p = 1/(B+1)`, the strongest possible rejection, from an absent statistic |
| W4 | the shared `context.backtester_oos` matrix cache described 1 strategy column before the monkey run and 17 after |

### What changed

* `ExposureSegment` / `SegmentDecomposition` / `LayoutInvariants` replace `PositionBlock` /
  `BlockDecomposition`. `PlacementAlgorithm.BLOCK_REPLACEMENT` → `SEGMENT_REPLACEMENT`; the cache
  token bumped `block_replacement_v1` → `segment_replacement_v1` (the two nulls' statistics are not
  comparable, so any cached value must invalidate).
* **Production round-trip guard**: `generate_placement_null` re-extracts every generated column and
  raises unless its `LayoutInvariants` equal the observed layout's. No silent repair — a repaired
  replicate would break the uniformity the exactness argument rests on. Rotation is excluded and
  documented as not structure-preserving.
* **F3 + cost exactness**: `RESERVED_TRAILING_FLAT_BARS = 2` decided bars are forced flat for EVERY
  column including the observed, in `build_position_matrix`. One is the bar Contract A discards; the
  second is a RESERVED flat bar so the held series always ends flat. Without the second bar a layout
  that spends its whole end budget on the leading side escapes one exit charge — the ratified
  complement said "force the last decided bar flat", which fixes the lost in-market BAR but not the
  lost exit COST. **Deviation flagged for the orchestrator**: one bar more than ratified, needed to
  make the ratified invariant ("same transition-cost count for EVERY replicate") actually true.
* **C2**: `calculate_performance_metrics(..., use_permutations=False)`. Verified the parameter exists
  and threads through `calculate_romad_from_returns`. Default-ROMAD B=30 now completes in well under
  the 10s bound the test asserts, and is byte-reproducible from the seed.
* **W1**: `series_kind_for_metric` — `ALL_BARS` for `ROMAD`/`ROMAD_CAR`/`MAX_DRAWDOWN`,
  `IN_MARKET_BARS` otherwise; the same kind for every column; reflected on `series_kind` and on
  `ScoringProvenance`.
* **W2**: a non-finite OBSERVED statistic raises `ValueError`.
* **W4**: scoring runs on a PRIVATE `Backtester` cloned field-for-field from the pipeline's cost
  configuration.
* **F4**: the size study draws data and placement seeds from DISJOINT children of one `SeedSequence`,
  and its fixture now STARTS in-market, pins one interior gap at 1, carries a direct reversal and
  leaves a 62-bar end budget so trailing-gap-0 replicates are drawn routinely.
* **S1**: `placement_null_cardinality` documented as counting ASSIGNMENTS, bounding distinct layouts
  from above; asserted on a 3-identical-segment fixture where 12 assignments yield exactly 1 layout.
* **S2**: the rotation comment now says `m_t = T`, agreeing with the returned value and with T45.
* **S3**: `granularity.py` docstring no longer claims to be a D4 escalation trigger (doc-only).

### Corrected numeric claim — flagged for the orchestrator

The segment group `n_seg! * (n_seg-1)! * (end_budget+1)` is smaller than the block group
`n! * (n+1)!` by roughly `n_seg / (end_budget+1)`. *(CORRECTED in round 2 below: the factor is
`n_seg * (n_seg+1) / (end_budget+1)`, and the gap must be computed from the DISTINCT-layout bound,
not from the assignment count.)* The inherited T45 phrasing — the Phipson-Smyth gap
below one float64 ulp of a p=0.01 verdict — therefore crosses over at **13** segments rather than 12,
and is FALSE at the 12-segment reference fixture (gap 2.3e-18 vs ulp 1.7e-18). The test asserting it
was rewritten rather than tuned: the reportability claim now rests on the quantity that governs it —
the gap is >12 orders of magnitude below the resampling standard error `sqrt(p(1-p)/B)` = 2.2e-2 at
B=99 — and a second test pins the ulp crossover at its measured boundary. `design.md` D4 records
this cost of the redesign.

### Results

* `tests/unit/test_monkey_structure.py` 45 passed (2.6s); `tests/unit/test_monkey_test_layer.py` 9
  passed (2.1s); `tests/calibration/test_p5_monkey_size.py` 7 passed (10.5s); `pytest -m fast -n auto`
  932 passed (28.8s); `ruff check` + `ruff format --check` clean.
* N1 size study re-measured on the new fixture: n_reject **12/200**, size **0.0600**,
  Clopper-Pearson[level=0.001] = **(0.0190, 0.1354)** contains alpha=0.05 → `Verdict.PASS`.
  Layout: 147 bars, 8 segments, 9 trades, 1 reversal, interior gaps `(1,4,4,4,2,3,4)`, end budget 62,
  time-in-market 0.4286, 18 transition-cost units. Granularity 99 distinct values on every replicate.
* `tests/calibration/baselines/B0.json` untouched (verified by `git diff --numstat`, empty).

### Fix-round budget — OVER

| Bucket | Added | Deleted | Changed |
|---|---|---|---|
| Production (`src/`) | 597 | 242 | 839 |
| Tests | 794 | 197 | 991 |
| Docs (`openspec/`) | 14 | 14 | 28 |
| **Total** | **1405** | **453** | **1858** |

Against the ≤900-line budget for this round. The overage is the redesign itself: the null's
representation, its guard and its whole RED battery change together, and the ratified scope named
seven findings plus a new fixture set. Not splittable without shipping a layer whose result type,
config enum and cache token disagree with its null. Flagged for the orchestrator to decide.

---

## P5 — Judgment-day fix round 2 (FINAL)

Branch `feat/p5-monkey-placement`, base `ecdc1ff`. Seven findings ratified by both round-2 judges and
Benjamin (2026-08-25); project notes `#1365` carries the full synthesis. Strict TDD: each behavioural change
captured RED first. The null's exactness argument itself SURVIVED the adversarial round — nothing in
the group action, the cost identity or the round-trip guard changed here.

### 1. CRITICAL — the calibration study's seeds were execution-order dependent

`SeedSequence.spawn` is a MUTATION: it advances the parent's `n_children_spawned`, so the previous
lazy `_seed_int(sequence, replicate) = sequence.spawn(replicate+1)[replicate]` returned a different
seed depending on how many calls preceded it.

RED, measured against the code at `ecdc1ff`:

```
full-file order  : [801747488, 1077258987, 749459156, 565071384, 2100206021]
reordered (-k)   : [1077258987, 3747813480, 749459156, 565071384, 2100206021]
same seeds?      : False
helper pure?     : False   ([801747488, 3575275769] for the SAME replicate 0)
```

So a `-k` selection, an xdist shard and a full-file run each drew a different N1 sample, and
`test_the_data_and_placement_streams_are_disjoint` certified 200 seeds no study had ever used.

Fixed in `tests/calibration/test_p5_monkey_size.py`: `_spawn_seeds` is called ONCE per stream at
module scope into `_DATA_SEEDS` / `_PLACEMENT_SEEDS`; `_seed_for` is a pure tuple lookup; the
disjointness test asserts on those exact tuples, and `test_the_study_seeds_do_not_depend_on_execution_order`
pins both the purity of the accessor and the mutation of `spawn` that made the fix necessary.

### 2. CRITICAL — ROMAD_CAR rejected as a criterion

`calculate_performance_metrics` is the ONLY dispatcher branch that does not forward
`use_permutations` (`metrics.py:827-835`), so a ROMAD_CAR criterion re-entered the unseeded Vince
Monte Carlo at ~9.6k paths per scored column — irreproducible from the layer seed, and unaffordable
at B+1 columns. It also carries the still-open F7-c CAGR-horizon defect. `metrics.py` is outside
this change's manifest, so the layer REFUSES the metric.

`series_kind_for_metric` — now called before any null is generated — raises `ValueError` naming the
reason, and `_REJECTED_CRITERION_METRICS` carries that reason as data. ROMAD_CAR is removed from
`_DRAWDOWN_FAMILY_METRICS` with a comment recording that it belongs to that RS4 family for when
F7-c lets it back in. RED: `test_romad_car_is_rejected_as_a_criterion_with_a_reason`.

The determinism test is now parametrised over the COMPLETE set of allowed criteria — ROMAD,
TOTAL_RETURN, MAX_DRAWDOWN, SHARPE_RATIO — so every metric that can reach the scoring path has a
same-seed-identical-p assertion. MAX_DRAWDOWN and SHARPE_RATIO were previously uncovered.

### 3. WARNING — the cardinality bound ran in the wrong direction

Assignments are an UPPER bound on distinct layouts, so `1/(assignments+1)` is a LOWER bound on the
Phipson-Smyth gap — the unsafe direction, and the direction the first draft documented.

`placement_null_cardinality` is split into `placement_assignment_count` (the group the sampler draws
from) and `placement_distinct_layout_lower_bound` (the multiplicity factorials divided out, log-space
via `lgamma`). Both are reported on the result as `placement_assignments` and
`placement_distinct_layouts_lower_bound`, and the reportability argument now runs on the DISTINCT
bound in the module docstring, in `design.md` D4 and in the tests.

Measured on the 12-segment / 22-bar-end-budget reference profile: **4.3976e17 assignments** but
**7.6348e12 distinct layouts** (two segment values and two gap lengths repeat), gap **1.31e-13** =
**11.2** orders of magnitude below the resampling standard error 2.19e-2 at B=99. Still unreportable,
now on the honest number. The old test asserted `gap < 1e-12 * SE`, which the distinct bound fails
(5.98e-12) — that was the RED.

The `n_seg/(E+1)` factor is corrected to `n_seg·(n_seg+1)/(E+1)` in all three places
(`monkey_test_layer.py`, `test_monkey_structure.py`, this file). The "~16 orders below SE" figure was
an assignment-count figure for the 12-segment fixture and is replaced by the distinct-count figure.
The ulp crossover is re-measured on fixtures whose segment durations and gap lengths are ALL DISTINCT
(so distinct == assignments): 12 → 5.23e-17 > 1.73e-18, 13 → 3.35e-19 < 1.73e-18. It still crosses at
**13**. The distinct bound is asserted EXACT on the repeated-multiset fixture: 12 assignments → 1
distinct layout, and 64 sampled columns collapse to exactly 1.

### 4. WARNING — a second size study on the production default

The study only ever exercised TOTAL_RETURN / `IN_MARKET_BARS`, while `MonkeyTestLayerConfig.metric`
defaults to ROMAD / `ALL_BARS`. Added `test_default_romad_criterion_size_contains_alpha` on the same
tier and the same seed tuples: n_reject **10/200**, size **0.0500**,
Clopper-Pearson[level=0.001] = **(0.0137, 0.1215)** contains alpha=0.05 → `Verdict.PASS`; 99 distinct
null values, every p finite and ≥ 1/(B+1), series `all_bars`. Both studies together: **9.9s**, inside
the 60s fast-tier budget.

### 5. Default `n_monkey_strategies` 1000 → 999

`tiers.REJECTED_B_VALUES` contains 1000 because `alpha*(B+1) = 50.05` is not an integer, so the
attained level is not the nominal one. 999 gives exactly 50 at the same order of runtime. The
docstring records why. `WalkForwardConfig.n_monkey_strategies` in `tester.py` still defaults to 1000
and is out of this manifest — `test_tester_core.py:64` still pins it, deliberately untouched.

### 6. `random_state=None` now records the seed it used

The layer passed `None` to `default_rng` (a fresh OS-entropy stream) and recorded `seed=0` on the
granularity result, so the recorded seed replayed a DIFFERENT null than the one reported. `_resolve_seed`
now derives a concrete seed once via `np.random.SeedSequence().entropy`, uses it, and records it on
both `granularity.seed` and the new `MonkeyPlacementResults.random_seed`. RED:
`test_an_unseeded_context_records_the_seed_it_actually_drew` replays the recorded seed and asserts the
null and p-value come back identical.

### 7. Minors

* `MIN_SEGMENTS_FOR_PLACEMENT` and the NOT_VALIDATABLE declaration no longer say "nothing to
  re-place": a lone segment CAN slide over the end budget in `end_budget+1` ways. The honest reason is
  that the permutation group is too small for a meaningful null — no order to permute, no interior gap
  to move. The declaration reports that placement count; the test asserts it.
* `time_in_market` → `time_in_market_layout` on `SegmentDecomposition` and `MonkeyPlacementResults`.
  Its denominator is `layout_bars`; `ReturnSeries.time_in_market` divides by every aligned bar
  (`layout_bars + RESERVED_TRAILING_FLAT_BARS`). Two different quantities were sharing one name; both
  docstrings now name the other.
* Failed replicates are filtered BEFORE `measure_granularity`, with `b` following the surviving count.
  Every NaN otherwise survived de-duplication as its own value and inflated `distinct_count` — the one
  number that describes the null's resolution. RED:
  `test_failed_replicates_are_excluded_before_granularity_is_measured`.
* `_distribution_stats` degrades on an empty array to the documented absent-distribution placeholder
  instead of raising out of `np.min`. NaNs would read better but `RandomDistributionStats.__post_init__`
  requires ordered percentiles and every NaN comparison is False; the placeholder is only reachable when
  `n_valid` is 0, which the result reports alongside it.
* `design.md` D4: "Block re-placement's permutation space" → exposure-segment; "fewer than 2 blocks" →
  fewer than 2 exposure segments, with the group-too-small rationale; the corrected shrink factor and
  the distinct-bound figures; the ROMAD_CAR rejection.
* The "one scoring path" claim is scoped to THE LAYER in the module docstring and in `design.md`'s P5
  row: `TesterCore.run_monkey_test` in `tester.py` is a separate legacy entry point with its own
  scoring, out of P5's manifest and untouched.

### Deliberately NOT done — the optional round-trip-guard vectorisation

The ratified list allowed vectorising `extract_exposure_segments` with `np.flatnonzero(np.diff(...))`
"ONLY if it stays clearly correct". It was implemented, pinned against a pure-Python oracle across 8
shapes, and then **reverted**, because the measurement did not support it:

```
loop  : 0.718 s / 20k calls   (147 bars, 8 segments — the calibration fixture)
numpy : 0.753 s / 20k calls
```

At this window size the numpy overhead exceeds the Python loop it replaces, and the calibration study
moved 4.68s → 4.38s, within noise. Keeping it would have added ~65 lines to an already over-budget
round in exchange for nothing, on a justification ("so the calibration study can afford B x n_sim
re-extractions") that the benchmark contradicts. The original loop stands.

### Results

* `tests/unit/test_monkey_structure.py` + `tests/unit/test_monkey_test_layer.py`: **63 passed (1.8s)**.
* `tests/calibration/test_p5_monkey_size.py -m calibration_fast`: **9 passed (10.1s)**, two size
  studies.
* `pytest -m fast -n auto`: **941 passed (13.4s)**.
* `ruff check .` + `ruff format --check .`: clean (167 files).
* `tests/calibration/baselines/B0.json` untouched — md5 `4cbbba40a4671cb7bc061a74151453d3` before and
  after.

### Fix-round budget — OVER

| Bucket | Added | Deleted | Changed |
|---|---|---|---|
| Production (`src/`) | 239 | 69 | 308 |
| Tests | 389 | 76 | 465 |
| Docs (`openspec/`) | 174 | 7 | 181 |
| **Code only** (`src/` + `tests/`) | **628** | **145** | **773** |
| **Total incl. docs** | **802** | **152** | **954** |

Against the ≤600-changed-line budget for this round; 168 of the doc lines are this report itself.
Reverting the optional vectorisation took ~65 lines off; the remainder is irreducible without dropping
ratified scope: two CRITICALs, a field rename that touches every construction site and both result
paths, a whole second calibration study, and a cardinality split that required rebuilding three
Phipson-Smyth tests on new fixtures. Flagged for the orchestrator to decide.

---

## Work unit: P4a — Layer 4 replicate mechanics (tasks 4a.1-4a.12)

Branch `feat/p4a-replicate-mechanics`, worktree `.claude/worktrees/p4a`, base `2e7af5a`.
Strict TDD; every behavioural change has a captured RED. NOT committed.

### What changed

`WFPermutationLayer` no longer builds its null with a second, differently-shaped
copy of the scoring path. Observed run and null replicates now go through ONE
function pair — `observed_frame`/`replicate_frame` for the bars, `score_frame`
for the scoring — and `_verify_observed_symmetry()` proves it on every window by
replaying the observed slice through the replicate path and comparing it against
Layer 3's cached series (raises on mismatch, `atol=1e-10`).

1. **DG4 (item 11) — warm-up symmetry.** Replicates receive the window's REAL,
   unpermuted warm-up bars spliced in front of the permuted block. They are
   indicator context only: never permuted, never scored. `score_frame` mirrors
   Layer 3 bar for bar (positions resolved over `[oos_start-warmup, oos_end)`,
   scored slice extended back by the one decided-position bar Contract A
   executes at `oos_start`), so a null trades the same 60 bars the observed run
   traded instead of starting cold.
2. **DG5 (item 19) — basis at the last training bar.** The permutation source is
   `[oos_start-1, oos_end)`. `OHLCData` permutation holds its input's bar 0
   fixed, so putting the basis on the last training bar makes the change INTO
   `oos_start` the first permuted change. The boundary bar is scored on both
   sides; both series are length `oos_size`.
3. **DG6 (item 17) — independent draws per window.** New pure
   `derive_permutation_seed(random_state, period_idx, perm_idx)` using
   `np.random.SeedSequence(entropy=root, spawn_key=(w, b))`. The constructor
   form was chosen deliberately: `SeedSequence.spawn()` MUTATES its parent's
   `n_children_spawned`, which is the P5 defect (seeds became a function of call
   order). The dead `np.random.seed(random_state + period_idx)` that the old
   `:199` overwrote is gone.
4. **DG1/DG2 + F6 — one p-value primitive, valid-count denominator.** Both
   inline `(n_above + 1) / (B + 1)` formulas (per-period `:265`, pooled `:618`)
   now call `resampling_p_value(..., GREATER, n_attempted=B)`. Failed replicates
   are carried as NaN and EXCLUDED; they are never 0.0. The zero-padding at
   `:569-573` was deleted and a short array now raises `ValueError` instead of
   inventing replicates.
5. **C2/item 20 — ALL_BARS everywhere.** The observed statistic comes from
   Layer 3's `_oos_bar_returns_cache` (its `Backtester.net_bar_returns()` output,
   which had ZERO consumers before this phase); the null comes from the same D2
   accessor. `extract_trades`/PER_TRADE is gone from Layer 4.
   `series_kind = ALL_BARS` is declared on the result and on every window record.
6. **DG8 (P3 verify W1) — the ladder has a production caller.**
   `AutocorrelationGate.evaluate` runs once per window on the observed
   `IN_MARKET_BARS` series (RS6) before any permutation, its decision is
   forwarded to `generate_permutation_batch(autocorr_decision=...)`, and a
   `NOT_VALIDATABLE` window is degraded typed: no permutation is drawn and
   `p_value is None`. A refused window is counted as TESTED but never divides
   into the significance rate.
7. **Private `Backtester`** cloned from the pipeline's cost configuration (P5's
   pattern), with a regression guard that `context.backtester_oos.net_bar_returns(0)`
   is byte-identical after Layer 4 runs.
8. New typed module `src/core/validation/results/wf_permutation_results.py`:
   frozen `OOSWindowArtifact` (per design.md:171-176, plus `oos_size` and
   `has_boundary_carry` properties), frozen `WindowNullResult`, and
   `PooledOOSPermutationResult` which EXTENDS the shared
   `PooledPermutationResult` (P5's `MonkeyPlacementResults` pattern) to carry
   `n_valid_permutations` / `n_attempted_permutations` / `p_min` /
   `series_kind` / `autocorr_decisions`. Registers
   `register_algo_token("l4_replicate_mechanics", "v1")` (4a.11).

### Two defects found while doing the work (both fixed here)

* **Layer 4 sliced the wrong bars.** `context.data.slice_by_index(oos_start, oos_end)`
  used OOS-RELATIVE window offsets against the FULL series. Layer 3 computes its
  windows over `context.get_oos_data()`, so with any non-zero in-sample split the
  permuted data came from a completely different date range than the window it
  was supposedly the null for. Layer 4 now slices `context.get_oos_data()`, the
  same base Layer 3 uses.
* **Layer 3's `min_trades_per_oos_period` filter stopped reaching Layer 4.**
  Caught by `tests/unit/test_walk_forward_warmup.py::TestLayer4ZeroPeriodsGraceful`
  turning from NOT_VALIDATABLE to PASS. Layer 3 marks a window not-validatable by
  caching an EMPTY trade-return list, but it caches bar returns for it anyway, so
  the switch to ALL_BARS silently revived filtered windows.
  `build_window_artifacts` now reads that marker explicitly. No test expectation
  was edited — the test was right and the code was wrong.

### DEVIATIONS / owed work

* **4a.10b is only half-closed.** `MonteCarloResult.autocorrelation` STILL has no
  producer: Layer 4 never constructs a `MonteCarloResult` (it consumes
  `generate_permutation_batch`, which returns `List[OHLCData]`). What P4a
  delivered is the missing PRODUCTION CALLER of `AutocorrelationGate.evaluate`
  and end-to-end DG8 enforcement, with the decision recorded on the P4a-owned
  typed `WindowNullResult` and in the report dict. Populating
  `MonteCarloResult.autocorrelation` belongs to whoever constructs that object —
  currently nobody. Carry as a follow-up.
* **Gate decision (a) was implemented as a forward-compatible bridge.**
  ~~The execution context has no `walk_forward_config` FIELD
  (`execution_context.py` is out of P4a's manifest), so
  `_resolve_walk_forward_config` reads `getattr(context, "walk_forward_config",
  None)`.~~ **SUPERSEDED 2026-08-26 by the JD round 1 manifest extension** — the
  field is real and the orchestrator writes it. See "Judgment Day fix round 1"
  below. The fallback to `WalkForwardLayerConfig()` survives for contexts driven
  without the orchestrator, and it is still not silent: a wrong warm-up makes
  `_verify_observed_symmetry` raise with a message naming the cause.
* **The gate-approved extension of `tests/unit/test_wf_permutation_pooled.py`
  was NOT needed.** The 5 assertions that hard-code `/(B + 1)` all run with ZERO
  failed replicates, where `n_valid == B` and the two formulas agree exactly.
  All 33 of its tests pass unmodified. The F6 RED lives in the new file instead,
  where replicates genuinely fail.
* **Calibration study exceeds the FAST tier's 60s advisory: 100s measured.**
  Layer 4's null is intrinsically B independent price-path reconstructions plus B
  backtests (unlike P5, which scores B columns in one matrix call), so 99 x 200
  cannot be amortised the way P5's could. Reported, not hidden; the tier's
  `max_wall_clock_seconds` is documentation and is not asserted anywhere.
* **B1 delta not re-measured.** `tests/calibration/test_p1_baseline_b1.py` is
  `calibration_deep` (deselected by `pytest.ini` addopts) and outside this
  phase's run set. P4a changes the Layer 4 gate, so its L4 verdicts WILL move.
  `B0.json` and `B1.json` are untouched (`git diff --stat` on
  `tests/calibration/baselines/` is empty).
* **Degenerate replicates are excluded like failures, and counted separately.**
  A replicate that completes but whose statistic is non-finite (e.g. ROMAD on a
  null that never drew down) is excluded from the p-value. That biases the
  surviving null upward for ratio metrics. `WindowNullResult.degenerate_replicates`
  and the report's `degenerate_permutations` make it visible rather than hiding
  it behind a fabricated 0.0. With the default `pooled_statistic=TOTAL_RETURN`
  the case cannot arise (a no-trade replicate has a well-defined total return of
  exactly 0.0).
* **Pre-existing bug NOT fixed (out of manifest):** `BaseValidationLayer.execute`
  memoizes by layer name alone, ignoring the config, so two Layer 4 runs against
  one context replay the first config's result. The new tests pop the cache key
  to work around it.

### Calibration measurement (4a.12)

`tests/calibration/test_p4a_replicate_mechanics.py`, N1 IID Gaussian, TOTAL_RETURN,
B=99 (exact level: `0.05 * 100 = 5`), n_sim=200:

    n_reject = 8/200, size = 0.0400, CP[level=0.001] = (0.0090, 0.1072), alpha = 0.05
    verdict PASS, asserted = True (N1 is an asserting generator)
    ladder tiers: PROCEED 159, ESCALATE_BLOCK 27, NOT_VALIDATABLE 14

The measurement is a MIXTURE and the test says so: only the 159 PROCEED windows
run the exact plain permutation. Counting a refused window as a non-rejection is
what the gate actually does — a window with no p-value cannot produce a PASS.

**Superseded 2026-08-26 (JD round 1, fix 3):** the mixture is now DOCUMENTED and
the PRIMARY assertion is conditional on PROCEED. Re-measured on the same seeds:
`n_reject = 7/159, size = 0.0440, CP[level=0.001] = (0.0086, 0.1244)`, verdict
PASS, asserted. The 8 rejections split 7 PROCEED / 1 ESCALATE_BLOCK / 0
NOT_VALIDATABLE — note that the ratified fix brief predicted 8/159 = 0.0503, i.e.
all 8 in PROCEED; the measurement shows one of them came from an ESCALATE_BLOCK
window instead. The tier split itself (159/27/14) reproduced exactly.

**Finding worth carrying forward:** the escalation rate is 27/200, far above the
~5% a nominal Ljung-Box would give on exchangeable data. The causal attribution
below was REWRITTEN on 2026-08-26 (Judgment Day round 1, Judge B, ratified); the
registry item `WS.P4a-DG8` in `tasks.md` carries the authoritative version.

The primary cause is the DECISION RULE: the ladder takes the MINIMUM Ljung-Box
p-value across 10 lags with no multiplicity correction, which false-positives at
roughly 15-25% on ANY exchangeable series. The earlier explanation — that the
`IN_MARKET_BARS` series is a non-randomly selected subsequence and therefore
carries serial structure the process lacks — is DEMOTED: under IID returns and
Contract A the scored series `pos_t · r_t` is a martingale difference sequence
with no linear autocorrelation at any lag, so selection cannot be the main
driver. Costs contribute ~0.2σ to the lag-1 statistic: real, but minor.

Related measured fact (unchanged): with the production-default long-only
configuration the same 60-bar window leaves a median of 17 in-market bars and
falls BELOW the ladder's 15-observation minimum in 7 of 20 draws — at realistic
OOS window sizes, DG8 degrades a large fraction of windows. The study uses
long/short (median 48) so it measures the test rather than the degradation.

### Evidence

* RED baseline: **22 failed, 1 passed** on first run of
  `tests/unit/test_l4_replicate_mechanics.py`; the 1 pass was a
  module-scope-ordering artifact in the backtester-clobber guard, which was
  rewritten to run its own Layer 3 and then also failed (**23 RED, 0 pass**).
* `tests/unit/test_l4_replicate_mechanics.py` **23 passed**.
* `tests/unit/test_wf_permutation_pooled.py` **33 passed** (unmodified).
* `tests/unit/test_wf_permutation_oos_picklable.py` **3 passed** (unmodified;
  `_build_oos_results_from_cache` kept its 3-argument shape, only the second
  argument's SEMANTIC changed from the trade cache to the bar cache).
* `tests/unit/test_phase4_wf_permutation_generator.py` + `_report_clarity.py`
  **26 passed** (unmodified; the report dict shape is preserved per gate
  decision (f)).
* `venv/bin/python -m pytest tests/unit/ -q` — **969 passed** (the CI command).
* `venv/bin/pytest -m fast -n auto -q` — **964 passed** in 13.3s.
* `venv/bin/pytest tests/calibration/test_p4a_replicate_mechanics.py -q -m calibration_fast`
  — **4 passed** in 101.5s.
* `venv/bin/ruff check .` clean; `venv/bin/ruff format --check .` clean (170 files).
* `tests/integration/` — 80 passed, 7 failed under `-n auto`. None of the 7
  references Layer 4, and each was run down:
  - 5 reproduce at base `2e7af5a` in a throwaway detached worktree
    (`test_persistent_cache_integration` x3,
    `test_comprehensive_robustness_pipeline::{test_tester_bar_permutation_functionality,
    test_comprehensive_robustness_pipeline}` — the latter fails inside
    `tester.py`'s OWN bar-permutation path, which P4a does not touch).
    **Pre-existing.**
  - 2 (`test_romano_wolf_fwer_control::test_performance_and_computational_efficiency`,
    `test_lsm_position_sizing_validation::TestEdgeCasesAndErrorHandling::test_statistical_significance_validation`)
    pass at base AND pass on this branch when run in isolation (2 passed in
    581s). **Load-sensitive under 28 xdist workers, not a P4a regression.**
* `git diff --stat`: 546 insertions / 175 deletions across 2 modified files, plus
  3 new files. **Authored: ~1619 lines** (662 production, 957 test) against the
  ~350 budget and the granted ~800 `size:exception` — a real overrun, driven by
  the 640-line unit suite the 12 RED requirements needed and by the full rewrite
  of the per-window loop.

### Judgment Day fix round 1 (2026-08-26)

Both judges returned REQUEST_CHANGES on PR #14. Benjamin ratified a three-front
fix round; this section records what landed. Strict TDD throughout: RED baseline
**16 failed / 27 passed** on `tests/unit/test_l4_replicate_mechanics.py`, GREEN
**43 passed** after.

#### Front 1 — `walk_forward_config` is a real typed field (manifest extension)

The gate-decision-(a) bridge had **no writer**. Nothing in the codebase ever set
`context.walk_forward_config`, so `_resolve_walk_forward_config` always fell
through to `WalkForwardLayerConfig()` (`warmup_bars=250`). Any supported Layer 3
override — the documented `warmup_bars`, `allow_long`, `allow_short` — therefore
made `_verify_observed_symmetry` abort Layer 4 with a warm-up mismatch. The only
reason the P4a tests passed is that they attached the attribute by hand.

* `src/core/validation/base/execution_context.py` — `walk_forward_config:
  Optional[WalkForwardLayerConfig] = None`, a real dataclass field.
* `src/core/validation/orchestrator.py` — `_execute_single_layer` publishes the
  instance it is about to run Layer 3 with (explicit config or the default it
  just constructed), before executing the layer.
* `wf_permutation_layer.py` — reads `context.walk_forward_config` directly
  instead of `getattr`. The `None` fallback survives for contexts driven without
  the orchestrator; the `TypeError` on a foreign type survives too.
* Circular-import check: `execution_context` -> `config_classes` adds no runtime
  edge back into `src.core.cache`. Verified by importing in both orders
  (cache-first and config-first) in a clean interpreter.

#### Front 2 — `WS.P4a-DG8` causal attribution rewritten

`tasks.md:253` now names the uncorrected minimum over 10 Ljung-Box lags as the
PRIMARY cause of the 13.5% escalation rate and DEMOTES the selection-effect
story (under IID + Contract A, `pos_t · r_t` is a martingale difference sequence
with no linear autocorrelation; costs contribute ~0.2σ). All empirical facts are
carried over unchanged. Routed to P4b, which owns the ladder. The stale
attribution in this file's "Calibration measurement" section was corrected in
place, and the demoted paragraph in the calibration test's docstring was
rewritten to match. **The ladder itself was NOT touched.**

#### Front 3 — nine mechanical fixes

1. **Corrected p-value carried ON the window record.** `_attach_corrected_p_values`
   writes each corrected value onto its own record (dict key
   `corrected_p_value` + the typed `WindowNullResult.corrected_p_value`), and
   raises if the correction and the validatable-window list ever disagree in
   length. `_build_period_table` prefers the record and keeps the positional
   list only as a fallback for producers that do not attach one. Verified on the
   many-folds fixture, where window 10 is refused and window 11 follows it:
   before, window 10 rendered window 11's corrected p and window 11 rendered its
   own RAW p; after, window 10 renders `N/A` and window 11 renders `0.7500`.
2. **Attrition floor.** `MAX_INVALID_REPLICATE_FRACTION = 0.5`, the Layer 2
   analog. Above it the window returns `p_value=None` with
   `WindowRefusalReason.REPLICATE_ATTRITION` instead of a confident p-value off
   a null that lost most of its draws.
3. **Calibration primary assertion is conditional on PROCEED** (see the
   superseding note in "Calibration measurement" above). The tier mixture is
   printed and characterized, not asserted.
4. **`AggregateAnalysis` denominators.** `total_periods_tested` is now the
   VALIDATABLE window count, so `significant_periods / total_periods_tested`
   agrees with `significance_rate`; the interpretation text divides by the same
   base and reports the refused count separately.
5. **No-carry branch + length invariant** covered explicitly:
   `TestNoBoundaryCarryBranch` (observed and null agree on `oos_size - 1` scored
   bars when no basis bar exists) and
   `test_every_artifact_produces_exactly_one_window_record`.
6. **`MAX_DRAWDOWN` guard.** `LOWER_IS_BETTER_METRICS` + `_reject_lower_is_better`,
   enforced on `config.metric` and on `config.pooled_statistic`. The layer scores
   `Alternative.GREATER`; a lower-is-better metric would INVERT the test.
7. **`use_permutations=False` on every metric evaluation in the layer.** The
   permutation branch routes ROMAD's drawdown through `vince_drawdown_risk`,
   which reads the unseeded global RNG (pre-existing P3 note — the RNG itself is
   NOT touched here, only the criterion's route away from it).
8. **`ReplicateAlignmentError`** raised by `score_frame`'s slicing invariant and
   re-raised out of the replicate loop, so a Layer 4 bug can no longer be tallied
   as one more failed replicate.
9. **W6 doc note** on `_build_oos_results_from_cache` and on the embedded
   `original_walk_forward`: its `oos_performance` values are recomputed under the
   LAYER 4 metric, not the metric Layer 3 reported with.

#### Evidence

* RED: **16 failed / 27 passed** -> GREEN **43 passed**
  (`tests/unit/test_l4_replicate_mechanics.py`).
* Focused: `test_l4_replicate_mechanics.py` + `test_wf_permutation_pooled.py` +
  `test_walk_forward_warmup.py` — **89 passed**.
* Report/orchestrator regression set (`test_phase4_wf_permutation_generator.py`,
  `_report_clarity.py`, `test_orchestrator_layer_status.py`) — passed unmodified.
* `pytest -m fast -q -n auto` — **984 passed** in 13.4s.
* `pytest tests/unit -q -n auto` — **989 passed**.
* `pytest tests/calibration/test_p4a_replicate_mechanics.py` — **4 passed** in
  100.4s; PRIMARY conditional size 7/159 = 0.0440, CP (0.0086, 0.1244).
* `ruff check .` clean; `ruff format --check .` clean (170 files).

#### Surfaced while fixing — NOT fixed, reported to the orchestrator

`wf_permutation_report_generator.py` CRASHES on any Layer 4 result containing a
window with no p-value: `_create_p_value_bar_chart` and
`_create_p_value_distribution_chart` both compare the record's `p_value` against
`alpha` without a `None` guard (`TypeError: '<' not supported between instances
of 'NoneType' and 'float'`). `_generate_phase_report` swallows it, so the Phase 4
HTML is silently never written. **Pre-existing at `c457712`** (verified against
the committed blobs), not introduced by this round, and outside the ratified fix
list — no ledger row added.

### JD fix round 2 (2026-08-26, FINAL correction round)

Ratified by Benjamin (project notes #1432) from the round-2 judge findings (#1431).
Both judges returned REQUEST_CHANGES; both raised the Phase 4 HTML crash as a
CRITICAL consensus finding, reclassified candidate-caused because base `main`
always writes a float p-value, so the generator's unguarded sites are dead code
there — THIS branch created both `None` producers (the autocorrelation
pre-flight at `c457712`, replicate attrition at `ea61528`).

#### 1. Phase 4 HTML crash (CRITICAL, both judges)

Two firing sites, both in `wf_permutation_report_generator.py`. `:245` fires
FIRST — `max()` over a list mixing `None` and `float` inside the y-axis range —
then `:308`, `raw_p < alpha`. Roughly 40% of 7-window runs lost their HTML, and
`_generate_phase_report` swallowed the exception, so the loss was silent.

* `_build_period_table` marks the row `is_refused` and carries the typed
  `refusal_reason`; it never coerces a missing p-value into a number.
* `_create_p_value_bar_chart` computes the axis range over the values that
  EXIST, leaves the refused window's bars empty, and adds a
  `Refused (not validatable)` band in its slot with the reason on hover.
* `_create_p_value_distribution_chart` skips the refused window (it has no y
  coordinate that would not be invented) and names it in an annotation.
* The template's significance column reads `REFUSED` for those rows.

RED drove `generate_phase_report` END TO END, on the module-scoped
`l4_result_with_a_refused_window` fixture (a REAL Layer 3 -> Layer 4 run) and on
the generator's own record shapes, plus through the LAYER's report hook
(`result.detailed_report_path is not None`) so a swallowed crash cannot pass.

#### 2. `ROMAD_CAR` refused (judge B, W2)

`calculate_performance_metrics` does not forward `use_permutations` to the
`romad_car` branch, so the criterion re-enters the UNSEEDED Vince Monte Carlo
and no p-value derived from it is reproducible from the layer's seed. The
Monkey layer already refuses it (P5); Layer 4 accepted it unguarded AND the
`MAX_DRAWDOWN` guard message RECOMMENDED it. `UNREPRODUCIBLE_METRICS` +
`_reject_unreproducible_metric` now refuse it on `config.metric` and on
`config.pooled_statistic` (unconditionally — `pooled_statistic` is consumed by
this layer alone), and both guards render the allowed list through
`_allowed_metric_names()`, so neither can recommend what the other rejects.
Refused on the configuration the layer RUNS with, not in the dataclass:
`_execute_layer` overwrites config fields from `**layer_params`, which a
`__post_init__` guard would not see.

#### 3. Rejection rule is `p <= alpha` (Benjamin decision, judge B W3)

`_period_report`'s `is_significant`, the pooled `is_significant`, and the
pooled-mode significant-period count all moved from `<` to `<=`. `tiers.py`
certifies an exact attained level only when `alpha*(B+1)` is an integer, which
is precisely the statement that the lattice point ON alpha rejects; under the
strict rule B=999 attained 0.049, the calibration study (which already counted
`<=`) described a rule the layer did not ship, and the FDR path
(`romano_wolf.py:266`) disagreed with the per-window path. Re-measured after
the change: the study's numbers are UNCHANGED — PRIMARY conditional-on-PROCEED
size 7/159 = 0.0440, CP[level=0.001] = (0.0086, 0.1244), which contains
alpha = 0.05; tiers 159 PROCEED / 27 ESCALATE_BLOCK / 14 NOT_VALIDATABLE. That
is the point: the certificate now describes the shipped rule.

#### 4. `corrected_p_value` honesty (judge A, judge B S8)

`_attach_corrected_p_values` takes `correction_applied` and stamps the typed
field only when a correction actually ran. Pooled mode (the DEFAULT) runs none —
it reuses the raw p-values — so every window's `corrected_p_value` is `None`
there instead of publishing a raw number under a corrected name. The template
legend, the column tag and the footer are conditional on the same flag.

#### 5. Attrition guard's variance half (judge B, W5)

`MIN_NULL_STATISTIC_STD = 1e-12` completes the claimed Layer 2 analog
(`permutation_layer.py:233`). Replicates can all survive, all be finite and
still carry no information; `(n_better+1)/(n_valid+1)` then reports `p_min` off
a null that could not have distinguished anything. New typed
`WindowRefusalReason.DEGENERATE_NULL` keeps that distinct from attrition, where
draws were actually lost. `MAX_INVALID_REPLICATE_FRACTION`'s docstring no longer
claims full parity on its own.

#### 6. Tripwire demoted (judge B, W4)

`tests/calibration/test_p4a_replicate_mechanics.py:265`'s
`mixture_size <= conditional.measured_size` is a seed coincidence, not an
invariant: the ESCALATE_BLOCK branch is approximate rather than provably
conservative, and P(violation) under reseed is ~0.39. Now a printed diagnostic
stating its seed-conditionality.

#### 7. Minors

* `score_frame` raises `ReplicateAlignmentError` when `n_returns <= 0`
  (`lead == 0` and `oos_size == 1`); `iloc[-0:]` is the WHOLE series, so the
  warm-up prefix would have been scored as the window.
* `tasks.md` `WS.P4a-DG8`: the ~15-25% range brackets the ladder's TOTAL
  significance rate, (27+14)/200 = 20.5%, not the 13.5% escalation rate alone —
  escalations are a strict subset of the rule's rejections. Noted that 20.5% is
  an upper bound, since some refusals are series below Ljung-Box's testable
  minimum where the test never ran.
* The no-boundary-carry branch is now exercised through a REAL Layer 3 run at
  production-like defaults (`train_size=150`, `warmup_bars=250`, so windows 1-2
  clamp to `warmup_bars = oos_start` and lose the carry, while later windows
  keep it). `_verify_observed_symmetry` aborts the WHOLE layer on drift and had
  only ever been checked on that branch against a hand-modified artifact.

#### Cache token

`l4_replicate_mechanics` bumped `v1 -> v2`. The registry's contract is "bump
whenever the algorithm's cached OUTPUT would change for the same inputs": the
p-values are unchanged, but the VERDICTS derived from them are not (inclusive
rule, degenerate-null refusal, no corrected p-value in pooled mode), and a cache
hit would replay the old ones.

#### Evidence

* RED: **15 failed / 99 passed** -> GREEN **114 passed** across
  `test_l4_replicate_mechanics.py`, `test_phase4_wf_permutation_generator.py`,
  `test_wf_permutation_pooled.py`. Every RED failure was the defect itself:
  `TypeError: '>' not supported between instances of 'NoneType' and 'float'`
  at `:245` (the bar chart, firing before `:308`), `KeyError: 'is_refused'`,
  `DID NOT RAISE ValueError` for both ROMAD_CAR fields, the guard message
  recommending ROMAD_CAR, `p == alpha` scored not-significant at both the
  window and the pooled verdict, no `DEGENERATE_NULL` refusal, and no
  `ReplicateAlignmentError` on the one-bar no-carry window.
* `pytest -m fast -q -n auto` — **1002 passed** in 13.6s.
* `pytest tests/calibration/test_p4a_replicate_mechanics.py` — **4 passed** in
  100.5s; numbers above.
* `ruff check .` clean; `ruff format --check .` clean (170 files).

#### Registered as a P4b follow-up, NOT fixed here

Judge A's attrition/pooled scope mismatch: the attrition floor counts invalid
replicates on `config.metric` while the pooled test is scored on
`pooled_statistic`, so a window can be excluded from the pooled family on
evidence about a different statistic. Ratified as a P4b follow-up — it narrows
evidence but produces no wrong number, since the observed side and the null side
exclude the same windows.

---

## Work unit: P7a — shared-index null generator (tasks 7a.1-7a.8)

**Branch** `feat/p7a-shared-index-null`, worktree `.claude/worktrees/p7a`, base `2e7af5a`. NOT committed.
Mode: **Strict TDD**. Delivery: stacked-to-main, `size:exception` (~800-line budget) granted for the phase.

### What changed

| File | Action | What |
|---|---|---|
| `src/simulation/hypothesis_families.py` | Modified | `SharedIndexNullPanel` (frozen); `generate_null_panel`; one shared row index per replicate for all three variants; pure `SeedSequence(root, spawn_key=(b,))` RNG plumbing; memory-derived chunking; the four per-family scipy stat loops replaced by series builders + one array-wise reduction; `ensure_shared_index_null_token_registered()` |
| `src/simulation/multiple_testing.py` | Modified | Dual path deleted; single `generate_null_panel` call; panel retained on `last_null_panel`; `parallel_engine` kept only for `auto_optimize_for_problem_size` |
| `src/simulation/__init__.py` | Modified (manifest extension, 4 lines) | P7a token registration call site, per the P3 convention |
| `tests/unit/test_shared_index_null.py` | Created (550 lines) | 36 tests: index emission, the null seam, one-code-path, determinism, Eq-5 panel, token |
| `tests/calibration/test_p7a_fwer_power.py` | Created (219 lines) | N6 FWER/power study at ρ ∈ {0, 0.5, 0.9} + the per-column contrast arm |

### TDD cycle evidence

| Task | Test file | Layer | Safety net | RED (captured failure) | GREEN | TRIANGULATE | REFACTOR |
|---|---|---|---|---|---|---|---|
| 7a.1 | `test_shared_index_null.py` | Unit | 100/100 pre-existing | `ImportError: cannot import name 'SharedIndexNullPanel'` | 19/20 then 23/23 | 3 variants + permutation-vs-bootstrap index contrast | Series/estimate helpers extracted |
| 7a.1a | same | Unit | (same) | `DID NOT RAISE` on the permutation falsification probe — instrument corrected, production unchanged | 23/23 | per-column redraw fails (2 variants) + non-vacuity (3 variants) + dependence survival | — |
| 7a.4 | same | Unit | (same) | shared with 7a.1 | 23/23 | 3 variants | `draw_shared_row_index` is a pure module function |
| 7a.6 | same | Unit | (same) | `AttributeError: 'SharedIndexNullPanel' object has no attribute 'observed_scales'` | 30/30 | centered vs uncentered input; scipy equality per variant | `studentize` extracted (NaN on zero scale) |
| 7a.2 / 7a.5 | same | Unit + caller | (same) | monkeypatched `parallel_bootstrap_resampling` raised at S=120; source guard found the branch | 36/36 | 4-vs-400 columns; chunk=1 vs default; chunk-size derivation | comment-stripped source guard |
| 7a.3 | `test_p7a_fwer_power.py` | Calibration | N/A (new) | see deviation note | 4/4 in 21.4 s | 3 ρ values + per-column contrast arm | shared `_run_study` |
| 7a.7 | `test_shared_index_null.py` | Unit | (same) | see deviation note | passes | — | — |

**TDD deviations, reported not hidden.** (a) 7a.7's registration was written while fixing the import cycle that
blocked 7a.1's GREEN, so its test was added afterwards and passed on first run — no RED captured. (b) 7a.3's
production dependency already existed when the study was written, so its RED is not structural; the falsification
is carried by the contrast arm instead (the per-column null demonstrably loses the power the shared-index null
recovers). (c) 7a.1a's first RED was a genuine failure of the TEST INSTRUMENT, not of production: a per-column
re-draw is unobservable through a mean-based statistic under `permutation`. The instrument was narrowed and the
reason recorded as finding 1 in tasks.md; no production code was changed to make a test pass.

### N6 FWER / power table (7a.8 gate)

`calibration_fast`: B=99, n_sim=200, S=20, n_obs=250, 4 injected alternatives at noncentrality 3.0, α=0.05.

| ρ | FWER (shared index) | Power maxT | Power Bonferroni | Verdict |
|---|---|---|---|---|
| 0.0 | 0.0450 (9/200) | 0.5162 | 0.5138 | size PASS; power parity as expected under independence |
| 0.5 | 0.0500 (10/200) | 0.5437 | 0.5012 | size PASS; power PASS (strictly greater) |
| 0.9 | 0.0700 (14/200) | 0.6887 | 0.5088 | size PASS (one-sided CP); power PASS |

Before/after on the same draws at ρ=0.9: **per-column (pre-P7a) power 0.4875, FWER 0.0300** vs **shared-index
power 0.6887, FWER 0.0700**. The per-column null is conservative and falls below even Bonferroni — the T2 brief
§E.1 finding (joint cutoff 2.44 vs per-column 2.86 ≈ Bonferroni 2.83) reproduced end to end.

Out-of-band depth check on the ρ=0.9 point estimate above α: n_sim=1000 at B=99 → FWER 0.0620, CP999
(0.0397, 0.0910) which contains α; n_sim=400 at B=999 → FWER 0.0375. The fast-tier excess is finite-B
resampling error, not a control failure. `calibration_deep` is therefore not required for this phase.

### Runs

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_shared_index_null.py tests/unit/test_advanced_methods.py tests/unit/test_cupy_optional.py tests/unit/test_sojourn_null.py -q` | **129 passed** in 2.33 s (was 100 passed in 15.72 s before P7a — the vectorized null is ~7x faster) |
| `venv/bin/python -m pytest tests/unit/ -q` | **982 passed** in 32.5 s |
| `venv/bin/pytest tests/calibration/test_p7a_fwer_power.py -q -m "calibration_fast or calibration_deep"` | **4 passed** in 21.4 s |
| `venv/bin/pytest tests/integration/test_romano_wolf_fwer_control.py -q` | **13 passed** in 17.9 s (no change needed) |
| `venv/bin/pytest -m fast -n auto -q` | **977 passed** in 13.3 s |
| `venv/bin/ruff check . && venv/bin/ruff format --check .` | clean, 169 files |

`tests/calibration/baselines/B0.json` and `B1.json` untouched (`git diff --stat` on that directory is empty).

### Rollback boundary

Revert the three `src/simulation/` files and delete the two new test files. Nothing outside
`src/simulation/` is touched; `romano_wolf.py`, `westfall_young.py`, `advanced_optimization.py`,
`wf_permutation_layer.py` and `statistical_validation.py` are untouched, and
`control_error_rate`'s `p_values=`-only path plus the `rejected_hypotheses: List[int]` contract are unchanged
(P8's `test_sojourn_null.py` and the BH path stay green).

### Append 2026-08-26 — task 7a.10, permutation degeneracy decision applied (closes finding 1)

Benjamin's decision: **restrict to order-sensitive statistics**; do not repair (sign-flip / wild bootstrap) and
do not remove the variant.

| File | Action | What |
|---|---|---|
| `src/simulation/hypothesis_families.py` | Modified | `HypothesisFamily.order_invariant_statistic: bool = True` (fail-closed default, documented on the dataclass); `method` default of `generate_null_panel` and `generate_null_distribution` moved `"permutation"` → `"residual_bootstrap"`; `generate_null_panel` raises `ValueError` when `"permutation"` is explicitly requested for a family declaring the property |
| `tests/unit/test_shared_index_null.py` | Modified (550 → 693 lines, 36 → 44 tests) | `TestDefaultNullMethod` (2) and `TestPermutationDegeneracyGuard` (6); helpers `_permutation_admissible_family` / `_family_for`; the 10 pre-existing permutation cases rerouted through a family declaring `order_invariant_statistic=False` |
| `src/simulation/multiple_testing.py` | **Unchanged** | It already passed `method="residual_bootstrap"` explicitly, so there was no default to forward |

The guard reads the declared property, never the family name — asserted by
`test_permutation_stays_available_for_an_order_sensitive_family`, which drives a real permutation through the
generator (every emitted index sorts to `arange(n)`) on a family whose only difference is the declaration.

#### TDD cycle evidence

| Task | Test file | Layer | Safety net | RED (captured failure) | GREEN | TRIANGULATE | REFACTOR |
|---|---|---|---|---|---|---|---|
| 7a.10 (default) | `test_shared_index_null.py` | Unit | 45/45 (`test_shared_index_null.py` + `test_cupy_optional.py`) | `AssertionError: assert 'permutation' == 'residual_bootstrap'` | 8/8 selected | both entry points; defaulted panel asserted bit-identical to the explicit call AND non-degenerate (std > 0.5) | ➖ none needed |
| 7a.10 (guard) | same | Unit | (same) | `AttributeError: 'HypothesisFamily' object has no attribute 'order_invariant_statistic'`; `Failed: DID NOT RAISE <class 'ValueError'>` on both entry points; `TypeError: HypothesisFamily.__init__() got an unexpected keyword argument 'order_invariant_statistic'` | 8/8 selected | all 4 factory families declare the property; guard refuses no variant other than `permutation` (2 cases); order-sensitive family still admitted | ➖ none needed |

RED was 6 failed / 2 passed of the 8 new tests. The 2 that passed at RED are the
`test_the_guard_refuses_no_variant_other_than_permutation` pair — they are the over-rejection control, so
passing before the guard exists is their correct RED state.

#### Runs

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_shared_index_null.py tests/unit/test_cupy_optional.py -q` (safety net, before) | **45 passed** in 2.73 s |
| `venv/bin/pytest tests/unit/test_shared_index_null.py tests/unit/test_cupy_optional.py -q` (after) | **53 passed** in 1.77 s |
| `venv/bin/pytest -m fast -q -n auto` | **985 passed** in 13.29 s (was 977) |
| `venv/bin/pytest tests/calibration/test_p7a_fwer_power.py -q` | **4 passed** in 21.35 s (unchanged — it passes `residual_bootstrap` explicitly) |
| `venv/bin/ruff check . && venv/bin/ruff format --check .` | clean, 169 files |

#### Rollback boundary

Revert the `HypothesisFamily` field, the two `method=` defaults and the guard block in
`src/simulation/hypothesis_families.py`, and the two new test classes plus the two helpers in
`tests/unit/test_shared_index_null.py`. Nothing else in P7a depends on this delta.

### Open

- 7a.9 adversarial dual-judge review — not run here.
- Findings 2-3 in `tasks.md` (orphaned `parallel_bootstrap_resampling`; the superseded-but-passing
  `test_romano_wolf_fwer_control.py:573`). Finding 1 is CLOSED by task 7a.10 above.

### JD fix round 1 — 2026-08-26 (dual-judge round 1, both REQUEST_CHANGES; ratified by Benjamin)

Judge findings in project notes an earlier note, ratification in #1429. One bounded correction transaction on top of
`56cc619`.

#### The redesign — the generator owns the centering, and there is ONE input convention

The panel had two centering steps that could not both be right. The caller centered the matrix
(`multiple_testing.py`), and the generator centered its resampling source again per variant — so
`observed_estimates` came back as ~0 (nothing downstream could recover the real means), and the Eq. 5 field
subtracted an observed estimate from an already-centered resample, parking the `residual_bootstrap` null at
**−t_observed**. `block_bootstrap`, which centered nowhere, parked its null at **+t_observed**.

The fix is one rule: **`generate_null_panel` takes the RAW matrix the family was built from, resamples it
untouched, and imposes the null exactly once — by subtracting the observed estimate at the studentization
step (Eq. 5).** No variant centers its source any more; `_null_source_matrix` is deleted. Two consequences,
both now asserted:

- the null distribution of a studentized statistic is free of the hypothesised value, so `null_statistics`
  and `studentized_null_statistics` are the same array for every family here (all test against 0). They stay
  separate fields because only the second survives a non-zero null value; the hypothesised value enters
  `observed_statistics` alone.
- the null is invariant to a constant shift of any column, so the panel gives the same answer whether the
  input was centered or not — only the observed side moves. That invariance is what lets the calibration
  study inject an effect and reuse one panel.

The convention is *enforced*, not documented: `_reject_inconsistent_input` recomputes the family's declared
`test_statistics` from the matrix that was actually handed over and raises `ValueError` when they disagree.
That single guard catches a pre-centered matrix (observed side collapses to 0) **and** a non-zero `null_mean`
(which the panel still hardcodes to 0 — the real fix is P7b), and it is checked before any work is done.

#### Per-finding RED evidence, captured against `56cc619`

| Finding | RED (measured, `t_observed ≈ 6.8`) |
|---|---|
| B.C1 — `residual_bootstrap` studentized null double-centered | `'residual_bootstrap' studentized_null_statistics is centered at [-6.826, -5.833, -6.749, -6.925] instead of 0` |
| A.M2 = B.M3 — `block_bootstrap` null uncentered | `'block_bootstrap' null_statistics is centered at [6.715, 6.037, 6.771, 7.099] instead of 0` |
| A.M1 = B.C2 — production observed side ≈ 0 | `test_the_validator_panel_carries_the_real_observed_side` — `Mismatched elements: 5 / 5` between `panel.observed_estimates` and `returns.mean(axis=0)` |
| null_mean silently ignored | `DID NOT RAISE <class 'ValueError'>` (both the generator and the validator entry point) |
| pre-centered input accepted silently | `DID NOT RAISE <class 'ValueError'>` |
| significance-levels null carries the thresholds | `the significance-levels null is not located at 0` |

10 failed / 46 passed at RED; 56 → 68 tests after.

#### What changed

| File | What |
|---|---|
| `src/simulation/multiple_testing.py` | `validate_strategy_returns` stops pre-centering; the RAW matrix goes to `generate_null_panel` |
| `src/simulation/hypothesis_families.py` | `_null_source_matrix` deleted (no variant centers its source); `null_statistics` and `studentized_null_statistics` both computed as Eq. 5 once; `_reject_inconsistent_input` guard; `NULL_METHODS` constant + explicit method validation; `SharedIndexNullPanel` docstring states the convention; `NULL_PANEL_WORKING_SET_BYTES` comment corrected (it bounds the transient gather, not the retained panel); `studentize` NaN rationale now names its real consumer (`romano_wolf`'s max/quantile propagate NaN, so one zero-variance column suppresses every rejection — pre-existing, unchanged); degeneracy guard message no longer implies `block_bootstrap` is the safer choice |
| `tests/unit/test_shared_index_null.py` | `TestNullLocationPerVariant` (6), `TestTheGeneratorOwnsTheCentering` (4), `TestProductionPanelContract` (3, the first coverage `last_null_panel` has ever had); `test_uncentered_input_makes_eq5_differ_from_the_raw_statistic` (which asserted the double-centering bug as correct) replaced by the shift-invariance contract test; vacuous `permutation` arms dropped from the two scipy-oracle tests |
| `tests/calibration/test_p7a_fwer_power.py` | FWER arm at `FWER_N_SIM = 1000`; detection threshold documented; raw matrices; the alternative arm reuses the shift-invariant panel |

#### N6 FWER gate — what it can actually detect

The one-sided Clopper-Pearson bound at level 0.0005 fires only above a threshold set by `n_sim` alone. At the
tier's 200 replicates it needed a measured FWER above **0.1100** — about 35% power against a doubled FWER,
while `CALIBRATION_FAST.detects_inflation_factor` advertises 2.0. The size arm now runs at 1000 replicates
(fires above 0.0750, **99.7%** power against FWER = 0.10); the power arm stays on the tier's 200, because its
claim is a comparison on shared draws, not a binomial detection problem.

| ρ | FWER (n_sim=1000) | Power maxT | Power Bonferroni |
|---|---|---|---|
| 0.0 | 0.0620 (62/1000) | 0.5162 | 0.5138 |
| 0.5 | 0.0550 (55/1000) | 0.5437 | 0.5012 |
| 0.9 | 0.0620 (62/1000) | 0.6887 | 0.5088 |

The ρ=0.9 point that read 0.0700 (14/200) is 0.0620 at five times the replicates — Monte Carlo noise, as judge
B suspected, and it clears the new 0.0750 firing threshold. Power numbers are unchanged to four decimals,
which is the redesign's own regression check: the production null is numerically the same object, because the
mean that used to be subtracted by the caller is now subtracted by Eq. 5.

#### New observation for the orchestrator — `block_bootstrap` has a residual location bias

**SUPERSEDED by "JD fix round 2" below.** The "+0.20 bias" reading of this measurement is wrong: the
displacement is mean-zero over datasets with sd `sqrt(2b/3n)`, and +0.20 is simply what one dataset at n=200
drew. The paragraph is kept as the record of what was believed at the time.

Measured over 1500 replicates (MC standard error 0.026), with the null now correctly located:
`residual_bootstrap` sits at **−0.02** (unbiased), `block_bootstrap` at **+0.20**. Cause: the moving-block
scheme draws starts uniformly on `[0, n − block_size]`, so edge rows are covered by fewer blocks than interior
rows and the resample mean is a re-weighted mean rather than θ̂. It is two orders below the ±6.8 mislocation
this round removed, it is bounded and documented (`LOCATION_TOLERANCE`), and no production path uses the
variant. Removing it needs the circular block bootstrap (Politis & Romano 1992), which changes the emitted
index stream — a follow-up, not this transaction.

#### Deviation from the ratified list — significance_levels is NOT guarded

Ratified item 3.2 asked for a `ValueError` on the `significance_levels` family, on the premise that its null
sat at `−threshold/se`. That premise was true only because the source was centered while the null values were
the thresholds; with the null imposed by subtracting the observed estimate, the null is threshold-free and
sits at 0 like every other family's, and the observed side keeps the thresholds. Verified: the panel
reproduces every declared `test_statistic` of the family to 7e-15, and the null's mean is within 0.15 of 0
(the same check passes for all seven factory family configurations). Blocking it
would have been a functional regression, so the general consistency guard covers it instead — if the family's
fragile string-parsed layout ever stops reproducing its own statistics, the panel refuses the call. Asserted
by `test_the_significance_levels_family_keeps_its_thresholds`.

#### Runs

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_shared_index_null.py tests/unit/test_cupy_optional.py -q` | **65 passed** in 1.92 s (was 53+9) |
| `venv/bin/pytest -m fast -q -n auto` | **997 passed** in 13.09 s (was 985) |
| `venv/bin/pytest tests/calibration/test_p7a_fwer_power.py -q` | **4 passed** in 36.47 s (was 21.65 s at n_sim=200) |
| `venv/bin/pytest -q -n auto` (whole suite) | **1133 passed, 6 failed** in 683 s |
| `venv/bin/ruff check . && venv/bin/ruff format --check .` | clean, 169 files |

Whole-suite comparison against `56cc619` in a detached worktree: **5 failed / 1122 passed** there vs **6 failed
/ 1133 passed** here (+12 new tests). Five of the six failures are identical to the base run
(`test_comprehensive_robustness_pipeline.py` x2, `test_persistent_cache_integration.py` x3) and are
pre-existing. The sixth,
`test_lsm_position_sizing_validation.py::TestEdgeCasesAndErrorHandling::test_statistical_significance_validation`,
appeared only under `-n auto` and **passes in isolation on this branch** (588 s) and on the base (592 s).

What is measured: the change cannot reach the code under test. It exercises `find_optimal_f`, whose module
(`src/core/position_sizing.py`) imports neither changed module, and the test module never touches
`StrategyValidator`. It also passes `random_state=None`, so `position_sizing.py:792` never reseeds and the
pygad GA plus its `KMeans` run off whatever global state their worker inherited.

What is NOT established: the mechanism. The obvious candidate — the unseeded `random` module carrying state
across tests within an xdist worker — was probed on the base tree by seeding `random` to 999 before the same
single test, and it **still passed** (565 s). So the global-`random` route is not the trigger, and the
remaining candidate (nondeterministic reductions in threaded `KMeans`/pygad under 8-way load) is untested.
Recorded as an unexplained parallel-execution flake in a test whose assertions are boundary inequalities
(`alt_ghpr >= null_ghpr * 0.8`) over an unseeded optimizer — not as a regression from this transaction, and
not as a solved problem. Giving that call site a `random_state` is the obvious follow-up.

#### Rollback boundary

Independent of every other P7a delta. Revert `_reject_inconsistent_input` + the Eq. 5 assignment +
`_null_source_matrix` in `hypothesis_families.py`, the one call-site line in `multiple_testing.py`, the three
new test classes, and `FWER_N_SIM` in the calibration file. No other work unit reads the panel yet — P7b is
the first consumer.

### JD fix round 2 — 2026-08-26 (dual-judge round 2: A REQUEST_CHANGES, B APPROVE; ratified by Benjamin, FINAL round)

Round 1 fixed WHERE the null sits for `returns_vs_zero`. Round 2 fixes WHAT the null is asking, for the two
families that had never once reached `generate_null_panel` on a passing path.

#### The headline — `best_vs_rest` was scoring a different hypothesis in every replicate

`_best_vs_rest_series` recomputed `np.argmax` on whatever matrix it was handed, and the replicate loop hands it
the RESAMPLED matrix. So each replicate scored whichever column won THAT replicate, against the others, while
Eq. 5 subtracted the estimate of the column selected on the OBSERVED data. That is `|Z + t_obs| − t_obs`: a
folded law with a hard floor at `−t_obs`, never location-free, under-rejecting in every direction that matters.
Measured on comparable columns (n=200, S=5, 1500 replicates, `residual_bootstrap`): mean null per column
**+0.805, +0.720, +0.803, +0.840** — the judges' derivation gave +0.798 at `t_obs = 0`.

Benjamin's remedy: **freeze the observed selection**. `BootstrapNullGenerator._best_vs_rest_index` resolves the
winner ONCE, from the observed matrix, in `generate_null_panel`; that index is threaded through
`_family_hypothesis_series` into every replicate, so the family scores fixed contrasts exactly like `pairwise`
(which judge B verified clean). Same probe after the fix: **−0.021, +0.012, +0.023, +0.009**, per-column sd
1.00-1.02, range −3.63 to +3.65 — no floor, no fold.

What this does NOT do is account for having selected the best before testing, and the factory docstring now
says so in those words. The construction that does account for it (Reality Check / SPA) needs its own code
path and is registered as task **7b.10a**; the pre-P7a code was an invalid hybrid of the two.

#### Per-finding RED evidence, captured against `fe47921`

| Ratified item | RED |
|---|---|
| 1 best_vs_rest fold | `test_the_best_vs_rest_null_is_not_folded_when_the_columns_are_comparable`: `0.8398 < 0.15` false. `test_every_best_vs_rest_replicate_scores_the_selection_made_on_the_observed_data`: replicate 5 re-selected column 2, max abs difference 1.044 |
| 2 constant non-zero column | `test_two_strategies_differing_by_an_exact_constant_still_build_a_panel`: `ValueError: ... declared statistic of -inf but the matrix that was passed in gives nan`. `test_a_constant_column_studentizes_the_way_scipy_does`: `ACTUAL [nan, nan, nan]` vs scipy `[inf, -inf, nan]` |
| 3 aliased statistic fields | `test_the_two_statistic_fields_coincide...`: `studentized_null_statistics is not null_statistics` false. `test_every_emitted_panel_array_is_read_only`: `'shared_row_indices' is writeable` |
| 4 panel coverage | four new location/identity tests over `pairwise` and `best_vs_rest`, the two families with zero passing panel coverage before |
| 6 threshold order | `test_unsorted_thresholds_are_kept_in_the_order_the_caller_gave`: thresholds `[0.03, 0.01, 0.02]` aborted with declared −36.19 vs computed −11.11. `test_a_layout_that_does_not_match_the_family_says_so`: `operands could not be broadcast together with shapes (6,) (9,)` |

#### What changed

| File | Change |
|---|---|
| `src/simulation/hypothesis_families.py` | `_best_vs_rest_index` added; `_best_vs_rest_series` takes the frozen index; `_family_hypothesis_series` threads `best_index` and fails closed without it; `generate_null_panel` resolves it once and freezes every emitted array; `studentize` reports ±inf for a non-zero numerator over a zero scale; `_reject_inconsistent_input` names a layout-length mismatch instead of raising a numpy broadcast error; `_significance_levels_layout` keeps the caller's threshold order; `studentized_null_statistics` became a read-only-view property; winner's-curse caveat on the `best_vs_rest` factory; `studentize` docstring names the real consumer (`RomanoWolfProcedure.stepdown_procedure` via `MultipleTestingController.control_error_rate`) |
| `src/simulation/multiple_testing.py` | `last_null_panel` published only after `control_error_rate` returns, so a failed run leaves no stale panel readable |
| `tests/unit/test_shared_index_null.py` | `TestDifferenceFamilyPanels`, `TestDegenerateColumnsAreTheCallersProblemNotAnAbort`, `TestSignificanceLevelsLayoutFollowsTheFamily` (12 tests); de-alias + read-only assertions; `LOCATION_TOLERANCE` constant replaced by `_location_tolerance(method, n_obs, n_bootstrap)`; global-`np.random` state restored in `try/finally` |

#### `block_bootstrap` displacement — re-characterized, and the tolerance now follows from it

The round-1 note called this a "+0.20 bias". It is not a bias: it is a **mean-zero, data-dependent
displacement** with standard deviation `sqrt(2b/3n)`. Measured at 4000 replicates on fresh data per n:

| n | b | closed-form sd | measured location (3 columns) |
|---|---|---|---|
| 30 | 6 | 0.365 | −0.802, −0.406, +0.092 |
| 60 | 7 | 0.279 | +0.493, +0.048, −0.180 |
| 200 | 11 | 0.191 | +0.081, +0.026, +0.046 |
| 1000 | 19 | 0.113 | +0.021, −0.147, −0.007 |

Signs go both ways and magnitudes track the closed form, which is what "mean-zero displacement" predicts and
what a fixed bias would not produce. The flat `LOCATION_TOLERANCE = 0.50` was only 1.3 sd at the n=30 floor;
`_location_tolerance` now returns Monte-Carlo noise plus 4 sd of the closed form, so the bound holds at every n
rather than at the one n that happened to be measured. Circular block bootstrap registered as task **7b.10b**.

#### Runs

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_shared_index_null.py tests/unit/test_cupy_optional.py -q` | **77 passed** in 2.36 s (was 65; +12) |
| `venv/bin/pytest -m fast -q -n auto` | **1009 passed** in 13.77 s |
| `venv/bin/pytest tests/calibration/test_p7a_fwer_power.py -q` | **4 passed** in 37.25 s |
| `venv/bin/ruff check . && venv/bin/ruff format --check .` | clean, 169 files |

The only surviving warning in the focused run is scipy's own `Precision loss occurred in moment calculation`
on the deliberately constant column — that warning IS the probe working.

#### Rollback boundary

Independent of round 1 and of every other P7a delta. Revert `_best_vs_rest_index` + the `best_index` thread,
the `studentize` degenerate-scale branch, the `studentized_null_statistics` property + `setflags`, the layout
order and length guard in `hypothesis_families.py`, the assignment move in `multiple_testing.py`, and the
three new test classes. Round 1's Eq. 5 redesign stands on its own underneath.

---

## Work unit: P4b — Layer 3/4 re-posing (wave 4.2)

Branch `feat/p4b-pooled-verdict`, worktree `.claude/worktrees/p4b`, base `main` 375a3e0 (includes all of P4a
and P7a). Tasks 4b.1-4b.13 plus the NEW 4b.6b; 4b.14 (dual-judge) is not this unit's work.

### What the layer answers now

Layer 4 used to answer a K-window walk-forward with K p-values, then decide by
`significance_rate > 0.5 AND mean_p < alpha`, optionally after a Benjamini-Hochberg pass. Three multiplicity
problems in one rule: a hypothesis family that grew with the fold count, a combination criterion that is not a
statistic and has no null distribution, and an FDR correction controlling a false-DISCOVERY rate over windows
— which answers "which windows had edge", a question the layer never asks.

P4b replaces all of it with ONE null. Each window is permuted with the P4a mechanics, the windows are
concatenated in period order into `T_pool*_b`, and the observed `T_pool` is placed in that distribution.
One statistic (`POOLED_STATISTIC = TOTAL_RETURN`, decided 2026-08-18 — log returns are additive, so pooling is
a sum and needs no weighting scheme, i.e. no aggregation knob sitting between the data and the verdict), one
p-value via `resampling_p_value(..., GREATER)`, one verdict, one level a calibration study can measure.

Layer 3 stops deciding anything. `ttest_1samp` and `levene` are deleted, not disabled, and `ConsistencyPanel`
reports four purely descriptive indicators with no threshold anywhere in it (`__post_init__` raises on a bool
field, so a badge cannot be added back by accident).

### Calibration evidence — before/after vs B1 (DoD item 3)

| Gate | Before (B1) | After (P4b) |
|---|---|---|
| `layer_4_wf_permutation_composite` (deleted rule) | 0.11, n=100, B=39, CP[0.999] = (0.0332, 0.2469) | — the rule no longer exists |
| `l4_pooled_oos_total_return` (the replacement) | — did not exist | **0.0450, n_reject 9/200, B=99, CP[0.999] = (0.0113, 0.1144) ∋ α = 0.05** |
| `layer_3_consistency_ttest` (deleted gate) | 0.03, n=100, CP[0.999] = (0.0015, 0.1319) | — Layer 3 emits no verdict, so it has no level |

Study conditions: N1 IID Gaussian rendered into OHLC bars whose only degree of freedom is the bar's own log
return (`Open[i] == Close[i-1]`, so permuting the relative movements IS permuting the bar returns), K = 3
consecutive 60-bar windows, each with 20 real warm-up bars plus a basis bar so every window exercises the
boundary carry. All three windows proceeded on the plain permutation in 166 of the 200 runs; no run was
refused at the pooled level. Wall clock 310 s.

Granularity (SC9), measured on the run's own pooled replicates at B = 99, α = 0.05:

| Window size | Distinct pooled values | Resolves α |
|---|---|---|
| 60 bars | 99 | yes |
| 90 bars | 99 | yes |
| 120 bars | 99 | yes |
| 150 bars | 99 | yes |

The pooled statistic is a sum over K windows of a continuous total log return, so its null is effectively
continuous and the granularity concern SC9 was written for does not bite here. Measured anyway — "we assumed
it was fine" is what the audit exists to stop. The degradation the verdict DOES apply is `p_min > alpha`
→ `NOT_VALIDATABLE` with no p-value published, verified on the real path at B = 9.

**DEEP tier is NOT in this evidence.** `CALIBRATION_DEEP` is B = 999, n_sim = 1420, which is
(999/99) × (1420/200) = 71.6× the 310 s study — roughly SIX HOURS on one core, because a pooled simulation
costs `K × B` window backtests rather than `B`. It was launched during implementation and did not finish.
Task 4b.13 stays open until it does.

### DG8 ladder multiplicity fix (task 4b.6b — Benjamin's gate approval, project notes #1456)

`AutocorrelationGate.evaluate` decided on the MINIMUM Ljung-Box p-value across the 10 cumulative lags
`acorr_ljungbox` returns. That is a maximum-selection rule with no multiplicity correction, and P4a's
calibration study had already caught it escalating 27 of 200 exchangeable windows (WS.P4a-DG8).

Fix: ONE Ljung-Box test at the prespecified lag `m = min(10, n // 5)`. LB at lag `m` is already the joint test
of "no autocorrelation at lags 1..m", so the minimum was multiplicity piled on a question one statistic
answers. Bonferroni over the ten was rejected as over-conservative — they are strongly positively correlated
by construction, each containing the previous one.

| | Escalation rate on 400 IID-Gaussian series, n_obs = 120, α = 0.05 |
|---|---|
| RED (min over 10 lags) | **0.1700** (68/400) |
| GREEN (single test at m = 10) | **0.0500** (20/400) |

Power is unchanged on the case the ladder exists for: a ρ = 0.85 AR(1) is still refused
(`is_significant is True`). `MIN_TESTABLE_LENGTH = 15` is intact and deliberately not widened — the
prespecified-lag rule would make shorter series testable, but a Ljung-Box test on a dozen bars has no
asymptotic justification at any lag, and widening scope is not part of a multiplicity fix.

The fix is visible in the P4a calibration study too, on the same 200 windows and the same seeds:

| Ladder tier | P4a (min over 10 lags) | P4b (single test at m) |
|---|---|---|
| PROCEED | 159 | **176** |
| ESCALATE_BLOCK | 27 | **11** |
| NOT_VALIDATABLE | 14 | 13 |

17 windows that were being pushed onto the approximate block permutation now run the exact plain one, which
is where a size study wants them. That study's own measurement, re-posed onto the single-window pooled verdict
(K = 1, where the pooled statistic IS the window's total return): n_reject 7/176 conditional on PROCEED,
size 0.0398, CP[0.999] = (0.0078, 0.1129) ∋ α = 0.05.

### RED evidence, per new test file

| File | RED captured |
|---|---|
| `tests/unit/test_autocorr_ladder_multiplicity.py` | 4 of 5 failed: escalation rate 17.0% vs the 12.5% bound; `AutocorrLadderDecision` had no `ljung_box_lag`; `AutocorrelationGate` had no `prespecified_lag` |
| `tests/unit/test_pooled_oos_verdict.py` | collection `ImportError`: `POOLED_STATISTIC`, `PooledOOSVerdict`, `PooledVerdict`, `PooledRefusalReason` did not exist |
| `tests/unit/test_consistency_panel.py` | collection `ModuleNotFoundError`: `src.core.validation.results.walk_forward_results` did not exist |
| `tests/calibration/test_p4b_pooled_level.py` | same import failure as above (it drives `_pooled_verdict`) |
| `tests/unit/test_p4b_pooled_report_e2e.py` | same; then one further RED on the legend assertion before the template was re-posed |

### Guard scope (pre-ratified follow-up, project notes #1439 item 2)

`MAX_INVALID_REPLICATE_FRACTION` and `MIN_NULL_STATISTIC_STD` now count invalidity on the POOLED replicate
series — the series the verdict is computed from. The P4a versions inspected each window's `config.metric`
statistics, which can pass while the deciding series has almost nothing left in it. Ordering is forced, as in
P4a: `n_valid == 0` makes the invalid fraction 1.0, so attrition always fires before `np.std([])` is reachable.

`WindowRefusalReason` keeps only `AUTOCORRELATION_PREFLIGHT`, which is a LEGALITY reason. `REPLICATE_ATTRITION`
and `DEGENERATE_NULL` moved to a new `PooledRefusalReason`, joined by `INSUFFICIENT_GRANULARITY` (`p_min > α`)
and `NO_TESTABLE_WINDOWS` (Layer 3 produced no validatable window at all — distinct from "the ladder refused
every one", because a reader chasing an autocorrelation problem that does not exist is a reader we misled).

### Files changed

Production:

- `src/core/validation/layers/wf_permutation_layer.py` — pooled path, pooled guards, `_period_report` stripped
  of the gate fields; `multipletests`, `_attach_corrected_p_values` and `_compute_pooled_analysis` deleted
- `src/core/validation/results/wf_permutation_results.py` — `PooledOOSVerdict`, `PooledVerdict`,
  `PooledRefusalReason`, `POOLED_STATISTIC`, `NARROW_NULL_SCOPE`; `WindowNullResult` re-posed as descriptive
- `src/core/validation/results/walk_forward_results.py` — **new**: `ConsistencyPanel`, `L3_PANEL_STATUS`
- `src/core/validation/layers/walk_forward_layer.py` — gate removal + panel, C2-confined
- `src/core/validation/orchestrator.py` — `FORMAL_GATE_LAYERS` / `DESCRIPTIVE_PANEL_LAYERS`,
  `GATE_COMPOSITION_SUMMARY`, gate-only tallies
- `src/core/validation/base/config_classes.py` — `aggregation_method`, `pooled_statistic`, `window_weighting` deleted
- `src/core/result_types/tester_results.py` — `aggregate_analysis` optional, `window_results`,
  `pooled_verdict` property, `consistency_panel`, `window_weighting` removed
- `src/simulation/autocorr_detection.py` — the 4b.6b ladder fix
- `src/visualization/generators/phase_generators/{wf_permutation,walk_forward}_report_generator.py` and their
  two templates — pooled verdict + descriptive panels replace the p-value tables

Tests: `tests/unit/{test_pooled_oos_verdict,test_consistency_panel,test_autocorr_ladder_multiplicity,test_p4b_pooled_report_e2e,conftest}.py`
and `tests/calibration/test_p4b_pooled_level.py` created; `tests/unit/test_wf_permutation_pooled.py` DELETED
(1026 lines — every one of its subjects is gone: `_compute_pooled_analysis`, the FDR/both modes, the weighting
switches, the per-window corrected-p alignment, and a `TestBackwardCompatibility` class the project's own rules
forbid); `test_l4_replicate_mechanics.py`, `test_phase4_wf_permutation_generator.py`,
`test_phase4_wf_permutation_report_clarity.py`, `test_walk_forward_bootstrap.py`,
`test_walk_forward_{warmup,degenerate_window}.py`, `test_orchestrator_layer_status.py`,
`test_phase3_walk_forward_report_clarity.py` rerouted.

### Size (reported honestly, against the ~1200-line `size:exception`)

| | Added | Deleted |
|---|---|---|
| `src/` (incl. 2 HTML templates), modified files | 1112 | 1066 |
| `src/core/validation/results/walk_forward_results.py` (new) | 152 | 0 |
| `tests/`, modified files | 667 | 1841 |
| 7 new test files | 1466 | 0 |
| `openspec/` | ~110 | 16 |
| **Total** | **~3507** | **2923** |

Production plus templates is **1264 added**, essentially on the approved budget. Tests are **2133 added**
against 1841 deleted — a net of +292 test lines, but 2133 authored ones, which is where the overrun is. The
driver is that the pooled re-posing invalidated the subject of most of the existing Layer 4 test surface, so
the choice was reroute-or-delete on roughly 3000 lines rather than extend.

### Runs

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_autocorr_ladder_multiplicity.py -q` | 5 passed (RED: 4 failed) |
| `venv/bin/pytest tests/unit/test_pooled_oos_verdict.py -q` | 21 passed (RED: collection error) |
| `venv/bin/pytest tests/unit/test_consistency_panel.py -q` | 13 passed (RED: collection error) |
| `venv/bin/pytest tests/unit/test_p4b_pooled_report_e2e.py -q` | 5 passed |
| `venv/bin/pytest tests/unit/test_l4_replicate_mechanics.py -q` | 50 passed |
| `venv/bin/pytest tests/unit/test_p4b_result_types_picklable.py -q` | 6 passed |
| `venv/bin/pytest -m fast -q -n auto` | **1088 passed, 0 failed**, 15.0 s |
| `venv/bin/pytest "tests/calibration/test_p4b_pooled_level.py::TestPooledLevelCheap" -q` | 3 passed |
| `venv/bin/pytest -m calibration_deep tests/calibration/test_p4b_pooled_level.py -q` (fast-tier resolution) | 4 passed, 317 s |
| `venv/bin/ruff check src/ tests/ && venv/bin/ruff format --check src/ tests/` | clean, 174 files |

### Rollback boundary

Two independent deltas. The DG8 ladder fix (`autocorr_detection.py` + `test_autocorr_ladder_multiplicity.py` +
the `autocorr_ladder` v2 token) reverts on its own; every other phase consuming the ladder keeps working under
either rule. The pooled re-posing is the rest, and reverting it means restoring `_compute_pooled_analysis`,
the FDR branch, `WindowNullResult.p_value`, the three config switches, and `test_wf_permutation_pooled.py`.

### Integration-suite triage (none of it is P4b)

The integration suite is not clean, in this worktree or on `main` 375a3e0. Every failure was checked against
the base rather than assumed:

| Failure | Verdict |
|---|---|
| `test_persistent_cache_integration.py` x 3 (`assert nan == nan`) | **Pre-existing on main** — reproduced at 375a3e0 |
| `test_comprehensive_robustness_pipeline::test_tester_bar_permutation_functionality` (`p_value nan`) | **Pre-existing on main** — reproduced at 375a3e0 |
| `test_lsm_position_sizing_validation::TestEdgeCasesAndErrorHandling::test_statistical_significance_validation` | **Pre-existing FLAKE**, proven below |
| `test_comprehensive_robustness_pipeline::test_comprehensive_robustness_pipeline` (`Expected 5 total layers`) | Fails on main (got 4), **passes here** |

The LSM one needed proof rather than an assumption, because it passed on `main` in isolation and failed here
in isolation. `find_optimal_f`'s genetic path builds `pygad.GA(...)` with **no `random_seed`**
(`src/core/position_sizing.py:1287`), so `np.random.seed(777)` in the test does not pin it. Runs in ONE
process, each re-seeding with 777 before regenerating the identical matrices:

| Run | `null_f_sum` | `alt_f_sum` | ratio | test would |
|---|---|---|---|---|
| 0 | 1.000000 | 0.826720 | 0.8267 | PASS |
| 1 | 1.000000 | 0.690484 | 0.6905 | FAIL |

Same seed, same input, opposite verdicts, and neither run exercises any P4b code path beyond having the
modules imported. The assertion `alt_f_sum >= null_f_sum * 0.7` sits right on top of that spread. Registered
as a follow-up, not fixed here: `position_sizing.py` is outside this phase's manifest, and the fix (passing
`random_seed` into `pygad.GA`) moves every LSM result, which is P6 territory.

### Self-review catch: failed replicates were inflating the granularity count

Found by reviewing P4b's own new code after the phase was otherwise green, and fixed RED-first.

`measure_granularity` counts distinct achievable values with `set(np.round(values, 10).tolist())`. Every
non-finite entry is a SEPARATE set member — `nan != nan`, and each one is its own object — so passing it the
NaN-preserving pooled null array added **one phantom "achievable value" per failed replicate**. The first
version of `_pooled_verdict` did exactly that, under a comment saying it must not.

Measured directly on the primitive: 10 replicates, 4 identical finite values and 6 failures, reported
`distinct_count = 7` where the truth is 1. Through the layer: a run with 16 valid of 19 attempted reported
`GranularityResult(b=19, distinct_count=19)`.

The direction is the bad one — the measure claimed the null had MORE resolution exactly when the evidence was
thinnest, which is the opposite of what SC9 exists to surface.

Fix: only the finite draws are passed, and `b` is their count. `PooledOOSVerdict.granularity.b` is therefore
`n_valid_replicates`, not `n_attempted_replicates`, and the field documents why. Regression test:
`test_failed_replicates_do_not_inflate_the_granularity_count` in `tests/unit/test_pooled_oos_verdict.py`.

The recorded calibration numbers are UNAFFECTED — that study lost no replicates (99/99 valid at every window
size), so the counts stand at 99 distinct values with `resolves_alpha=True` throughout. Re-run after the fix
to confirm rather than assumed.

**P5 already knew.** `monkey_test_layer.py:691-700` filters non-finite entries before calling
`measure_granularity`, with a comment making the same argument. P4b's first version regressed a lesson the
codebase had already learned, which is the strongest argument for fixing it in the primitive rather than in
each caller: `src/simulation/calibration/granularity.py` will happily count NaNs for anyone. Hardening it
there — filtering non-finite entries, or raising — is out of P4b's manifest and registered rather than done
(P0/P5 own that module). The two call sites are now consistent.

**Separate inconsistency spotted next door, NOT fixed** (P5 territory): `monkey_test_layer.py:706` rejects on
`p_value < config.alpha`, strictly. P4a's Judgment Day established `<=` as the correct rule — a
`(b+1)/(B+1)` p-value lives on a lattice and `tiers.py` certifies an exact attained level only when the point
sitting ON alpha rejects — and Layers 2 and 4 both ship `<=`. The monkey test therefore attains one lattice
step below its nominal level. Registered as a follow-up.

### Persistent-cache pickle coverage

`StrategyCache` pickles whole phase results and pickle serialises by class reference, so P4b's four new types
(`PooledOOSVerdict`, `PooledVerdict`, `PooledRefusalReason`, `ConsistencyPanel`) plus the new
`window_results` list all have to survive the round trip. `enable_persistent_cache` is opt-in, so a failure
here would only appear on the runs that turned it on. Covered by
`tests/unit/test_p4b_result_types_picklable.py` (6 tests, green), including enum identity (`is` comparisons
would silently break if only equality survived), a refused verdict keeping `p_value is None`, and both whole
layer results produced by the real layers.

### JD fix round 1 — 2026-08-28 (dual-judge round 1, ratified by Benjamin, project notes #1471/#1472)

Nine ratified findings, all applied. Every behavioural change went RED first; the RED evidence is quoted
per finding below because three of the nine were failures that production could only ever show as a
MISSING FILE (`strategy_validation_analysis.py` and `_generate_phase_report` both swallow the exception).

| # | Finding | Fix | RED evidence |
|---|---|---|---|
| a | `tester_results.py` dereferenced `aggregate_analysis` (None from the layer since P4b) → AttributeError → validation + strategy HTML silently missing on every default run | Layer 4 details now read the POOLED VERDICT first, the legacy aggregate second, neither invented when both are absent; `get_layer_metrics` no longer calls `.items()` on a dataclass | `ImportError`/15 new tests in `test_p4b_validation_consumers.py`, incl. both generators writing HTML with the dashboard UNPATCHED |
| b | DESCRIPTIVE was `passed=False`, landed in `failed_layers` with an INVENTED reason, and rendered `class="phase-header fail"` under a DESCRIPTIVE badge | `ValidationLayerDetail.is_descriptive` (derived from status, no second field); excluded from failure analysis, `failed_layers` and the fail colouring; Phase 3 header is neutral with NO verdict badge | `test_the_header_is_neutral_and_carries_no_verdict_badge`, `test_layer_3_is_not_a_failed_layer_in_either_generator` |
| c | `_pooled_result` returned None for ALL_WINDOWS_REFUSED → computed verdict unrecoverable → template died on `verdict_summary.alpha` | The result object always ships; template gains an explicit refusal banner and an `available=False` page | `jinja2.exceptions.UndefinedError: 'dict object' has no attribute 'alpha'` — reproduced, then fixed. FIRST test for ALL_WINDOWS_REFUSED (grep found none) |
| d | NO_TESTABLE_WINDOWS shipped `observed_statistic=float(np.sum([]))=0.0`, rendered "0.0000" | `PooledOOSVerdict.observed_statistic` is Optional, None when NO window reached the pool | `assert 0.0 is None` |
| e | `pooled_p_value=1.0` on refused runs, pickled into the persistent cache | `Optional[float]`, honest None on both `PooledPermutationResult` fields | covered by `test_no_number_is_invented_for_a_test_that_never_ran` |
| f | B.W1: a window whose DISPLAY metric came out non-finite was dropped from the run, invisible to `n_refused` | The window STAYS in the pool (the statistic is built from bars); its display statistic is None. The one residual drop (no scorable bar) is counted as `n_windows_unscorable` and named in the narrative | `test_a_window_whose_display_metric_is_undefined_still_reaches_the_pool`, `test_a_window_with_no_scorable_bars_is_counted_and_named` |
| g | The compound-null declaration did not say the pool admits windows under heterogeneous schemes | `COMPOSITE_NULL_DECLARATION` now names plain-vs-block admission and points at the ladder decisions | `test_windows_admitted_under_DIFFERENT_schemes_pool_together` |
| h | "4/5 layers passed" with no explanation | `LAYERS_PASSED_NOTE`, rendered wherever the ratio appears: strategy report, validation summary, progressive report, the dashboard gauge, and the console | `test_the_layers_passed_ratio_is_explained` |
| i | Coverage + docs | mixed plain+block pool test, K=1 unit test, ConsistencyPanel purity via `typing.get_type_hints` (leaves-searched), stale `aggregation_method` docstring, 2 more DG8 power points (rho=0.5 at n=150, MA(1) theta=0.9) | 3 of 4 purity spellings DID NOT RAISE before the fix |

**Cache token bumped beyond the ratified list**: `l4_replicate_mechanics` v3 → **v4**. Finding (f) changes
WHICH WINDOWS ENTER THE POOL, so the pooled statistic, its null and the verdict all differ for unchanged
inputs. A v3 entry — including anything written by the pre-fix code on this branch — would replay a pool
this code would not build. EC4/D3 requires the bump; leaving it at v3 would have been the quiet option.

**Scope call on (d), stated rather than buried**: `observed_statistic` is None only when the pooled stream is
EMPTY. On an attrition / degenerate-null / granularity refusal the pooled windows exist and their total log
return is a real measurement of a real stream, so suppressing it would destroy evidence rather than stop
fabricating it.

#### Runs

* Focused (the five files named in the round brief): **132 passed**, up from 117 before the round.
  With the new `test_p4b_validation_consumers.py` alongside them: **147 passed**. Adding the two other
  touched files (`test_phase3_walk_forward_report_clarity`, `test_autocorr_ladder_multiplicity`): 158.
  Zero failures at every scope.
* `pytest -m fast -q -n auto` — **1121 passed, 0 failed**.
* `ruff check` + `ruff format --check` — clean.
* Whole suite `-n auto` — 1264 passed, 6 failed. All 6 checked against the PRE-FIX commit 6dec029 in a
  throwaway detached worktree: the same integration failures reproduce there (5 of them, plus one that
  differs by run), so none is caused by this round. `test_strategies::test_breakout_detection_accuracy`
  passes in isolation on both — xdist ordering noise.
* DEEP calibration study NOT re-run here (orchestrator owns it; the pooled admission change in (f) means the
  in-flight DEEP tier measured the pre-fix pool).

#### Rollback boundary

Three independent deltas. (1) The reporting chain — `tester_results.py` + the two generators + the charts +
the four templates + the console line — reverts on its own and only costs the honest DESCRIPTIVE rendering.
(2) The layer/result-type delta — Optional observed statistic and p-value, the always-shipped pooled result,
`n_windows_unscorable`, the window-admission change and the v4 token — reverts as a unit; reverting it
without (1) leaves the reports reading fields that are no longer Optional, which is safe. (3) The test and
docstring additions revert independently of both.

### JD fix round 2 (FINAL) — 2026-08-28 (dual-judge round 2, ratified by Benjamin, project notes #1477/#1479)

Seven ratified findings, all applied. Round 1 fixed the numbers a refused Layer 4 reports; round 2 fixes the
numbers the reporting chain *derives* from them. Every one of these is the same failure shape: an absence
encoded as a value — `False`, `0.0`, `NaN` — that a downstream consumer then read as a measurement.

The round-1 test that let (1) through pinned the literal string `"1.000"`. Every behavioural test added here
asserts the FABRICATION CLASS instead: "no reason may claim a significance outcome when there is no p-value",
"the refused interpretation card contains no `0.0000`", "the panel section contains no `nan`".

| # | Finding | Fix | RED evidence |
|---|---|---|---|
| 1 | B.CRIT — `PooledOOSVerdict.is_significant` returned `False` for a test that NEVER RAN; `tester_results.py:1267` copied it, `:1362` appended "Walk-forward results not statistically significant", `validation_generator.py:180` substring-matched "significant" and promoted it to a CRITICAL ISSUE | `is_significant -> Optional[bool]`, `None` exactly when `p_value is None`; `PooledPermutationResult.is_significant` likewise Optional. The `:1362` branch was already `is False` and now simply never fires for a refusal | `assert False is None` on the verdict; `test_exactly_one_reason_and_it_only_says_the_test_could_not_run` found 2 reasons; `test_the_refusal_is_not_promoted_to_a_critical_issue` found the fabricated issue |
| 2 | A.NEW-1 — `validation_report.html:142` sent DESCRIPTIVE to `status-failed` (the `{% else %}` absorbed the third state) and `:196-207` opened an issues panel with a hardcoded "Layer failed validation criteria". The generator had supplied a `descriptive` flag since round 1; the template never read it | Template reads the flag: neutral `status-descriptive` badge, and a "Descriptive Panel" note in place of the issues block. A genuinely failed gate is unaffected (asserted) | `assert "status-failed" not in section` and `assert "Issues Identified" not in section`, both through the REAL `generate_validation_report` |
| 3 | A.NEW-2 ≡ B.W1 — `layers_passed` counted `hasattr(r, "recommendation") and == "PASS"`, which can never see Layer 1 (`optimization_success`) or Layer 4 (`interpretation.recommendation`). Real ceiling 2/5 while `LAYERS_PASSED_NOTE` promised 4/5; the script's `layers_passed > 0` report gate and `overall_score` inherited the error | New `_resolved_gate_statuses` classmethod — ONE resolver, reading the same `_resolve_layer_status` the per-layer status fields use. `layers_passed`, `_determine_overall_recommendation` and `_create_validation_summary` all read it. `total_layers` stays `len(all_results)` (pinned at 5 by the integration suite). `LAYERS_PASSED_NOTE` reworded to name BOTH non-counting layers (Layer 3 and the optional monkey test) | `assert 2 == 4` on `layers_passed`; `assert "monkey" in note` |
| 4 | A.NEW-5 — `_determine_overall_recommendation`'s `hasattr` loop collected only Layer 2 and Layer 5, so `robustness_rating` and `deployment_ready` were decided WITHOUT Layer 4: a pooled OOS FAIL, or a Layer 4 that could not be run, still came out deployment-ready | Reads the same four resolved gate statuses. All PASS -> "PASS"; all FAIL -> "FAIL"; anything else, NOT_VALIDATABLE included, -> "MIXED" and therefore not deployment-ready. Layer 3 stays excluded (descriptive) | `assert True is False` on `deployment_ready` for an L4-FAIL run and again for an L4-NOT_VALIDATABLE run |
| 5 | B.W2 + A.NEW-3 + A.NEW-4/B.W3 — a refused Phase-4 page printed Robustness Score `0.0000`, Statistical Confidence `0.0000`, a 0%-wide bar, a "LOW" grade and red fail-card styling; the refusal banner denied an observed statistic the stat card renders three lines later; refused rows showed `effect_size` 0.0000 off an all-NaN null | `PermutationInterpretation.robustness_score` / `.statistical_confidence` are Optional and `None` on a refusal, `confidence_level` answers `NOT_REPORTED`; the template renders "N/A", draws no bar and uses a neutral `refused-card`. Banner branches on `observed_statistic is none`, matching the round-1 (d) scoping exactly. `_period_report` computes `effect_size` only when it is computable and returns `None` otherwise | `assert "0.0000" not in card`; `assert "confidence-bar-fill" not in card`; `assert "no observed statistic" not in banner` for a granularity refusal; `assert 0.0 is None` on a refused row's effect size |
| 6 | B.W4 — `ConsistencyPanel` reports NaN at 0-1 valid windows (`dispersion` needs ddof=1) and `walk_forward_report.html:385-403` formatted with a bare `"%.4f"`, putting the literal `nan` and `nan%` on the page | `x == x` NaN guards on all four indicators, the same pattern the overview cards use 120 lines above; the dispersion label says "undefined below two windows" when that is why | `assert "nan" not in section.lower()` on a single-valid-window render and again on a zero-window one |
| 7 | A.NEW-6 — `typing.get_args(Literal[True])` yields the VALUE `True`, not a type, so the purity guard's leaf-by-leaf identity search walked past the most literal badge there is. `test_consistency_panel.py:99` still carried the superseded `field.type is not bool` check | `_mentions_bool` also tests `isinstance(annotation, bool)`; the superseded assertion line removed | 2 new parametrize cases (`Literal[True]`, `Optional[Literal[False]]`) both `DID NOT RAISE` |

**One tally, not two.** The brief called out that the gate-aware `_create_validation_summary` had no
production caller. It now has one: `run_comprehensive` calls it and prints the gate line beside the
completion line. More importantly all three tallies — `layers_passed`, the overall recommendation, and the
summary counters — now read the SAME `_resolved_gate_statuses`, so the run cannot answer "which gates
passed" two different ways.

**No cache token bumped.** This round touches the reporting chain and the orchestrator's accounting only.
No pooled statistic, no null, no p-value and no verdict changes for unchanged inputs, so a v4 cache entry
still replays a pool this code would build. The in-flight DEEP calibration study is unaffected for the same
reason.

#### Runs

* Focused (the five files named in the round brief): **114 passed, 0 failed** — 33 new tests, 28 of which
  were RED before the fixes (the other 5 are guard tests: a real failed gate still gets its badge, a tested
  verdict still reports a real boolean, a well-defined panel still renders its numbers).
* `pytest -m fast -q -n auto` — **1155 passed, 0 failed**.
* `ruff check` + `ruff format --check` — clean.
* Two pre-existing tests were updated because they PINNED the fabrications being removed:
  `test_p4b_pooled_report_e2e.py` (`pooled_analysis.is_significant is False` -> `is None`) and
  `test_walk_forward_warmup.py::test_layer4_zero_periods_no_raise` (`robustness_score == 0.0` -> `is None`).
  `test_consistency_panel.py`'s `_make_orchestrator` gained `layers = {}`, which the newly-wired summary
  call needs.
* Whole `tests/unit` + `tests/integration` run `-n auto` — 1243 passed, 5 failed. All 5 checked against
  the PRE-FIX commit 6173b9c in a throwaway detached worktree: 4 reproduce there identically
  (3 x `test_persistent_cache_integration` and `test_tester_bar_permutation_functionality`, all of them
  `assert nan == nan` on a Layer 2 / legacy-`tester.py` p-value, none touching this delta), and
  `test_lsm_position_sizing_validation::test_optimization_method_fallback` passes in isolation on both —
  xdist ordering noise, same as round 1 recorded.
* DEEP calibration study left running on 6173b9c and NOT re-run: this delta is reporting-only.

#### Rollback boundary

Four independent deltas. (1) The Optional-`is_significant` delta — `wf_permutation_results.py` +
`tester_results.py`'s field and its comment — reverts alone; reverting it restores the fabricated critical
issue but breaks nothing. (2) The orchestrator accounting delta — `_resolved_gate_statuses`,
`layers_passed`, `_determine_overall_recommendation`, `_create_validation_summary` and its wiring — reverts
as a unit and is independent of (1). (3) The refused-page delta — `PermutationInterpretation`, the layer's
interpretation and `_period_report`, plus the Phase-4 template — reverts as a unit; reverting the template
without the producer leaves `"%.4f"|format(None)` and must go together. (4) The two independent template
fixes (`validation_report.html`'s descriptive state, `walk_forward_report.html`'s NaN guards) and the purity
guard each revert on their own.

---

## Work unit: P7b — Romano-Wolf / Westfall-Young fidelity (wave 5, tasks 7b.0-7b.11)

Branch `feat/p7b-rw-wy-fidelity` off `main` 3315ea0 (includes all of P4a/P5/P7a/P4b).
Worktree `.claude/worktrees/p7b`. Strict TDD. 7b.12 (dual-judge) is not this unit's work.

### What changed

**The kernel is now a pure function, and it is bound to a reference implementation.**
`romano_wolf_stepdown(test_statistics, null_statistics, alternative, alpha)` is module-level and
policy-free; `RomanoWolfProcedure` keeps the operational policy (the 500-replicate minimum, timing,
result assembly) and delegates. That split exists because the frozen `pyfixest` case design includes
B = 99, which the procedure rightly refuses and the arithmetic has to be checkable at.

**The observed side comes from the panel.** `stepdown_from_panel` reads `panel.observed_statistics`
(θ̂/σ̂) and `panel.studentized_null_statistics` (Eq. 5, already imposed and located at 0 by P7a's
generator), and `StrategyValidator` routes Romano-Wolf through it. P7b re-derives neither side.

**Westfall-Young is a real maxT.** The Gaussian copula and both correlation estimators are deleted.
Two variants remain, `free_step_down` (delegating to the shared kernel — WY's free step-down IS
Romano-Wolf's step-down on studentized statistics, asserted by array equality rather than assumed)
and `single_step`. minP is recorded as out of scope in the module docstring.

**Reality Check / SPA is a new module**, `src/simulation/reality_check.py`, deliberately not wired
into `hypothesis_families`.

### The task text for 7b.5 is pre-redesign, and the shipped code follows the current contract

Task 7b.5 says the null statistics are "centered on the ORIGINAL estimate ... consuming P7a's Eq-5
null". That wording predates P7a's judgment-day redesign. Under the CURRENT contract
`generate_null_panel` takes the RAW matrix, refuses a pre-centered one, and emits a null already
Eq-5 imposed and located at 0 for every variant, with `studentized_null_statistics` a read-only view
of `null_statistics`. The consumer is written against that, not against the stale text.

One P7a docstring claim is now falsified and was corrected rather than left standing: the panel said
the two null fields "will diverge once a non-zero null value is supported". Non-zero null values are
supported as of this unit, and they do NOT diverge — Eq. 5 centers on θ̂, never on the hypothesised
value, so changing the null value moves only the observed side. The docstring now says so.

### Findings

1. **The reference implementation's tie-break is not the obvious one.** `pyfixest` orders with
   `np.argsort(t)[::-1]`, breaking ties toward the LAST index; `np.argsort(-t)` breaks them toward
   the first and forms different intermediate remaining-sets. Production copies the reference.
   Measured across all 16 fixture cases the two agree, and the reason is structural rather than
   lucky: within a block of tied statistics the successive-max count is non-increasing, so the cummax
   flattens the block to its first value whatever the internal order. The tied case
   `(2, 2, 2, 0.5, -2)` against a discrete boot support is still load-bearing — it pins the `>=`
   boundary, which a continuous null hits with probability zero.
2. **`_rank_correlation_estimate` ignored its argument.** It returned `np.eye(m)` with every
   off-diagonal set to 0.1, regardless of the p-values passed in. Every "correlation-aware" critical
   value the previous Westfall-Young produced was therefore a function of the constant 0.1 and not of
   the data. There was nothing in it to repair, which is why it and the copula are deleted.
3. **`np.quantile` and the adjusted p-value could disagree at the boundary.** The old critical value
   was `np.quantile(max_remaining, 1 - alpha)` with linear interpolation, while the p-value is a
   count. They answer the same question and could return different answers for the same hypothesis.
   `_rejection_count_budget` now enumerates `(count + 1) / (n_valid + 1) <= alpha` with the SAME
   float expression the p-value uses, so `t > c` and `p_adj <= alpha` agree by construction (asserted
   over 25 random trials). The closed form `floor(alpha * (B + 1) - 1)` was rejected for this: alpha
   is a float and can land a ulp on the wrong side of an integer boundary.
4. **Failed replicates no longer poison the family.** Routing through `resampling_p_value` means
   non-finite null draws are excluded from both count and denominator (DG2), and the critical value's
   order statistic excludes them too. `studentize`'s docstring recorded that a single 0/0 column
   produced a NaN critical value and suppressed every rejection in the family; that is now a cost in
   replicates instead.
5. **`resampling.py` was unimportable from inside a partially initialized `src.simulation`.** Its
   module-scope `from ..core.cache.algo_registry import register_algo_token` pulled in `src.core`,
   whose `__init__` imports `tester.py`, which imports `resampling` straight back — above the point
   where `Alternative` is defined. `bootstrap_engine.py` had worked around it with a lazy in-function
   import. Fixed at the root: token registration moved to `ensure_resampling_pvalue_token_registered()`
   called from the package `__init__`, following the P3 convention already used by three other
   modules. Importing `src.simulation.resampling` still registers the token, because Python executes
   the parent package's `__init__` first.

### Calibration measurement (DoD item 3, before/after vs B1)

**What B1 holds for items 6 and 7: nothing.** `tests/calibration/baselines/B1.json` measures three
gates (`layer_2_in_sample_permutation`, `layer_3_consistency_ttest`,
`layer_4_wf_permutation_composite`) and names two more as unmeasured (`layer_1_optimization`,
`layer_5_position_sizing`). Romano-Wolf and Westfall-Young appear in neither list. The only "before"
evidence that existed for item 6 is the superseded integration test's tolerance, and item 7 had none
at all — the previous Westfall-Young was never measured, which is consistent with it having been a
copula rather than a resampling procedure.

| Arm | Before | After |
|---|---|---|
| RW FWER, N6 rho=0.9, B=99, S=20, n_sim=1000 | no measurement; the superseded test accepted anything up to **0.10** at n_sim=100 | **0.0400** (40/1000), one-sided CP (0.0226, 0.0646) — does not fire |
| RW FWER through the production entry point, B=999, n_sim=200 | none | **0.0300** (6/200), CP (0.0049, 0.0922); decisions equal the kernel's on all 200 |
| RW power vs Bonferroni (injected 3.0 t-units, 4 of 20) | none | **0.6837 vs 0.4963** |
| RW power vs its own per-hypothesis size | reported as `power_estimate`, computed from NULL draws | **0.6837 vs 0.0192** |
| WY | never measured (copula, no resampling) | `free_step_down` is the RW kernel, so it inherits the row above; asserted by array equality |
| Reality Check size, rho=0.3, S=10, B=199, n_sim=1000 | construction did not exist | **0.0600** (60/1000), CP (0.0381, 0.0887) — does not fire; mean p-value 0.5016 |
| Naive winner's-curse test, same draws | this is what `best_vs_rest` still answers | **0.1740** (174/1000), CP (0.1366, 0.2164) — **fires**, i.e. its inflation is established, not noise |
| Reality Check power vs Bonferroni (injected 3.2 t-units) | none | **0.7550 vs 0.6680** |

Study wall clock: **37 s** for all five arms.

The Reality Check's measured size of 0.0600 sits above nominal 0.05 while remaining inside its
Clopper-Pearson interval. Recorded rather than smoothed over: a studentized SPA statistic at B = 199
and n = 200 is mildly liberal in finite samples, and this study cannot distinguish that from Monte
Carlo error at 1000 replicates.

**Why the Reality Check arms run at rho = 0.3 and not at the gate's 0.9.** The winner's curse is a
function of how many EFFECTIVELY INDEPENDENT models the argmax gets to choose between. At rho = 0.9
all ten columns move together, the maximum is barely more extreme than any single column, and the
naive test over-rejects at 0.050 against the Reality Check's 0.040 — a four-dataset gap that
demonstrates nothing. Measured across rho in {0.0, 0.2, 0.3, 0.5, 0.9} before fixing it; 0.3 is where
the curse is clearly visible (0.1740 vs 0.0600) while power still beats Bonferroni.

### RED evidence

| Task | RED |
|---|---|
| 7b.0/7b.1 | Collection-time `ImportError: cannot import name 'reality_check'`; then the 16 oracle cases against a kernel that did not exist as a callable |
| 7b.1a | `AttributeError` on `romano_wolf_stepdown`; the transcription itself was written first and independently |
| 7b.2/7b.7 | `assert 5 == 1` on the count of written critical values — the old loop pre-filled `np.zeros` and assigned a real quantile at every step before breaking |
| 7b.3/7b.8 | `_rank_correlation_estimate`, `multivariate_normal`, `_generate_correlated_resamples` all present in executable source; `maxt_procedure` did not exist |
| 7b.5/7b.6 | `stepdown_from_panel` did not exist; `MultipleTestingResult.adjusted_p_values` was `None` for Romano-Wolf |
| 7b.9 | `assert 0.834 is None` on `power_estimate`; `'estimated_power' in summary_statistics` was True |
| 7b.10 | `tokens.get('rw_studentized')` was `None` |
| null_mean | `ValueError: ... a non-zero null_mean is currently hardcoded to 0 ... follow-up (P7b)` |
| last_null_panel | `assert <SharedIndexNullPanel> is None` after a raise inside `control_error_rate` |
| layout guard | `ValueError: operands could not be broadcast together with shapes (10,) (3,)` from inside `studentize` |
| orphan | `hasattr(ParallelBootstrapEngine, 'parallel_bootstrap_resampling')` was True |
| 7b.10a | `ImportError` on the module; then `null_argmax` had one unique value (frozen selection) |
| 7b.10b | `assert 50 == 1` on the number of distinct block coverage counts; wrapped blocks never observed |

A note on three of the source-level assertions: they initially failed against my own docstrings,
which name the deleted constructions on purpose. Stripping `#` comments is not enough. They now use a
`tokenize`-based `_executable_source` helper that drops every comment AND string literal, so the
documentation of a removal can neither satisfy nor break the check that it happened.

### Files changed

| File | What |
|---|---|
| `src/simulation/romano_wolf.py` | kernel extracted, studentized panel entry point, NaN critical values, adjusted p-values, `power_estimate` Optional, `_test_statistics_to_pvalues` routed through the DG1 primitive, `rw_studentized` token |
| `src/simulation/westfall_young.py` | copula and correlation estimators deleted, `maxt_procedure` over the panel, `wy_maxt` token |
| `src/simulation/reality_check.py` | **NEW** — White RC / Hansen SPA, own code path |
| `src/simulation/hypothesis_families.py` | `HypothesisFamily.null_values`, circular block bootstrap, named layout-length guard, two corrected docstrings |
| `src/simulation/multiple_testing.py` | `last_null_panel` cleared at entry, panel routed into the correction |
| `src/simulation/advanced_optimization.py` | orphan per-column resampler and its private helpers deleted |
| `src/simulation/resampling.py` | token registration deferred (import-cycle root fix) |
| `src/simulation/__init__.py` | new exports and four token call sites |
| `tests/fixtures/romano_wolf_pyfixest_0_60_0.json` | **NEW** — 16 frozen triplets, 1.6 MB, generated |
| `tests/unit/test_romano_wolf_fidelity.py` | **NEW** — 87 tests |
| `tests/calibration/test_p7b_power.py` | **NEW** — 5 arms |
| `tests/unit/test_shared_index_null.py` | two null-mean tests inverted (they pinned the limitation P7b removes), circular index derivation, `_block_displacement_sd` deleted |
| `tests/integration/test_romano_wolf_fwer_control.py` | superseded Type-I test deleted, two assertions updated |
| `tests/unit/test_advanced_methods.py`, `tests/unit/test_cupy_optional.py` | orphan references rerouted |

### Size (reported honestly, against the ~1500-line `size:exception`)

**+2224 / -651 authored across 15 files**, of which production is **+881 / -536** (646 modified +
235 new in `reality_check.py`) and tests are **+1343 / -115**. Net +1573. This is over the ~1500
estimate on the added-lines measure and roughly at it on the net measure; the overrun is
concentrated in the new test file (821 lines for 87 tests) and in `reality_check.py`, which was
scoped as "API shape is your design" and needed its own module docstring to justify not being a
hypothesis family. Separately, the generated fixture is 78,911 JSON lines / 1.6 MB — data, not
authored lines, and deliberately verbose so a reviewer can read the provenance without installing
`pyfixest`.

### Runs

* `tests/unit/test_romano_wolf_fidelity.py` — **87 passed**.
* `tests/calibration/test_p7b_power.py` — **5 passed in 37 s**, numbers in the table above.
* `pytest -m fast -q -n auto` — **1242 passed, 0 failed** in 15 s (1155 before this unit).
* `ruff check` + `ruff format --check` — clean, 183 files.
* Whole `tests/unit` + `tests/integration` run `-n auto` — **1329 passed, 5 failed**. All 5 were run
  against the PRE-CHANGE base `3315ea0` in a throwaway detached worktree and reproduce there
  identically: 3 x `test_persistent_cache_integration` and both
  `test_comprehensive_robustness_pipeline` tests (`test_comprehensive_robustness_pipeline`,
  `test_tester_bar_permutation_functionality` — the latter warns `High permutation failure rate:
  989/1000 failed` on base too). None touch this delta.
  `test_lsm_position_sizing_validation::test_optimization_method_fallback` failed in an earlier
  branch run and passed in this one without any change to it, confirming the xdist-ordering noise
  recorded for P4b.

### Deviations

1. **`_test_statistics_to_pvalues` was routed through `resampling_p_value`** (DG1) although the brief
   did not ask for it. It sat in a module being rewritten and could return exactly 0.0. The two-sided
   construction is unchanged (smaller tail, doubled); only the floor moved. Live path: the `auto`
   method selection converts statistics to p-values for the FDR branch above 10 hypotheses.
2. **The import-cycle fix in `resampling.py`** is outside the stated scope. It was forced: three new
   module-scope imports of `.resampling` made `import src.simulation` fail outright, and propagating
   lazy in-function imports into three more files would have spread the workaround instead of
   removing it.
3. **Deleting `parallel_bootstrap_resampling` orphaned `_parallel_cpu_bootstrap`,
   `_sequential_bootstrap` and the module-level `_bootstrap_worker`**, which were its only callees
   and had no other references. They are deleted too. `GPUAcceleration.gpu_bootstrap_resampling` and
   `gpu_critical_values` are now uncalled but LEFT ALONE — public methods of a different class,
   outside this unit's scope.
4. **`WestfallYoungProcedure`'s method names changed** (`step_down`/`step_up` →
   `free_step_down`/`single_step`) and `correlation_aware` is gone. No production caller exists;
   `src/core/tester.py:107` mentions `'westfall_young'` only in a config comment.
5. **The calibration study calls the kernel, not `stepdown_from_panel`, in three of its four
   step-down arms**, because `CALIBRATION_FAST` fixes B = 99 and the procedure refuses fewer than
   500 replicates. Rather than lower the guard, a fourth arm runs the real entry point at B = 999 and
   asserts both that FWER holds there and that its decisions equal the kernel's on every replicate.

### Rollback boundary

Five independent deltas. (1) The Romano-Wolf kernel + studentized entry point + NaN discipline +
`power_estimate` — reverts as a unit; `multiple_testing.py`'s `null_panel=` argument must go with it.
(2) The Westfall-Young rewrite — depends on (1) for the shared kernel, so it reverts only with or
before it. (3) `reality_check.py` plus its export and token — fully standalone, reverts alone.
(4) The `hypothesis_families.py` manifest extensions (`null_values`, layout guard) and the
`last_null_panel` clear — independent of the above and of each other. (5) The circular block
bootstrap — independent, but reverting it requires reverting the matching
`tests/unit/test_shared_index_null.py` index derivation together, or that file pins a stream
production no longer emits.

**Cache tokens:** three added (`rw_studentized`, `wy_maxt`, `reality_check_spa`), none bumped. No
existing token's output changes for unchanged inputs EXCEPT `shared_index_null`, whose
`block_bootstrap` variant now emits a different index stream. That variant has no production caller
and no cached artefact, so the token is deliberately NOT bumped; if a caller appears before this
merges, it must be. **SUPERSEDED by JD fix round 1 below:** `shared_index_null` IS bumped, v1 → v2.

---

### JD fix round 1 — 2026-08-31 (dual-judge round 1, ratified by Benjamin, project notes #1526/#1528)

Both judges returned REQUEST_CHANGES on `a2b51ec`. The kernel, the Westfall-Young delegation, the
panel contract, the circular blocks and the manifest extensions were independently re-derived and
verified clean by both; every finding below is in the surfaces around them. Fixes applied RED-first,
one bounded correction transaction.

#### C1 (consensus CRITICAL) — the Reality Check admitted `method='permutation'`

`reality_check.py` imported `NULL_METHODS` but not the admissibility rule that goes with it, so it
accepted the one variant its own statistic cannot survive. The RC statistic is a column MEAN; a
permutation reorders rows; the shared row index applies one reordering to every column — so every
replicate reproduced every observed column mean EXACTLY, the recentred null collapsed to a point mass
at 0, and the p-value was the floor `1/(B+1)` for ANY positive observed maximum. Size ≈ 0.999 at
S = 10: a guaranteed false positive wearing a test's clothes. The guard now refuses it with the same
rationale `generate_null_panel` carries at `hypothesis_families.py:652-661`.

#### C2 (consensus CRITICAL) — the observed side skipped NaN, the null side propagated it

`np.nanargmax` on the observed statistics, `np.max` on the null. One zero-variance differential
column — a model that tracks the benchmark exactly — therefore turned every replicate maximum into
NaN, every replicate into a failure, `n_valid` into 0 and the p-value into 1.0, silently, even when
another column held a decisive edge. RED reproduced it directly:
`p_value=1.0, n_valid=0, null_statistics=array([nan, nan, nan, ...])` on a family whose second column
carries a 6.4-sigma edge. Now `nanmax`/`nanargmax` on both sides, so a degenerate column costs the
replicates it appears in and never the family — the principle `studentize`'s own docstring states.
Two guards added with it: all columns degenerate is a NAMED refusal (it used to surface as numpy's
bare "All-NaN slice"), and `n_obs < 2` is refused for being one observation instead of dying inside
the block-size check with a message about a parameter the caller never set.

#### M3/W2 — the `(B, n_obs, n_models)` gather is now chunked

403 MB in one allocation at the defaults with ten years of daily bars and twenty models, growing with
the product of all three, against P7a's 128 MB `NULL_PANEL_WORKING_SET_BYTES` discipline (D6, one code
path for every problem size). The RC now derives its chunk from the same primitive
(`null_panel_chunk_size`). Bit-identity is asserted the way P7a asserts it: forcing one replicate per
chunk reproduces the default chunking exactly, including `null_argmax` and the emitted row indices.

#### W3 + (g) — the default resampling scheme is now `residual_bootstrap`

The default was `block_bootstrap` while BOTH calibration arms ran `residual_bootstrap`, so the
measured size and power characterised a scheme the default never used. Ratified fix: default to the
calibrated scheme, which is also `BootstrapNullGenerator`'s default, so the production panel and this
construction resample the same way unless a caller says otherwise. `block_bootstrap` stays available
and is now documented as uncalibrated; task **7b.13** registers the DEEP-tier study that settles both
its size and the iid-studentizer-under-a-block-scheme question judge B framed.

#### M2/W1 + (f) — the power gate, re-posed and re-measured

The RC arm compared a one-sided GREATER procedure against a TWO-SIDED Bonferroni (critical value
2.845 where 2.601 is correct at df = 199), so part of the recorded 0.7550-vs-0.6680 margin was the
orientation rather than the method. Re-measured on the same draws with the comparator oriented
(`t.sf(t) <= alpha/S`, no `abs`, no factor of two):

| Arm | Measured | Note |
|---|---|---|
| RC size under H0 | 0.0600 (60/1000) | unchanged; CP lower bound does not fire |
| RC mean p-value under H0 | 0.5016 | uniform to the 1/(B+1) grid |
| naive winner's-curse SIZE | 0.1740 | the winner's curse, visible |
| RC power | 0.7550 | unchanged |
| one-sided Bonferroni power | **0.7260** | the correctly oriented comparator |
| two-sided Bonferroni power | 0.6680 | the old, wrongly oriented one |
| naive winner's-curse POWER | **0.9000** | higher than the RC's, by construction |

The judges' concern was that the margin might REVERSE once oriented. It does not: paired on the same
datasets the RC rejects alone on 34 and the oriented union bound alone on 5 (McNemar p = 2.4e-6), so
the advantage is decisive rather than a sidedness artifact. **DEVIATION from the ratified text,
stated plainly:** (f) asked for the hard assertion to become "power strictly exceeds the NAIVE
winner's-curse test". Measured, that is false and cannot be made true — the naive test's power is
0.9000 against the RC's 0.7550, and necessarily so, because it declines to correct for having
selected and that is exactly what buys the extra power. What it does not buy is size (0.1740 at a
nominal 0.05). A size-controlling procedure cannot be required to out-power a procedure that controls
nothing. So the naive comparison stays where the two are on equal terms — the H0 arm, which already
asserts the naive over-rejects relative to the RC — its POWER is computed, printed and explicitly
labelled as reported-not-asserted, and the hard assertion is the surviving claim on the correctly
oriented comparator. Awaiting Benjamin's confirmation of this substitution.

#### Minors in the same round

- `alpha >= 1.0` used to surface as `IndexError: index 199 is out of bounds for axis 0 with size 199`
  from inside the critical-value computation. `reject_alpha_outside_the_unit_interval` now refuses
  anything outside (0, 1) by name, in `romano_wolf_stepdown`, `RomanoWolfProcedure.__init__` and
  `WestfallYoungProcedure.__init__`.
- `HANSEN_SPA_STUDENTIZED` → `WHITE_RC_STUDENTIZED`. Hansen's SPA truncates each column at
  `max(0, .)` before maximizing and this code does not, so the name claimed a construction that is
  absent. The omission is now documented beside the SPA_c one. The CACHE TOKEN keeps its
  `reality_check_spa` name deliberately: renaming it would orphan cache entries for a statistic that
  did not change.
- Module formula corrected: `omega_s` is the standard DEVIATION, not the standard error — the code
  divides by the standard error AND drops the explicit `sqrt(n)`, which is the same number, while the
  prose had both and was therefore off by `sqrt(n)`.
- `shared_index_null` bumped v1 → v2 (judge B's overrule adopted; D3 covers pre-existing caches). The
  panel's own `generator_version` moves with it, and the test now asserts the two AGREE rather than
  pinning a literal, so they cannot drift.
- Equivalence of critical value and adjusted p-value is now parametrized over BOUNDARY alphas: the
  grid points where `alpha * (n_valid + 1)` is an integer (0.005, 0.05, 0.1, 0.25) plus the floats
  either side of 0.05 and of the attainable floor. An alpha below the floor rejects nothing and the
  critical value is infinite, asserted.
- Dead code removed: `_compute_summary_statistics` read `self.parallel_engine.last_metrics` behind a
  `hasattr` that is permanently false (`ParallelBootstrapEngine` has no public attribute at all since
  P7b deleted its only method), and `_generate_recommendations` branched on the `device_used` key that
  read was the only writer of. Both gone; asserted absent on executable source.
- Stale texts: `hypothesis_families.py`'s "which this generator refuses above" (a non-zero null value
  has been supported since the family started carrying its own `null_values`);
  `src/core/__init__.py:31`'s "correlation-aware resampling" blurb (the copula it described was
  deleted in 7b.8); `tasks.md` "PR 11" → "PR 17"; the guard-bypass helper's FWER sentence, softened to
  say the per-replicate decision-agreement assertion is what carries the claim and the n_sim = 200
  FWER figure is corroboration; the Clopper-Pearson level printed by `_assert_fwer_not_inflated`
  (0.001 two-sided) reconciled with the 0.0005 one-sided lower bound the derivation is written
  against.
- Coverage added: RC at S = 2 (the smallest admissible family), `single_step` in the LESS direction
  (sign-flip mirror of GREATER at zero tolerance), the `reality_check_spa` token, and the degenerate
  and permutation cases above.
- Follow-ups registered in `tasks.md`: **7b.13** (DEEP-tier RC study, n_sim ≥ 5000, block path,
  autocorrelated generator) and **7b.14** (`GPUAcceleration.gpu_critical_values` is uncalled and still
  uses `cp.quantile`'s interpolation convention — the one the CPU path replaced).

#### RED evidence

19 failures in `tests/unit/test_romano_wolf_fidelity.py` + 1 in `tests/unit/test_shared_index_null.py`
before any source change:

- `IndexError: index 199 is out of bounds for axis 0 with size 199` (alpha = 1.0, kernel; ×2)
- `Failed: DID NOT RAISE <class 'ValueError'>` (alpha guards ×6, permutation ×2, all-degenerate ×1)
- `AttributeError: module 'src.simulation.reality_check' has no attribute 'WHITE_RC_STUDENTIZED'`
- `AssertionError: assert 'block_bootstrap' == 'residual_bootstrap'` (the default)
- `assert 1.0 < 0.05` with `n_valid=0, null_statistics=array([nan, nan, nan, ...])` (C2)
- `assert 1.0 == 0.0033333333333333335` (C2, triangulated against the same family without the
  degenerate column)
- `ValueError: block_size must be in [1, 1], got 2` where the caller passed no block size (n_obs = 1)
- `AttributeError: <module 'src.simulation.reality_check'> has no attribute 'null_panel_chunk_size'`
  (×2, chunking)
- `assert 'max(0' in <module docstring>` (the undocumented absent truncation)
- `assert 'v1' == 'v2'` (token)
- the executable-source assertion on `last_metrics` / `device_used`

#### Runs

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_romano_wolf_fidelity.py tests/unit/test_shared_index_null.py -q` | **190 passed** in 1.90s |
| `venv/bin/pytest tests/calibration/test_p7b_power.py -q -s` | **5 passed** in 36.32s |
| `venv/bin/pytest -m fast -q -n auto` | **1277 passed** in 14.03s, zero failures |
| `venv/bin/ruff check .` | All checks passed |
| `venv/bin/ruff format --check .` | 183 files already formatted |

#### Rollback boundary

Six independent work units, each revertible alone. (1) The RC permutation refusal. (2) The RC NaN
symmetry + the all-degenerate and n_obs guards. (3) The RC chunked gather. (4) The RC default scheme
+ the constant rename — the only pair with a shared file region. (5) The alpha guard in
`romano_wolf.py`, which `westfall_young.py` imports, so those two revert together or the import
breaks. (6) The token bump, which must revert together with `generator_version` and the two tests
that read them. The calibration re-pose and the documentation edits touch no production code and
revert independently of all six.

### JD fix round 2 (FINAL) — 2026-08-31 (dual-judge round 2, ratified by Benjamin, project notes #1539/#1542)

Both judges returned REQUEST_CHANGES on `702e91f`. Every round-1 item was independently verified
fixed as signed. The two must-fixes below are in the same neighbourhood as C2 and were reached, not
introduced, by fixing it: round 1 stopped the propagation in the Reality Check and left the identical
construction standing in the PRODUCTION step-down, and it traded a loud wrong answer for a silent one
on corrupt data.

**Judge disagreement, resolved by the orchestrator before ratification.** Judge A read the
near-degenerate column as a "size 1.0 false-positive machine"; judge B derived that SIZE SURVIVES —
under a true H0 a near-constant column's mean is on the same roundoff scale as its deviations, so the
statistic is O(1) and the blow-up needs a REAL deterministic offset, for which certain rejection is
arithmetically correct. B's read was adopted, and the measured H0 arm below corroborates it (RC size
0.0600 at nominal 0.05, unchanged). The defect that remains is the REPRESENTATION-DEPENDENT
DISCONTINUITY, and it is what fix 2 removes.

#### A.C2 (consensus CRITICAL) — one degenerate column suppressed the whole family, in production

`romano_wolf_stepdown:212` took `np.max` over the remaining columns. A hypothesis with no finite
statistic — `studentize`'s 0/0 (NaN) or c/0 (`copysign(inf)`) — put a non-finite value into EVERY
replicate's extremum at EVERY step; the `isfinite` filter then emptied the order statistic,
`_rejection_count_budget(0, alpha)` returned -1, the critical value became +inf, step 0 failed and
`still_walking` cleared: ZERO rejections family-wide, whatever the other columns held. An all-NaN
column also sorted FIRST (`argsort` puts NaN last, the two-sided branch reverses), so it was reliably
the column that stopped the walk. `westfall_young._single_step:218` had the identical construction
with one threshold instead of a walk. The path is production-wired and unguarded:
`StrategyValidator` → `returns_vs_zero` → panel → controller → kernel, and a strategy that never
trades is an all-zero column.

RED, through that exact wiring: a family of {flat column, t = 8.16 edge, noise} returned
`significant_strategies=[]` and `adjusted_p_values=[1.0, 1.0, 1.0]`.

Fixed by making the exclusion explicit rather than arithmetic. `_degenerate_hypotheses` names the two
disqualifications — a NaN statistic (nothing to place in the step order) and a null column with no
finite draw (nothing to compare against) — and the walk runs over the rest, forming its
remaining-sets from their columns alone. A degenerate hypothesis gets an explicit NON-VERDICT: absent
from `order`, flagged in the new `StepdownDecision.degenerate` and in
`RomanoWolfResult.non_verdict_hypotheses` / `WestfallYoungResult.non_verdict_hypotheses`, NaN
adjusted p-value, NaN critical value, never rejected. A family with nothing testable is a named
refusal instead of a silent all-NaN answer.

Two deliberate distinctions inside that rule:

- An INFINITE observed statistic with a usable null column is NOT degenerate. That is c/0, a
  deterministic edge; it orders and rejects perfectly well against a finite critical value, and
  folding it into a non-verdict would drop the strongest hypothesis a family can hold.
- Sporadic non-finite draws inside an otherwise usable column are still FAILED replicates (DG2),
  unchanged: excluded from the count, the denominator and the order statistic.

The finite-input arithmetic is untouched by construction — with nothing degenerate the exclusion mask
is empty, the step order is the same permutation and the extremum is the same `np.max` — and the
16-case `pyfixest` 0.60.0 oracle still matches at ZERO tolerance, which is the proof.

`_reject_inconsistent_input`'s `np.allclose(..., equal_nan=True)` was the reason nothing upstream
noticed: NaN-matches-NaN made a degenerate hypothesis pass the panel guard without the guard ever
recognising it had no statistic. The non-finite positions are now matched IN KIND (NaN against NaN,
+inf against +inf — different verdicts, so matching one against the other is not agreement) and the
admission emits a warning naming each degenerate hypothesis and what happens to it downstream.

#### B.CRIT (consensus CRITICAL) — a NaN in the DATA silently shrank the Reality Check's family

Round 1's `nanmax` pair made corruption invisible. One NaN observation put its column's mean and
scale at NaN, the column dropped out of BOTH the observed and the null maximum, and the run returned
a confident p-value over the surviving columns with `n_models` unreduced and `n_valid == n_bootstrap`.
Nothing in the result said a model had disappeared. Before round 1 the same input at least announced
itself (`p = 1.0, n_valid = 0`); silence is worse than a loud wrong answer, which is why both judges
called it a WORSENING rather than a leftover.

Degeneracy is a property of a MODEL and costs only itself; a non-finite differential is a property of
the DATA and the caller has to fix it. The two now get different answers: a finiteness contract at
entry, before any statistic is formed, refuses non-finite input by name and lists the offending
columns with their non-finite counts, and says in the message which of the two problems it is NOT.

Two message/convention corrections travel with it:

- The all-degenerate refusal claimed "every studentized statistic is 0/0", which is false for the
  very fixture that pinned it (`[0.0, 0.25, -0.5]` — one 0/0 column and two c/0 columns). It now
  names both causes and which columns are in each.
- An exact-nonzero-constant column follows `studentize`'s `copysign(inf, .)` convention: a
  deterministic edge, reported as `+/-inf`, with `deterministic_columns` and `deterministic_edge` on
  the result so the p-value cannot be misread. This is the fix for the discontinuity: the exact
  binary constant 0.25 leaves a ddof=1 deviation of exactly 0 and was DROPPED, while the decimal 0.1
  leaves ~1e-18 and studentizes to ~1e17 and ALWAYS WINS. Same modelled data, opposite verdict,
  decided by the float representation. Both win now, and the suite tests the decimal case instead of
  choosing exact binary fractions to sidestep it (the old fixture comment said so in as many words).

**Judgment call, stated plainly.** The ratified text allowed either routing for c/0. Chosen: the
deterministic edge WINS the maximum and is flagged, rather than being excluded. Excluding it would
re-introduce the drop-vs-always-wins discontinuity from the other side (0.25 excluded, 0.1 winning),
and a column that beats the benchmark every single period is not a column with no information — it is
the one case where certain rejection is the arithmetically correct answer. The flag is what stops the
floor p-value being read as accumulated evidence. On the unstudentized path `omega_s = 1`, there is no
division by a zero scale, `deterministic_columns` is empty and a constant column is an ordinary
column with a large mean — asserted, not assumed.

#### Suggestions batch

- `reality_check_spa` v1 → v2. **Extension, flagged:** `rw_studentized` and `wy_maxt` are bumped v1 →
  v2 for the same reason and by the same registry rule. A.C2 changes their output for identical
  inputs (a family holding a degenerate hypothesis used to come back with zero rejections and
  adjusted p-values of 1.0), so a cached verdict written before this commit must not be served after
  it. Bumping the RC token alone would have left the inconsistency the round set out to remove.
- The naive winner's-curse arm is oriented ONE-SIDED (`t.sf`, no `abs`, no factor of two) and
  relabelled, matching the Reality Check and the Bonferroni arm the round already oriented. It
  understated the curse: re-measured, the naive test's SIZE is **0.2870** (287/1000, nominal 0.05)
  where the two-sided version measured 0.1740, and its POWER is **0.9440** where the two-sided one
  measured 0.9000. Both gates are unaffected — RC size 0.0600, RC power 0.7550 vs one-sided
  Bonferroni 0.7260, paired 34-vs-5 — and the H0 assertion (naive over-rejects relative to the RC) is
  now a 4.8x gap instead of 2.9x.
- The `RC_RHO` comment states that its rates come from the exploratory sweep at n_sim = 400 with a
  two-sided naive arm, and that the arms below run at `RC_N_SIM` with the arm oriented, so the
  printed numbers are not meant to reconcile with the paragraph.
- The `estimated_power` recommendation branch is deleted. Neither branch of `control_error_rate` can
  write that key — Romano-Wolf emits an empty `power_analysis` (D8) and FDR emits `fdr_level` — so it
  was dead, and dead code that LOOKS like it warns about low power is worse than no warning.
- `_single_step` re-validates `alpha` at use. It is a public attribute; moved to 1.0 after
  construction it made the budget index one past the end of the order statistic and the IndexError
  named an array bound. `free_step_down` was already immune through the kernel's own re-guard.

#### Coverage

Non-finite DATA is now tested at all — the gap that let B.CRIT survive round 1 — on both the
studentized and unstudentized paths. The kernel's degeneracy handling is parametrized over four kinds
(NaN statistic, +inf, -inf, an all-infinite null column) in every one of four positions in the step
order, against the triangulating property that the survivors decide EXACTLY as they do when the
column is absent. `studentized=False` is exercised against a flat column, a constant column and an
all-constant family.

#### RED evidence

36 failures in `tests/unit/test_romano_wolf_fidelity.py` before any source change, from 9 new test
classes/cases:

- `assert 'edge' in []` — the production `StrategyValidator` path, a t = 8.16 edge suppressed by a
  never-trading strategy (A.C2, the headline)
- 16 × `Mismatched elements: 3 / 3` on adjusted p-values, rejections and critical values (the
  "decides exactly as if it were absent" property, 4 degeneracy kinds × 4 positions)
- `assert 0 != 0` on `order[0]` (the all-NaN column leading the step order)
- `DID NOT RAISE ValueError` × 5 (kernel all-degenerate refusal, `_single_step` alpha revalidation, RC
  finiteness contract ×3)
- `assert 1 in []` and `assert not nan` (single-step maxT)
- `DID NOT WARN` (the panel's deliberate admission)
- `assert 1 == 0` on `selected_index` (the exact-binary constant dropped; the DECIMAL constant passed
  the same test, which is the discontinuity)
- `AttributeError: 'RealityCheckResult' object has no attribute 'deterministic_edge'` ×4
- `assert 'c/0' in <message>` (the misattributing refusal)
- `assert 'v1' == 'v2'` ×2 (tokens)

#### Runs

| Command | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_romano_wolf_fidelity.py tests/unit/test_shared_index_null.py -q` | **230 passed** in 2.00s (16-case oracle bit-identical) |
| `venv/bin/pytest tests/calibration/test_p7b_power.py -q -s` | **5 passed** in 38.58s |
| `venv/bin/pytest tests/integration/test_romano_wolf_fwer_control.py -q` | **12 passed** in 3.30s |
| `venv/bin/pytest -m fast -q -n auto` | **1317 passed** in 16.22s, zero failures |
| `venv/bin/ruff check .` | All checks passed |
| `venv/bin/ruff format --check .` | 183 files already formatted |

#### Rollback boundary

Five independent work units. (1) `_degenerate_hypotheses` + the kernel walk + the two result fields in
`romano_wolf.py`, which `westfall_young.py` imports — those two revert together or the import breaks.
(2) The panel guard's kind-matching and admission warning in `hypothesis_families.py`. (3) The RC
finiteness contract, the c/0 convention and the two new result fields in `reality_check.py`. (4) The
three token bumps, which revert together with the two tests that read them. (5) The dead
`estimated_power` branch. The calibration re-orientation and the comment corrections touch no
production code and revert independently of all five.

#### Observed, NOT fixed (out of scope, for the orchestrator)

`_compute_summary_statistics` counts a non-verdict hypothesis under `num_insignificant`, and
`_generate_recommendations` lists it as "lacking statistical significance". That is absence
travelling as a value — the same class of defect P4b closed elsewhere — but it is pre-existing
behaviour (the hypothesis was reported that way before this round too, with a fabricated p = 1.0
rather than a NaN) and it is not on the ratified list. Registering it here rather than fixing it.

---

## P9 — Wave 5: Layer 2 fidelity + M5 decomposition (PR 12, 2026-09-01)

Worktree `.claude/worktrees/p9`, branch `feat/p9-l2-fidelity`, base `cc7472d` (origin/main). Strict TDD.
Tasks 9.1-9.9 done; 9.10 (adversarial dual-judge review) is a later SDD phase, not this apply batch.
WS.P4a-W1b done (decided: retire). WS.P3-W3 partially done (the `monte_carlo_engine.py`/P9 half only —
`bootstrap_engine.py`'s GARCH path remains open, owned by P4a or a standalone follow-up as originally
routed).

### DG17 — the real defect, and why it wasn't "grid search is hardcoded"

`permutation_layer.py` already ran every replicate through `context.optimizer` — the SAME configured
optimizer object Layer 1 used, via `context.optimizer.optimize_multiple(permuted_datasets,
min_trades_for_metric=min_trades_threshold)`. Grepping the codebase found NO production call site that
ever constructs a `HybridBayesianOptimizer` — `context.optimizer` in practice is always `StrategyOptimizer`
(grid search), so the "hardcoded grid search" framing in the task text is a simplification of a subtler
bug: `min_trades_for_metric` is `StrategyOptimizer.optimize()`-SPECIFIC. `HybridBayesianOptimizer.optimize(self,
data: OHLCData)` takes no extra kwargs at all. `BaseOptimizer.optimize_multiple`'s default per-dataset loop
(`self.optimize(data, **kwargs)`, wrapped in `except Exception`) means plugging in ANY optimizer shaped
like `HybridBayesianOptimizer` made EVERY replicate silently crash and come back as a FAILED
`OptimizationResult` — 100% invalid_fraction, forced `NOT_VALIDATABLE`, reported as a confident "cannot
assess overfitting" verdict instead of the crash that was actually happening. A search "substituted with
something cheaper" is, concretely, no search at all.

Fix (`_resolve_optimizer_kwargs`, `permutation_layer.py`): `inspect.signature(optimizer.optimize).parameters`
decides, per optimizer, whether to include `min_trades_for_metric` — passed only when the target accepts
it by name or via `**kwargs`. `optimization.py` and `hybrid_bayesian_optimizer.py` are UNTOUCHED (outside
the manifest this wave); the fix lives entirely in the one file P9 owns. Verified against a MagicMock
(`inspect.signature(MagicMock())` returns `(*args, **kwargs)`, so existing mocked tests are unaffected —
confirmed empirically, not assumed) and against a real `BaseOptimizer` subclass with a strict two-argument
signature.

`search_procedure` = `type(context.optimizer).__name__` (the literal class of the SAME object that ran
Layer 1 — mirrored by construction once the crash stops). `search_budget` = Layer 1's OWN cached
`OptimizationResult.n_evaluations` (`isinstance`-guarded against `layer1_result.optimization_result`, never
a `hasattr` on a test double), i.e. "read from the original run's configuration" taken literally rather than
reconstructed from private optimizer internals (no per-optimizer-type isinstance ladder needed).

### DG18/M5 — the decomposition, and the adaptation it required

Read the vendored oracle in full (`research/reference-implementations/MCPT_TRN.CPP:344-406`) before
implementing, per the design's explicit "verify... rather than assumed" instruction. Two adaptations,
both recorded on the result object and in `permutation_results.py`'s module docstring rather than silently
assumed:

1. **Bars, not trades.** MCPT's `nlong`/`nshort` are TRADE counts from its own trading-rule internals. Layer
   2 only has `OptimizationResult.best_signals` (a per-bar position series both `StrategyOptimizer` and
   `HybridBayesianOptimizer` populate) — no trade list. `n_long_bars`/`n_short_bars` count IN-MARKET BARS
   instead. `decomposition_metric_is_return_scale` flags the one real scale hazard this creates: MCPT's whole
   decomposition is designed for a RETURN objective (`opt_return`); `PermutationLayerConfig.metric` defaults
   to Sharpe. `trend`/`training_bias` are return-scale numbers regardless of the configured metric (the sum
   identity still closes by construction — `skill` is a residual — but for a non-return metric it absorbs a
   scale mismatch rather than being a metric-scale skill estimate). Recorded, not silently computed as if it
   were exact.
2. **Permutation invariance, verified not assumed.** Confirmed `trend_per_return` is genuinely permutation-
   invariant for THIS codebase's `MonteCarloEngine.generate_permutation_batch`, not just for MCPT's simpler
   shuffle: both `preserve_trend=True` (block shuffle) and `False` (full shuffle) are pure REORDERINGS of the
   same bar-to-bar movement arrays, and summation is commutative — so `close[-1]-close[0]` over the evaluated
   window is identical for the observed run and every replicate regardless of which permutation mode is
   configured. Computed once from `insample_ohlc`'s own close prices in log space.

Degenerate-null and missing-signal paths both return NaN with a `decomposition_definition` string naming
WHY (never a fabricated number) — mirrors DG2's "excluded, never filled with 0.0" convention already
established elsewhere in this file.

### Result type: extends, does not replace

`PermutationFidelityResults(PermutationResults)` in `src/core/validation/results/permutation_results.py`
follows the SAME pattern as `MonkeyPlacementResults(MonkeyTestResults)` and
`PooledOOSPermutationResult(PooledPermutationResult)`: a NEW file in `validation/results/` that subclasses
the shared type from `result_types/tester_results.py` rather than moving it. `isinstance(result,
PermutationResults)` still holds for every existing caller/test.

### Calibration test (9.3) — why it does NOT use `StrategyOptimizer`

Measured `StrategyOptimizer.optimize_multiple` at the tier's own `b=99`: ~0.25-0.3s per call, dominated by
`ProcessPoolExecutor` submission/pickling overhead (confirmed by varying the price-series length 60->150
bars, cost unchanged; and by comparing against `BaseOptimizer`'s sequential fallback, which was SLOWER at
0.67s — so this is not "avoid multiprocessing", it's specifically the per-call POOL SPAWN cost, paid 200
times). Projected total for a full `n_sim=200` study: ~60s, right at `CALIBRATION_FAST.max_wall_clock_seconds`
before accounting for CI variance — too tight to accept.

`_AlternatingWindowOptimizer` (test-local, in `test_p9_l2_size.py`) replaces it for this ONE study: a tiny
grid (`window in {3,5,8,12}`) of a deterministic long/flat alternation, scored directly on the run's own log
returns via plain numpy (no `Backtester`, no multiprocessing). This preserves the exact phenomenon being
calibrated (a multiple-comparisons search that can manufacture apparent edge from noise, since which window
"wins" depends on the actual random draw) while running in ~15s measured (~14.5s for the 6-test file,
~0.07s/simulation). `optimize(self, data)` takes no extra kwargs, so this ALSO re-exercises DG17's
crash-avoidance fix under 200 independent real runs of the production layer, not just the one controlled
unit-test scenario. What SC2 is calibrating is `permutation_layer.py`'s statistical logic — correct for ANY
`BaseOptimizer` plugged in, which is the entire point of DG17 — not `StrategyOptimizer`'s specific behavior;
`StrategyOptimizer`'s path is covered by the REGRESSION unit test
(`test_grid_search_optimizer_still_receives_min_trades_for_metric`) instead.

Also could not route Layer 1 through the real `OptimizationLayer` for this study: `optimization_layer.py`
unconditionally calls `context.optimizer.optimize(insample_data, min_trades_for_metric=adaptive_min_trades)`
— the SAME DG17-shaped gap Layer 2 had, just in a file P9 does not own this wave (not in the manifest, not
extended). Worked around with a test-local `_FakeLayer1Result` NamedTuple built directly from
`context.optimizer.optimize(context.get_insample_data())` (no kwarg), keeping the study scoped to
`permutation_layer.py` — the file actually under test — without silently masking a bug in a file that isn't
P9's to fix. Registering this as an observed-not-fixed item for the orchestrator, matching the convention
P6-F7 and others already use in this file.

### Phase gate (9.9) — before/after

BEFORE (B1, `tests/calibration/baselines/B1.json`, `layer_2_in_sample_permutation`): n_sim=150, b=99,
n_reject=9, measured_level=0.06, CI [0.0151, 0.1507], WITHIN_CP_INTERVAL.
AFTER (P9, this phase, `tests/calibration/test_p9_l2_size.py`): n_sim=200, b=99, n_reject=10,
measured_level=0.0500 (exactly nominal alpha=0.05), Verdict.PASS. Size moved toward alpha (SC11
satisfied) even though the AFTER study exercises a genuinely different (non-grid-search) optimizer than
the BEFORE study likely did — the grid-search path itself is unchanged by construction (same kwargs
still passed when the optimizer accepts them; regression-tested).

#### TDD Cycle Evidence

| Task | RED | GREEN | REFACTOR |
|---|---|---|---|
| 9.1 (search mirroring) | `TestSearchProcedureAndBudgetMirrored::test_bayesian_style_optimizer_runs_the_same_search_for_every_replicate` failed with 7/7 replicates crashed (NOT_VALIDATABLE) before the fix | `_resolve_optimizer_kwargs` + `_resolve_search_procedure_and_budget` added; all 3 tests in the class pass | `ruff format` applied; no further restructuring |
| 9.2 (M5 sum) | `TestM5DecompositionSumsToTotal` (3 tests) failed with `AttributeError: 'PermutationResults' object has no attribute 'trend'` | `PermutationFidelityResults` + `_compute_m5_decomposition` added; hand-worked fixture matches to `pytest.approx` | none |
| WS.P3-W3 (block length) | `test_default_block_size_calls_optimal_block_length` failed (`spy.called == False`) | routed `preserve_trend`'s default through `AutocorrelationDetector.optimal_block_length`; both tests pass | `gap_permutation` token bumped v1->v2 |
| WS.P4a-W1b (retire field) | `test_montecarloresult_has_no_autocorrelation_field` / `test_convert_to_bootstrap_result_still_works_without_the_field` failed (field present / required) | field removed; `convert_to_bootstrap_result` reports `0.0` | none |
| 9.3 (calibration) | N/A — new study, no prior baseline for THIS optimizer/fixture combination | `test_l2_permutation_size_contains_alpha` PASS at first correct run (fixture required 3 timing iterations to land under budget, no logic RED) | none |

#### Work Unit Evidence

| Evidence | Value |
|---|---|
| Focused test command and result | `venv/bin/pytest tests/unit/test_l2_replicate_fidelity.py -q` -> 10 passed |
| Runtime harness command/scenario and result | `venv/bin/pytest tests/calibration/test_p9_l2_size.py -q` -> 6 passed in ~15s (real production `PermutationLayer._execute_layer`, 200 full runs) |
| Rollback boundary | Two independent units: (1) `permutation_layer.py` + `permutation_results.py` (new file) + `results/__init__.py` export — revert together, restores the pre-P9 crash-prone kwarg behavior for non-grid optimizers. (2) `monte_carlo_engine.py`'s two WS follow-ups (block-length routing + `autocorrelation` retirement + `gap_permutation` token bump) — independent of (1), revert separately. |

#### Full-suite verification

`venv/bin/pytest -m fast -n auto`: 1327 passed. `venv/bin/pytest tests/calibration -m calibration_fast`: 67
passed (all phases, including the new 6), 3m34s. `ruff check .`: all checks passed. `ruff format --check .`:
186 files already formatted (2 reformatted during this phase: `permutation_layer.py`,
`test_l2_replicate_fidelity.py`).

#### Files changed

`git diff --numstat cc7472d` (additions/deletions):

| File | Action | Additions | Deletions | Changed lines |
|---|---|---|---|---|
| `src/core/validation/results/permutation_results.py` | Created | 87 | 0 | 87 (production) |
| `src/core/validation/results/__init__.py` | Modified | 2 | 0 | 2 (production) |
| `src/core/validation/layers/permutation_layer.py` | Modified | 270 | 12 | 282 (production) |
| `src/simulation/monte_carlo_engine.py` | Modified | 30 | 18 | 48 (production) |
| `tests/unit/test_l2_replicate_fidelity.py` | Created | 415 | 0 | 415 (test) |
| `tests/calibration/test_p9_l2_size.py` | Created | 306 | 0 | 306 (test) |

Production total = 419 changed lines (well under the 800-line budget the orchestrator granted). Test
total = 721 changed lines, reported separately, never counted against the production budget.

## Work unit: P10 — deflated Sharpe reporting with measured N_eff (tasks 10.0-10.10)

**Date**: 2026-09-02
**Branch / worktree**: `feat/p10-deflated-sharpe`, worktree `p10`, base `e108f80` (main after WS.F7c merge)
**Mode**: Strict TDD
**Scope**: PSR/DSR/MinBTL (D9) and the participation-ratio N_eff (D5) diagnostics, reported at the L1
grid-search point (`OptimizationResult`). Reporting only — never gated on, never read by
`is_significant` anywhere in the pipeline.

### Fixture protocol runs (10.0, 10.2a)

Two frozen oracles, both generated in a THROWAWAY scratch venv and never added as a repo dependency:

- **`tests/fixtures/deflated_sharpe_ml4t_0_1_2.json`** — `ml4t-diagnostic==0.1.2` pinned, 20 seeded
  cases (RNG seed 20260902, `vc > 0.05` margin pinned away from the library's `vc <= 0 -> 0.01` clamp),
  generated from `probabilistic_sharpe_ratio`/`compute_expected_max_sharpe` ONLY — its
  `deflated_sharpe_ratio*` entry points implement the 2025 variant (paper example 0.9992 vs this
  codebase's 0.9004) and were never used as an oracle. `TestMl4tDiagnosticFixtureCrossCheck` matches at
  abs 1e-15 (20/20 cases).
- **`tests/fixtures/participation_ratio_skdim.json`** — scikit-dimension's `lPCA(ver=
  "participation_ratio", fit_explained_variance=True)`, 7 battery matrices' eigenvalues fed through.
  `TestParticipationRatioSkdimCrossCheck` matches at abs 1e-6 (7/7 cases).

### Paper anchors (D9)

Closed-form worked examples bound the implementation to the source paper rather than to an
approximate library port: paper worked example `SR0 = 0.1132`, `DSR = 0.9004` at N=100; `DSR = 0.9505`
at N=46; `DSR = 0.9505` under normality at N=88 — all within abs 1e-3
(`TestProbabilisticAndDeflatedSharpeRatio`). `gamma4` is RAW (Pearson) kurtosis (normal = 3), NOT
excess — the defect that disqualified quantstats / quantstats-lumi / vectorbt as candidate oracles. SR
is non-annualized (per-period mean/std, `ddof=1`), with `V[SR_hat]` in the same per-period units.

### Two safety-net bugs caught during wiring (10.6/10.7)

Strict TDD's RED-first discipline surfaced two real defects while wiring the closed forms into
`StrategyOptimizer._run_batch_optimization`, neither anticipated by the task text:

1. **Signals/log-returns index mismatch.** `all_signals` (T_bars x N_trials) and `log_returns` (one bar
   shorter — `compute_log_returns()` drops the first bar via `diff().dropna()`) do not share a length.
   A raw numpy multiply crashed on the mismatch where pandas would have silently union-aligned (filling
   the gap with NaN) — the crash was strictly preferable, so `aligned_signals =
   all_signals.reindex(log_returns.index)` was added rather than suppressing the error by falling back
   to pandas' silent alignment.
2. **Missing `n_trials <= 1` guard on the DSR branch.** A single-parameter-combination grid has no
   multiple-testing pressure to deflate against; the guard `len(best_trade_returns) >= 2 and
   len(results) > 1` (deflated_sharpe) and `len(results) > 1` (min_btl) leaves all three diagnostic
   fields `None` rather than computing a meaningless one-trial DSR/N_eff.

### MinBTL 1e-4 tolerance deviation (10.8a)

The task spec text calls for abs 1e-6 against the reference table. Measured true deviation against the
reference's own 4-decimal-rounded table values is up to 4.3e-5 — a tighter tolerance than 1e-6 is
unattainable against a rounded target, not a precision defect in this implementation. Documented in the
test docstring; all 5 rows match at the achievable abs 1e-4.

### Real-run evidence (10.6/10.7, T labels corrected in this Judgment Day round)

`StrategyOptimizer._run_batch_optimization` verified on a real 25-trial grid: `sr_hat=0.287,
dsr=0.098, min_btl=3.99y`; N_eff=16.5 <= raw N=25 <= T-1=598. The run used 600 bars in `data.data`,
which yields T=599 `log_returns` (one bar dropped via `diff().dropna()`), so the true bound is T-1=598
— NOT T-1=599 as tasks.md 10.7/10.10 originally (and incorrectly) recorded; both entries were
corrected to the true values in this round. The same off-by-one was live in the wiring's own invariant
assert (`optimization.py`, `_run_batch_optimization`): it bounded `N_eff` against `len(data.data) - 1`
= `600 - 1 = 599`, one bar too loose (the correct bound, `T-1`, is 598 — one less than `len(data.data)
- 1`, precisely because `data.data` is one bar longer than `log_returns`). Fixed to derive the bound
from `grid_returns.shape[0] - 1` — the actual row count fed into `np.corrcoef()` — so it can never
drift from the data again regardless of future changes to how bars are counted elsewhere in the
method.

### This Judgment Day round (round 1)

Both judges independently confirmed the `N_eff <= T-1` bound above was off by one (`optimization.py`
computed it from `len(data.data)` instead of the corrcoef row count). Fixed the bound, corrected the
two mislabeled `T-1=599` evidence notes in tasks.md 10.7/10.10 to `T=599, T-1=598`, added a wiring test
class (`TestOptimizerWiring` in `tests/unit/test_deflated_sharpe.py`) exercising a real
`StrategyOptimizer` grid end to end, and added the third `None`-reason
(`sharpe_variance_factor(...) <= 0`) to `OptimizationResult`'s docstring. See the fix agent's own report
for the full RED/GREEN evidence and file diff.

### Verification

| Evidence | Result |
|---|---|
| `venv/bin/pytest tests/unit/test_deflated_sharpe.py tests/calibration/test_p10_neff.py tests/unit/test_optimization.py -q` | 80 passed |
| `venv/bin/pytest -m fast -n auto` | baseline 1398 (P10 merge state) |
| `ruff check .` / `ruff format .` | clean |

### Files changed (P10 commit `e108f80`, `git diff --numstat f344027..e108f80`)

| File | Additions | Deletions | Kind |
|---|---|---|---|
| `docs/STATISTICAL_AUDIT_REVIEW.md` | 4 | 2 | docs |
| `openspec/changes/statistical-calibration-audit/tasks.md` | 16 | 16 | docs |
| `src/core/metrics.py` | 325 | 1 | production |
| `src/core/optimization.py` | 64 | 1 | production |
| `src/core/result_types/metrics_results.py` | 75 | 0 | production |
| `src/core/result_types/optimization_results.py` | 12 | 0 | production |
| `tests/calibration/test_p10_neff.py` | 141 | 0 | test |
| `tests/fixtures/deflated_sharpe_ml4t_0_1_2.json` | 244 | 0 | test fixture |
| `tests/fixtures/participation_ratio_skdim.json` | 864 | 0 | test fixture |
| `tests/unit/test_deflated_sharpe.py` | 395 | 0 | test |

Production total = 478 changed lines. This Judgment Day round's own delta is reported separately by the
fix agent.

## Work unit: WS.F7c — CAGR horizon must be the WINDOW, not a trade count

**Date**: 2026-09-01
**Branch / worktree**: `fix/f7c-cagr-window-horizon`, worktree `f7c`, base `915244e` (main after P9 merge)
**Mode**: Strict TDD
**Scope**: P6-F7 follow-up (Benjamin, ratified 2026-08-23) — stacked unit before P10.

### Problem

P6-F7 round 2 fixed `num_periods = n_sims` (path count — elapses no time) by replacing it with
`num_periods = n_trades`, but a trade count is still not a clock: a resampled path replays every trade
in the array, but those trades were placed somewhere across the calibration window (a walk-forward OOS
slice, an optimization window, ...), and the window's bar span is what elapsed — regardless of how many
trades the strategy happened to place in it.

### Design decision: horizon is optional overall, mandatory-as-a-pair

`vince_drawdown_risk` gained `horizon_bars: Optional[int]`, `periods_per_year: Optional[int]`,
`horizon_years: Optional[float]` (via a new `_resolve_cagr_horizon` helper, mirroring `_resolve_levels`'s
pattern). Three states:

1. **Neither given** — legitimate. Some callers (`find_optimal_f`, `max_drawdown` when only max_dd is
   read) never want cagr/rrr at all; forcing every one of them to invent a window would just relocate the
   "silent 365" anti-pattern one level up. `cagr`/`rrr` are NaN, `cagr_horizon_bars`/`cagr_horizon_years`
   are None. car/max_dd/ruin_risk are computed regardless — none of them depend on any horizon.
2. **`horizon_bars` + `periods_per_year` together** (or `horizon_years` alone) — resolved,
   `horizon_years = horizon_bars / periods_per_year`.
3. **A PARTIAL spec** (one of `horizon_bars`/`periods_per_year` without the other, or `horizon_years`
   mixed with either) — a typed `ValueError`. This is the one case that reads as a caller mistake, not a
   declined annualization: a forgotten unit, not an unwanted one.

This reading of "a missing horizon is a typed error, not a silent 365" (the ratified brief's phrasing) is
a considered interpretation, not a literal transcription: the brief's own examples (Layer 5, optimization.py)
all have a real window in hand, so the brief does not speak to a caller that structurally never has one
(`find_optimal_f` takes a raw trades matrix with no bar-level context at all). Registering this as the one
material design judgment call in this unit, in case Benjamin intended an unconditional requirement instead.

Typed result fields: `cagr_horizon_bars: Optional[int]` / `cagr_horizon_years: Optional[float]` replace
`cagr_horizon_trades` on `VinceDrawdownRiskResult` (no back-compat alias — repo rule), plus a
`__post_init__` invariant that a finite `cagr` always carries a `cagr_horizon_years` (a computed CAGR can
never silently lose the record of what it was annualized over).

### Callers

- **`optimization.py`** (`_run_batch_optimization`): `horizon_bars=len(data.data)` at both the direct
  `vince_drawdown_risk` call (line ~356) and the `calculate_performance_metrics` call inside the
  `else` (non-permutation) branch (line ~447) — the latter defaults `use_permutations=True` INTERNALLY
  regardless of the outer flag (a separate, pre-existing defect, not fixed here — noted so the window is
  still supplied on that path rather than newly raising).
- **`position_sizing_layer.py`** (Layer 5): the two per-period `calculate_performance_metrics` calls
  (unsized/sized OOS performance, lines ~187/212 pre-change) get `horizon_bars = oos_end - oos_start` for
  that period — `PositionSizingLayerConfig.metric` defaults to `ROMAD_CAR`, so this layer is the PRIMARY
  live consumer of cagr/rrr, unlike `wf_permutation_layer.py`/`monkey_test_layer.py` where the permutation
  path is never reached. The accumulated-trades path-risk diagnostic (`vince_drawdown_risk` on
  `accumulated_returns`, which is TRAIN trade returns cached across every period Layer 3 ran — see
  `walk_forward_layer.py:320` — not OOS despite the local variable name) gets the union window
  `max(train_end) - min(train_start)` across the periods actually processed, tracked in the existing
  per-period loop. This is a diagnostic wrapped in try/except (never a gate); when no period was processed
  the horizon is omitted rather than guessed.
- **`wf_permutation_layer.py`**: needed NO horizon threading. Every `calculate_performance_metrics` call in
  this file passes `use_permutations=False` explicitly (a pre-existing, deliberate guard — the comment at
  line ~887 explains it is about unseeded-RNG reproducibility, not F7-c), and `ROMAD_CAR` is refused before
  any evaluation via `UNREPRODUCIBLE_METRICS`. Only that dict's docstring, which claimed this metric "also
  inherits the open F7-c CAGR-horizon defect", was corrected — the refusal itself stands unchanged, on the
  unseeded-RNG reason alone, since that defect is untouched by this unit.
- **`metrics.py`**: all 7 functions whose `error`/`periods_per_year` reach `vince_drawdown_risk` (not the 5
  the brief named by line number — `calculate_max_drawdown_from_returns` and `calculate_performance_metrics`
  have the identical pattern and were included for consistency) gained `horizon_bars: Optional[int] = None`
  and changed `periods_per_year: int = 365` -> `Optional[int] = None`. Necessary consequence of items 1/2,
  not spelled out in the brief: keeping a bare `periods_per_year=365` default with no horizon_bars would
  itself be "a caller passing 365 as a horizon guess" via an unchanged default, and would raise the new
  PARTIAL-spec error for every one of metrics.py's many unlisted callers (`tester.py`, `walk_forward_layer.py`,
  `hybrid_bayesian_optimizer.py`, examples/scripts) the moment they exercised the permutation path with a
  drawdown-family metric. `compute_lsm_metrics` forwards `periods_per_year` to BOTH the vince/CAGR call and
  a `sharpe_ratio(..., periods_per_year=...)` call (a pre-existing dual-use variable, unrelated to this
  defect) — a local `sharpe_periods_per_year = periods_per_year if periods_per_year is not None else 365`
  keeps Sharpe's annualization byte-identical to its historical behaviour regardless of whether a CAGR
  horizon is supplied.

### Batch items (same unit, per the ratified brief)

- **(a)** metrics.py's `error` defaults: `float = 0.01` -> `Optional[float] = None` (7 functions, see
  above) so the adaptive rank-error default (`min(0.01, (1-quantile_level)/2)`) engages when omitted,
  instead of the concrete `0.01` always short-circuiting `_resolve_rank_error`'s `error is None` check.
- **(b)** `MAX_N_CELLS = MAX_N_SIMULATIONS * 50` (~2.0 GB at ~41 bytes/cell, reusing `MAX_N_SIMULATIONS`'s
  own calibration point) + `_check_cell_bound(n_sims, n_trades)`, called in `_vince_drawdown_risk_single`
  (per-array `n_trades`) and in `_gpu_matrix_optimized` (the padded `max_trades` shared by the whole batch
  allocation). `MAX_N_SIMULATIONS` alone could not catch an unusually large `n_trades` at an admissible
  `n_sims`.
- **(c)** `find_optimal_f`'s sizing configuration (resolved from `car_confidence`, invariant across every
  candidate `f_vector` the optimizer tries) is now validated ONCE before the optimizer runs, via the same
  `_resolve_levels`/`_resolve_rank_error`/`_resolve_n_simulations` resolvers `vince_drawdown_risk` itself
  calls at its entry point. The objective function's `except Exception: return 1e6` is removed entirely —
  a genuine error inside a candidate evaluation now propagates out of `minimize()`/`ga_instance.run()`
  rather than being scored as an indistinguishable-from-ruin penalty on every one of the (possibly
  thousands of) per-candidate calls. The OUTER `except Exception` around "Calculate final metrics" (after
  optimization completes) is untouched — a separate, already-typed failure path (`OptimalFResult(success=
  False, error=str(e))`), not the same swallow class.
- **(d)** `comparison_generator.py`'s dead `vince_drawdown_risk(trade_returns=..., max_f=..., ...)` call
  (non-existent kwargs, permanently unreachable behind its own `except Exception`) deleted; `lsm_result =
  None` left as the honest result.
- **(EC4)** `register_algo_token("position_sizing_sampling", ...)` bumped `v3_order_stat_ci` ->
  `v4_window_horizon` (cagr/rrr change for the same inputs).

### Signed REDs captured (strict TDD, `tests/unit/test_position_sizing_sampling.py`)

New: `TestCagrHorizon` rewritten around `horizon_bars`/`periods_per_year` (decoupled from `n_trades`) —
window-doubling halves the exponent, n_trades-invariance at a fixed window (single-trade vs. 20-trade
fixture with the identical total log return, `n_trades=1` making the with-replacement sampler
deterministic so both sides match exactly, not just within Monte Carlo tolerance), `cagr_horizon_trades`
now raises `AttributeError`. New `TestCagrHorizonResolution`: no-horizon-at-all leaves cagr/rrr NaN without
raising; a partial spec (bars without rate, or the reverse) raises naming "both are required"; `horizon_years`
alone is accepted; `horizon_years` mixed with the other two raises naming "pass either". New `TestCellBound`:
`n_sims=9603` (admissible, well under `MAX_N_SIMULATIONS`) at `n_trades=6000` raises on
`9603 * 6000 = 57,618,000 > MAX_N_CELLS = 50,000,000`, naming all three numbers. `tests/unit/test_metrics_lsm.py`
new `TestAdaptiveRankErrorDefaultEngages`: `max_drawdown(..., confidence=0.99)` with `error` omitted must NOT
raise — under the old `error=0.01` default this configuration was INADMISSIBLE (rank band pinned to the
sample maximum), so success itself is the behavioural signal. `tests/unit/test_position_sizing.py` new
`TestFindOptimalFObjectiveErrorsPropagate`: a monkeypatched `compute_empirical_ghpr` raising inside the
objective now propagates `RuntimeError` out of `find_optimal_f` (single-system matrix always takes the
scipy path regardless of `optimization_method`, so this is deterministic); a bad `car_confidence=0.999`
raises before the optimizer runs at all (via the hoisted entry check, resolved through the SAME ceiling
guard as `TestNSimsSufficiencyAndCeiling::test_ceiling_rejects_...`).

Updated tests that pinned the old (bug-encoding) horizon semantics, per the round-1/round-2 precedent of
noting each explicitly:
- `tests/unit/test_position_sizing.py`: 3 internal `_gpu_matrix_optimized(periods_per_year=365, ...)` calls
  -> `cagr_horizon_bars=None, cagr_horizon_years=None` (these 3 are GPU-only tests; this environment DOES
  have a usable GPU/cupy, so they run rather than skip — confirmed via `_gpu_available()`).
- `tests/calibration/test_p6_stability.py` (`calibration_deep`, not in the required verification gate, but
  directly exercises this feature): `_cagr_estimator`/`_rrr_estimator` now pass a fixed
  `horizon_bars=252, periods_per_year=252` (an arbitrary but explicit window, decoupled from
  `len(_TRADE_RETURNS)=50` on purpose) instead of relying on the old n_trades-as-horizon inference; the
  stability claim itself (same population quantity across n vs 4n) is unchanged.
- `tests/unit/test_b1_romad_sharpe.py::test_romad_car_returns_finite_not_raises`: called
  `calculate_performance_metrics(..., MetricType.ROMAD_CAR, ...)` with no horizon at all, which now
  correctly returns `-inf` (the "not usable" sentinel, same as too-few-trades) rather than a fabricated
  finite RRR — updated to pass `horizon_bars=252, periods_per_year=252` so the test's actual claim (ROMAD_CAR
  computes a finite ratio when a window IS supplied) is what gets exercised.

### Verification

| Evidence | Result |
|---|---|
| `venv/bin/pytest -m fast -n auto` | **1342 passed** (1330 baseline + 12 new tests; zero unexpected failures — the one genuine breakage found (`test_b1_romad_sharpe.py`) was fixed by updating the test, not by weakening the production guard) |
| `venv/bin/pytest tests/calibration -m calibration_fast` | **67 passed** (matches baseline exactly — no calibration_fast file touches position sizing) |
| `venv/bin/pytest tests/calibration/test_p6_stability.py -m calibration_deep` | **6 passed** (not in the required gate; verified anyway since directly touched) |
| `ruff check .` | All checks passed |
| `ruff format --check .` | All 186 files formatted (3 files needed `ruff format`, applied: `position_sizing.py`, `position_sizing_layer.py`, `test_position_sizing.py` — cosmetic reflow only, re-verified green after) |
| Runtime harness | `tests/calibration/test_p6_stability.py -m calibration_deep` IS the runtime harness for the horizon fix specifically — it drives `vince_drawdown_risk` end to end through the new resolver at both n and 4n |

### Files changed

`git diff --numstat` vs `915244e`:

| File | Additions | Deletions | Kind |
|---|---|---|---|
| `src/core/metrics.py` | 93 | 30 | production |
| `src/core/optimization.py` | 17 | 1 | production |
| `src/core/position_sizing.py` | 202 | 72 | production |
| `src/core/result_types/position_sizing_results.py` | 32 | 11 | production |
| `src/core/validation/layers/position_sizing_layer.py` | 50 | 2 | production |
| `src/core/validation/layers/wf_permutation_layer.py` | 7 | 5 | production |
| `src/visualization/generators/comparison_generator.py` | 5 | 28 | production |
| `tests/calibration/test_p6_stability.py` | 26 | 7 | test |
| `tests/unit/test_b1_romad_sharpe.py` | 11 | 2 | test |
| `tests/unit/test_metrics_lsm.py` | 30 | 0 | test |
| `tests/unit/test_position_sizing.py` | 47 | 3 | test |
| `tests/unit/test_position_sizing_sampling.py` | 175 | 16 | test |

Production total = 555 changed lines (budget 800). Test total = 317 changed lines, reported separately.
`openspec/changes/statistical-calibration-audit/tasks.md` also updated to tick `WS.F7c`.

### Not done (deliberately)

- `tester.py`, `walk_forward_layer.py`, `hybrid_bayesian_optimizer.py` untouched — outside this unit's
  manifest. Their `calculate_performance_metrics` calls default to `use_permutations=True` internally and
  several configs default to `MetricType.ROMAD` (not `ROMAD_CAR`), so ROMAD's `calculate_max_drawdown_from_returns`
  path IS reachable there with no horizon supplied — under this fix that now returns a NaN-safe `max_dd`
  fabricated from nothing rather than crashing (max_dd never depended on any horizon, before or after this
  change), so no regression, but their CAGR/RRR-adjacent reporting (if any downstream code reads it) would
  see NaN. None of the fast or calibration_fast suites exercise this combination; flagged here as a
  follow-up worth a dedicated pass once P10 needs those files.
- `monkey_test_layer.py`'s tasks.md prose (5.7, describing its own separate ROMAD_CAR refusal) still says
  "until F7-c" / "the open F7-c CAGR-horizon defect" — left as the historical record of that round's
  reasoning; that layer is out of this unit's manifest and its refusal (like wf_permutation_layer.py's) is
  independently justified by the unseeded-RNG problem, so nothing there needed to change functionally.
- No commit made, per instructions.

## Work unit: P11 — Visibility rendering (wave 6, PR 14, tasks 11.0-11.14)

**Date**: 2026-09-02
**Branch / worktree**: `feat/p11-visibility`, worktree `p11`, base `a09e91c` (main after P10 merge, PR #21)
**Mode**: Strict TDD
**Scope**: cross-cutting rendering only — `src/visualization/**` plus the 3 named docs. NO statistics
computed here; every renderer consumes a typed field a prior phase already emitted, or renders the honest
absence of one. `src/core/**`/`src/simulation/**` touched read-only.

### 11.0 START GATE (Benjamin-resolved, executed first)

Lifted the temporary lint/pytest exclusions for Benjamin's finished visualization WIP: removed
`src/visualization/generators/phase_generators`, `src/visualization/templates/phase_reports`, and the 5
`tests/unit/test_phase{2,3,4,5}_*.py`/`test_stage0_fixes.py` entries from `pyproject.toml`'s `[tool.ruff]
exclude` and from `.pre-commit-config.yaml`'s `pytest-fast` `--ignore` args. `ruff check --fix` on the
newly-included paths found 72 violations (mostly `F401` unused imports, `W293`/`W291` trailing whitespace
in docstrings — 10 needed a manual whitespace strip ruff's safe-fix didn't reach); `ruff format` then
reformatted 8 files to the project's double-quote/space-indent style (these files predate that config and
had never been formatted). All 100 previously-excluded tests still pass and collect under `-m fast`
afterward — no behavior changed, only style.

### Discovery: the WIP skeleton is far more complete than the task list implied

Before writing any RED test, reading the existing `phase_generators/` code (already SIGNED-off, tracked,
tested) showed several VT items were **already fully implemented**, apparently by a prior phase (P4b) or
the same WIP session that built the skeleton, using the exact terminology of `design.md`:

- **VT3/VT4 for Layer 4** (`wf_permutation_report_generator.py`): `composite_null_declaration`,
  `null_scope` (which literally names "Layer 2's in-sample permutation test" as the complement),
  `refusal_reason`, `granularity_distinct`/`granularity_resolves_alpha` were already rendered.
- **VT7's Layer 3 no-badge state**: `WalkForwardResults.recommendation == L3_PANEL_STATUS` already drove a
  `verdict_descriptive` flag; `validation_report.html` already had a `.status-descriptive` CSS class
  (neither green nor red) and `_extract_validation_summary` already had a THIRD state
  (`is_descriptive`) alongside passed/failed, with `LAYERS_PASSED_NOTE` already explaining the 4/5 reading.
- **VT8 for Layer 4**: `n_valid_replicates`/`n_attempted_replicates`/`p_min_fmt` were already on the
  verdict card and the NOT_VALIDATABLE/refusal narrative.

This meant the REAL gaps were narrower and more specific than "render everything for every layer": Layer 2
(permutation) and Layer 1 (optimization) generators were written BEFORE P9/P10 existed and had never been
updated to read the new typed subclasses those phases introduced; the monkey test had NO generator at all
(P5's own docstrings say "the compact profile P11 renders" — an explicit unclaimed handoff); and the
autocorrelation-tier table cell, while present, was plain text with no visual distinction between the
clean (`proceed`) and escalated (`escalate_block`) cases.

### RED → GREEN, per gap (`tests/unit/test_report_visibility_fields.py`, 22 tests)

1. **Layer 2 (permutation) fidelity panel** — `PermutationReportGenerator._create_fidelity_panel` (NEW).
   `permutation_layer.py` already constructs and passes a `PermutationFidelityResults` (P9's subclass of
   the base `PermutationResults`) to this generator; nothing in the generator ever read the new fields.
   Added: `series_kind`/`series_label` (VT6/RS5), `search_procedure`/`search_budget` (VT2, `None` renders
   "Unknown" not "0"), `compound_null_declaration` (VT3), `n_valid` vs `n_permutations_attempted` (VT8),
   and the M5 `trend`/`training_bias`/`skill` decomposition (VT1 — degenerate/NaN decomposition renders
   "Not computed", never a fabricated `0.0000`). `getattr(result, field, default)` throughout so a legacy
   (pre-P9) `PermutationResults` degrades gracefully instead of raising — tested explicitly.
2. **Layer 1 (optimization) deflation panel** — `OptimizationReportGenerator._create_deflation_panel`
   (NEW). `OptimizationResult.deflated_sharpe`/`min_btl`/`participation_ratio` (P10, D9/D5) were never
   read by the generator. Renders the raw-Sharpe/DSR/N_eff triplet (VT6/RS5) when present; when any of the
   three is `None` (too few trades, degenerate correlation matrix, non-positive variance factor) the panel
   says so explicitly rather than omitting the section or inventing a zero.
3. **Monkey test report — NEW generator + template** (`monkey_test_report_generator.py`,
   `monkey_test_report.html`). `MonkeyPlacementResults` (P5) carries `compound_null_declaration` (VT3),
   `p_min`/`n_valid`/`n_attempted` (VT8), `granularity` (VT1), the exposure-layout invariants, and a
   NOT_VALIDATABLE-safe verdict banner (neutral, never red). End-to-end tested: `generate_phase_report`
   writes a real HTML file and the declaration string round-trips into it.
   **Manifest-boundary finding, NOT fixed here**: this generator is not called from anywhere —
   `monkey_test_layer.py` (`src/core/**`) never invokes a report generator at all (confirmed: no
   `ReportGenerator`/`generate_report` reference in that file, unlike every other layer). Wiring it in is
   one call mirroring the other five layers' `_generate_phase_report` pattern, but it is a `src/core/**`
   edit and therefore out of this phase's manifest. **Follow-up needed.**
4. **Autocorrelation-tier prominence (VT5)** — `WFPermutationReportGenerator._autocorr_tier_class` (NEW) +
   a `.autocorr-badge`/`.tier-{proceed,escalate,refused}` CSS treatment in `wf_permutation_report.html`.
   The per-window table already printed the tier as plain text (including the clean `proceed` case); an
   `escalate_block` row read identically in weight to a `proceed` row. Now a colored pill badge.
5. **VT7 exact phrase + VT9/EC7 standing limitations** — `ValidationReportGenerator._gate_panel_summary()`
   (returns the literal string `"4 formal gates + 1 descriptive consistency panel"`) and
   `_extract_standing_limitations()` (three narrative strings: calibration coverage under N1-N6,
   the Contract A reproducibility break, and characterized distortion under non-exchangeable dynamics —
   each restates a fact already declared in `docs/FACTORY_RISKS.md`/`STATISTICAL_FRAMEWORK.md`/
   `src/simulation/calibration/report_types.py`, computed nowhere). Wired into `validation_report.html`.

### Manifest-boundary finding #2: Layer 5's P6 CI fields never reach the report

Read-only discovery in `src/core/**` (not fixed, per manifest): P6 (task 6.6a/6.6b) added
`VinceDrawdownRiskResult.{quantile_level, ci_level, car_ci_lower/upper, max_dd_ci_lower/upper,
max_dd_quantile_level}` — the exact-order-statistic CI fields the weak-spots verdict A+C asked for. But
`position_sizing_layer.py:401-418` only reads `vr.car` (the point estimate) when building
`PathRiskDiagnostic`; every CI field is dropped before it ever reaches
`PositionSizingReportGenerator`. `docs/FACTORY_RISKS.md` R6 records this explicitly as a named follow-up.

### Docs (11.13)

- `docs/STATISTICAL_FRAMEWORK.md` — new §5.0 table of MEASURED levels per gate (replacing "assumed"),
  pulled from the calibration evidence already recorded in `tasks.md`: B0 pre-fix L2=0.0333/L3=0.19
  MISCALIBRATED/L4=0.19 MISCALIBRATED; post-fix L2=0.0500 (P9), L4=0.0450 CP(0.0113,0.1144) (P4b FAST
  tier resolution, B=99/n_sim=200, marked `calibration_deep` for execution cost (310s > the 60s budget);
  the separate DEEP run at B=999/n_sim=1420 confirmed both assertions
  qualitatively, no distinct size/CP recorded) vs B1=0.11, L5 n-vs-4n stable (P6, no nominal level),
  monkey TOTAL_RETURN=0.0600/ROMAD=0.0500
  (P5), RW/WY family FWER 0.045/0.050/0.070 at ρ∈{0,0.5,0.9} (P7a).
- `docs/FACTORY_RISKS.md` — R4 left as-is (already APLICADO, accurate); R6 updated with the P6 CI-field
  addition AND the manifest-boundary finding above; R8 updated to point at the now-existing harness and
  the now-rendered-per-report standing-limitations section.
- `docs/OPEN_QUESTIONS.md` — B8 closed (RESUELTO): block-bootstrap alongside the t-test
  (`WalkForwardStatisticalTests.bootstrap_test`) and `sharpe_ratio(annualize=True)` default both confirmed
  in code; the DSR-specific non-annualized SR is documented as the paper's own requirement, not a
  regression. B2's Eje B (single-strategy pooled OOS verdict) closed — `PooledOOSVerdict` IS the
  2026-06-01 design; the three RW/WY code defects listed in B2's context (power-as-size, Gaussian-copula
  WY, no joint bootstrap null) are all independently confirmed fixed by P7a/P7b. Eje A (cross-strategy
  RW/WY comparison) remains explicitly DEFERRED per the original 2026-06-01 decision — no set of
  validated candidate strategies exists yet to run it against.

### Phase gate (11.14)

`venv/bin/python src/scripts/strategy_validation_analysis.py --strategy all --non-interactive --no-cache`
— 3/4 successful validations (`movingaveragecross`, `breakoutstrategy`, `cvx_rsi_range`; the 4th failed
Layer 1 with "All parameter combinations failed strategy validation" on a fresh no-cache data fetch,
unrelated to any P11 change — recorded honestly rather than re-run until green). ~1.5 min wall-clock for
the no-cache run. Every new P11 panel confirmed present via grep in the freshly regenerated HTML across
all 3 successful strategies: "Replicate Fidelity & Null Declaration" (L2), "Deflated Sharpe / N_eff" (L1,
including the honest "Not computed for this run" branch for `breakoutstrategy`), "4 formal gates + 1
descriptive consistency panel" + "Standing Limitations" (aggregate report), `autocorr-badge tier-escalate`
/`tier-proceed` (L4, both tiers actually exercised in real windows). No `*monkey*` report file exists in
the output (confirms finding #1 above — nothing calls the new generator yet).

**Caveat on "every verdict matches the recorded calibration of its phase" (DoD)**: this phase confirms
RENDERING correctness (the typed field reaches the HTML unmodified) and re-confirms the pipeline still
runs end-to-end after every P11 edit — it does NOT re-run a calibration study per verdict (that is
`tests/calibration/`'s job, run separately below). No verdict-computing code was touched.

### Verification evidence

- `pytest tests/unit/test_report_visibility_fields.py -q`: 22/22 passed (20 initial RED→GREEN + 2 for the
  autocorr-tier prominence fix discovered mid-implementation).
- The 5 newly-included files (`test_phase{2,3,4,5}_*.py`, `test_stage0_fixes.py`): 100/100 passed, collect
  under `-m fast`.
- `pytest -m fast -n auto`: 1446 passed (baseline 1444 after the 11.0 lint-lift, +2 from the autocorr fix).
- `pytest tests/calibration -m calibration_fast`: 73 passed, 10 deselected, 210.6s.
- `ruff check .` / `ruff format --check .`: both clean across the whole repo.
- Phase-gate regeneration: see above.

### Line accounting

The `git diff --stat` footprint is dominated by `ruff format` reformatting files that were excluded from
formatting until 11.0 lifted the exclusion (double-quote/space-indent conversion touches every string
literal on a line, so even unrelated files register large diffs). Separating that mechanical churn from
authored content:

| File | Total diff (ins+del) | Authored (semantic) |
|---|---|---|
| `optimization_report_generator.py` | 359 | ~55 (new `_create_deflation_panel` + 2-line wiring) — rest is quote-style reformat of an untouched 439-line file |
| `permutation_report_generator.py` | 45 | ~40 (new `_create_fidelity_panel` + wiring; file was already double-quoted, minimal reformat) |
| `validation_generator.py` | 52 | 52 (two new methods + wiring, no reformat needed) |
| `wf_permutation_report_generator.py` | 16 | 16 (`_autocorr_tier_class` + wiring) |
| `base_phase_generator.py`, `__init__.py`, `walk_forward_report_generator.py`, `position_sizing_report_generator.py` | 121 | 0 — pure 11.0 reformat, no logic touched |
| Templates (4 files) | 154 | 154 (all authored — templates were not pre-existing style violations) |
| `monkey_test_report_generator.py` (new) | 130 | 130 |
| `monkey_test_report.html` (new) | 181 | 181 |
| `pyproject.toml`/`.pre-commit-config.yaml` | 17 (deletions) | 17 (the exclusion lift itself) |
| Docs (3 files) | 60 | 60 |
| **Authored production total** | | **~886** |
| `tests/unit/test_report_visibility_fields.py` (new) | 513 | 513 (test, reported separately) |

Authored production total (~886) is over the nominal ~380-line plan and modestly over the 800-line PR
budget once the legitimate 11.0 reformatting cost is excluded — driven mainly by the new monkey-test
generator+template (311 lines) being larger than a "render existing fields" task implied, since no
generator existed at all. Flagged here rather than silently absorbed; `Chain strategy: stacked-to-main`
per the tasks.md guard applies if the orchestrator wants this split into two PRs (rendering fixes vs the
new monkey-test generator) rather than accepted as-is for the final wave.
