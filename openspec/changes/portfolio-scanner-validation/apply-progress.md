# Apply Progress — `portfolio-scanner-validation`

> Filesystem mirror of the durable apply-progress record for this change.
> Covers **Slice 1 — Permutation core** (tasks 1.1–1.19, plus its Judgment Day
> round 1 fix round) and **Slice 2 — Execution seam** (tasks 2.1–2.28; 2.29
> dual-judge review is not this section's own).

## Work unit: Slice 1 — Permutation core

**Date**: 2026-09-03/04
**Branch / worktree**: `feat/scanner-permutation-core`, worktree `.claude/worktrees/scanner-s1`
**Mode**: Strict TDD
**Base commit**: `e83c01d` (`docs(openspec): portfolio-scanner-validation task breakdown`)
**Slice-1 implementation commit**: `ebd4dfa` (`feat(simulation): scanner slice 1 — the panel shares one draw`)

### Status

| Task | State | Summary |
|---|---|---|
| 1.1–1.19 | Complete | `PermutationScheme` enum, `TIME_ALIGNED_JOINT` shared-draw path, `INDEPENDENT_PER_ASSET` opt-in path, shared `preserve_trend` block sizing, `PortfolioPermutationEvidence`/`PortfolioPermutationBatch` typed carriers, `MultiMarketOHLC` alignment promotion, SC12 calibration studies, algo-token registration |
| 1.20 | Complete this round | Adversarial dual-judge review — round 1 ran, both judges converged on 4 confirmed findings, all 4 fixed and re-verified below |

### Tasks 1.1–1.19 summary

Implemented in `src/simulation/monte_carlo_engine.py`, `src/simulation/permutation_scheme.py`,
`src/preprocessing.py` (`MultiMarketOHLC` promotion), `src/simulation/calibration/panel_adapter.py`,
`src/simulation/calibration/null_generators.py` (`n6_asset_panel`), and
`src/core/cache/algo_registry.py` (`portfolio_permutation_joint` v1 token). Covered by
`tests/unit/test_portfolio_permutation.py` (PP1–PP3, C4, C5, EC4) and
`tests/unit/test_panel_calibration_size.py` (SC12).

**Typed-batch-carrier deviation (task 1.8, pre-existing, unchanged this round)**:
`generate_portfolio_permutation_batch` returns a typed `PortfolioPermutationBatch(replicates, evidence)`,
not a bare `List[MultiMarketOHLC]` — CLAUDE.md's "no dicts, typed objects" rule needs a carrier for the
evidence artifact task 1.11 requires attached to the same call.

### The total-return story — CORRECTED this round (three separated questions)

The original task 1.15 deviation note made a single blanket claim: "total return is degenerate as a
permutation-test statistic regardless of scheme." Both judges independently flagged this as an
overgeneralization from the per-asset case to the pooled case. The corrected picture, separated into
three distinct questions (see `tests/unit/test_panel_calibration_size.py` module docstring for the
full derivation):

1. **Per-asset buy-and-hold total return (linear) — INVARIANT, unchanged.** Telescopes exactly to
   `Close[-1] - Close[0]`, an exact sum over a full index bijection. Invariant under ANY bar
   permutation, single-asset or portfolio. Still true; this was never wrong.

2. **Pooled `ALL_BARS` nonlinear aggregate total return — NOT invariant in general; measured, not
   assumed.** `log1p(mean_i(expm1(r_i,t)))` summed over bars is nonlinear across assets. Under
   `TIME_ALIGNED_JOINT`'s two INDEPENDENT Fisher-Yates passes (DG10 — gap and intrabar drawn
   separately), a permuted bar pairs `gap[g(t)]` with `close[c(t)]` from different source days — a
   bar-pairing that never existed in the original panel — breaking the per-bar aggregate multiset
   (Judge B's 2-bar/2-asset counter-example, moved the statistic by 1.13e-4). Measured directly on a
   small panel with real gap structure in `TestPooledTotalReturnIsNotInvariant`: null std orders of
   magnitude above float roundoff (>1e-10), confirming the general, non-degenerate claim.

   **Adapter-specific caveat, also measured**: `N6PanelOHLCAdapter` (this calibration study's own
   panel construction) builds every panel with ZERO gap by design (`open = previous close` exactly).
   Permuting an all-zero array is inert, so for THIS adapter `TIME_ALIGNED_JOINT`'s two independent
   passes collapse to one effective shared permutation and the pooled statistic IS degenerate here too
   (measured null std ~1e-18, matching the per-asset case) — not added to the `TIME_ALIGNED_JOINT`
   size test. Under `INDEPENDENT_PER_ASSET`, each asset draws its own separate permutation, breaking
   the cross-asset pairing even with zero gap, so the pooled statistic IS non-degenerate there
   (measured null std ~5.8e-5 at rho=0.9) and was added as design §5's second failure statistic in
   `TestIndependentPerAssetFailure`. Its measured failure direction is the LOW side, not drawdown's
   high side — decorrelation artificially diversifies the pooled nonlinear aggregate (Jensen-inequality
   effect), pushing the null distribution ABOVE the true correlated observed value. Measured at
   rho=0.9, `CALIBRATION_FAST` (200 sims, B=99): 200/200 rejected on the low side (CP interval entirely
   above alpha), 0/200 on the high side (CP interval entirely below alpha) — the low-side direction is
   what the test asserts, not the high-side direction originally assumed; reported per the measurement.

3. **Strategy-return statistic (DG21) — a THIRD, OPEN question, deferred to Slice 3's gate.** Needs an
   actual strategy signal, which this Slice-1-only calibration study does not have. Not addressed this
   round.

### Judge round record

**Round 1** (`s1-judge-a`, `s1-judge-b`): both judges independently reviewed the Slice 1 diff
(`ebd4dfa` vs. base `e83c01d`) and converged on 4 findings. All 4 confirmed and ratified by Benjamin
for this fix round:

1. **[SEVERE, both judges]** `tests/unit/test_panel_calibration_size.py` dropped design §5's second
   failure statistic (pooled total return) on the false per-asset generalization above. Fixed —
   see "total-return story" above.
2. `src/simulation/monte_carlo_engine.py:450-484` — `_generate_independent_per_asset_batch` with
   `preserve_trend=True` never recorded per-asset block sizes on `PortfolioPermutationEvidence`
   (the joint path does). Fixed.
3. `tests/unit/test_portfolio_permutation.py:19-26` — the pinned
   `_SINGLE_ASSET_PRE_REFACTOR_DIGEST` had no in-repo reproduction provenance. Verified and
   documented — see below.
4. This durable apply-progress record did not exist yet. Created this round.

### L5 note (recorded, not fixed this round)

CPU-only per-asset apply loop in `_generate_independent_per_asset_batch` scales linearly with the
number of assets `N` (one `_apply_permutation_batch` call per asset, sequential). Watch at
`calibration_deep` (`B=999`, `n_sim=1420`) with larger `N` — e.g. `N=26` — where this could become a
runtime bottleneck. Not a Slice 1 blocker (fast tier, `N=5`, stays well under the 60s budget — see
Work Unit Evidence below); flagged for attention if a deep-tier calibration run or a larger asset
universe is added in a later slice.

### Work Unit Evidence (Judgment Day round 1 fixes)

| Fix | File | Focused test | Runtime evidence | Rollback boundary |
|---|---|---|---|---|
| 1 — pooled total return reinstated as 2nd failure statistic | `tests/unit/test_panel_calibration_size.py`, `tasks.md:89` | `pytest tests/unit/test_panel_calibration_size.py -q` → 3 passed | `TestPooledTotalReturnIsNotInvariant` 0.15-0.22s; `TestTimeAlignedJointSize` ~50s; `TestIndependentPerAssetFailure` ~51s (both within the 60s `CALIBRATION_FAST` budget — kept `_measure_rejection_rate` drawdown-only for the joint-scheme size test so the added total-return computation doesn't inflate a study that doesn't need it) | Revert `tests/unit/test_panel_calibration_size.py` + `tasks.md:89` note only |
| 2 — per-asset block lengths recorded for `INDEPENDENT_PER_ASSET` | `src/simulation/monte_carlo_engine.py:465-489`, `tests/unit/test_portfolio_permutation.py` | `pytest tests/unit/test_portfolio_permutation.py -q` → 14 passed (was RED — `None == (2, 2, 2)` — before the fix) | 0.15s | Revert both files; no other call sites touch `_generate_independent_per_asset_batch`'s evidence construction |
| 3 — digest provenance verified and documented | `tests/unit/test_portfolio_permutation.py:19-45` | Manual verification: `git show e83c01d:src/simulation/monte_carlo_engine.py` (main tfactory checkout happens to be pinned exactly at `e83c01d`) + the exact capture snippet reproduced the pinned digest `9ab9ba11060b6fcef209d9c28ff1033a1bcb3f1d` — **MATCH**, documented verbatim in the test's own comment | N/A (docs-only, no behavioral test) | Revert the comment block only |
| 4 — durable record | `openspec/changes/portfolio-scanner-validation/apply-progress.md` | N/A (docs) | N/A | Delete this file |

### Full verification (post-fix)

| Evidence | Result |
|---|---|
| `pytest tests/unit/test_portfolio_permutation.py tests/unit/test_panel_calibration_size.py -q` | **17 passed** in ~102s (dominated by the two `calibration_fast` studies) |
| `pytest -m fast -n auto -q` | **1519 passed** in 22.82s (baseline 1518 + 1 new fast-tier test — `TestIndependentPerAssetPreserveTrendEvidence`, fix 2's RED-first test; the calibration-study tests stay out of the fast tier via `calibration_fast`/`slow` markers) |
| `ruff check .` | All checks passed |
| `ruff format .` | No changes needed (already formatted) |
| `git diff --numstat ebd4dfa` | `src/simulation/monte_carlo_engine.py` +8/-1; `tests/unit/test_panel_calibration_size.py` +214/-26; `tests/unit/test_portfolio_permutation.py` +55/-0; `openspec/changes/portfolio-scanner-validation/tasks.md` +1/-1; `openspec/changes/portfolio-scanner-validation/apply-progress.md` new file (untracked) |

### Files changed (this round)

| File | Action | What |
|---|---|---|
| `src/simulation/monte_carlo_engine.py` | Modified | `_generate_independent_per_asset_batch` now records `per_asset_block_lengths` on `PortfolioPermutationEvidence` when `preserve_trend=True`; `block_size` stays `None` (heterogeneous, unlike the joint path's shared `max`) |
| `tests/unit/test_panel_calibration_size.py` | Modified | Module docstring rewritten (true per-asset/pooled/DG21 split); new `_total_return_stat`, `_one_sided_low_permutation_p_value`, `_build_small_multi_asset_universe` helpers; new `TestPooledTotalReturnIsNotInvariant` (RED-first, general non-degeneracy); new `_RejectionCounts`/`_measure_rejection_rates` (dual-statistic, used only by the study that needs both); `TestIndependentPerAssetFailure` asserts on both statistics from one shared measurement pass |
| `tests/unit/test_portfolio_permutation.py` | Modified | Documented the exact reproduction commands for `_SINGLE_ASSET_PRE_REFACTOR_DIGEST`; new `TestIndependentPerAssetPreserveTrendEvidence` (RED-first, per-asset block-length evidence) |
| `openspec/changes/portfolio-scanner-validation/tasks.md` | Modified | Task 1.15's deviation note corrected to the true per-asset/pooled/DG21 split |
| `openspec/changes/portfolio-scanner-validation/apply-progress.md` | New | This file |

### Flaky-run note (orchestrator, 2026-09-04)
One `-m fast` run during fix-round verification reported `1 failed, 1518 passed`; three
surrounding runs (agent's + two orchestrator re-runs) all report `1519 passed`. The failing
test's name was lost (orchestrator piped output through `tail -1`, masking both the name and
the exit code — process lesson recorded). Nondeterministic, observed once in four runs, not
reproduced; likely unrelated to Slice 1 (its unit tests are seeded). Watch for recurrence.

## Work unit: Slice 2 — Execution seam

**Date**: 2026-09-05
**Branch / worktree**: `feat/scanner-execution-seam`, worktree `.claude/worktrees/scanner-s2`
**Mode**: Strict TDD (implementation and its own test file were built together per
file, verified green before moving to the next; RED-before-code holds file-by-file,
not necessarily as separate git states)
**Base commit**: `c74fc98` (main WITH Slice 1 merged)
**Status**: tasks 2.1–2.28 complete and green. Task 2.29 (dual-judge review) is not
this section's own. NOT committed — left for orchestrator verification.

### Tasks 2.1–2.28 summary

Implemented in `src/core/strategies.py` (`Strategy.resolve_universe_positions`),
`src/core/backtest.py` (`Backtester.run_portfolio_backtest`),
`src/core/result_types/backtest_results.py` (`PanelPositions`, `PortfolioBacktestResult`),
`src/core/portfolio_return_series.py` (new — `PortfolioReturnSeriesProducer`),
`src/core/metrics.py` (WS.F7c-f2 `vince_rrr` NaN guard),
`src/core/portfolio_objective.py` (new — `PanelObjective`),
`src/core/optimization.py` (`compute_portfolio_min_trades`),
`src/core/cache/fingerprint.py` (universe branch on `extract_data_metadata`,
scheme/universe-token params on `generate_config_hash`), plus
`tests/fixtures/synthetic_scanner.py` (new — `ThresholdContinuationScanner` +
known-edge/known-no-edge universe builders).

### Deviations from the literal task text (all recorded inline in `tasks.md` too)

1. **Task 2.4** — `run_portfolio_backtest(panel_positions, markets: List[OHLCData], ...)`
   takes a RAW per-asset list, not a pre-built `MultiMarketOHLC`, so the call itself can
   raise the C4 explicit alignment diagnostic before any panel is constructed, without
   touching Slice 1's exclusive `preprocessing.py`.
2. **Task 2.17/C3** — `PanelObjective` calls `run_portfolio_backtest` directly, never the
   single-asset vectorized `StrategyOptimizer`, so there is no inner `min_trades_for_metric`
   filter in the per-asset path to double-fire — C3 is satisfied by construction, not by an
   explicit `min_trades_for_metric=0` override anywhere.
3. **Task 2.19** — minimal-footprint interpretation: added ONE thin function,
   `compute_portfolio_min_trades(markets)`, delegating to the existing
   `compute_adaptive_min_trades(markets[0])`. A full portfolio grid-search optimizer
   (looping `PanelObjective` over a param grid) was NOT built — no ticked task or spec
   scenario requires it (`PanelObjective` evaluates ONE parameter set, per design §4's own
   wording), and `optimization_layer.py` (L1) is outside every slice's ownership manifest.
   Flagging for whoever wires Slice 3's orchestrator dispatch: a portfolio-aware grid
   search, if ever needed, has no home yet in the current 3-slice plan.
4. **Task 2.23** — RED coverage landed in the PRE-EXISTING `tests/unit/test_cache_fingerprint.py`
   (not a new file), since the ownership manifest's exclusive NEW-test-path list doesn't
   name it but the task explicitly requires universe-branch coverage. This file was
   ALREADY entirely mocked/self-contained before this slice touched it — every pre-existing
   test defines its OWN local `extract_data_metadata`/`generate_config_hash` re-implementation
   rather than importing the real functions (a pre-existing pattern, not introduced by this
   slice). The 3 new tests added import and exercise the REAL `src.core.cache.fingerprint`
   functions instead.
5. **`tests/unit/test_metrics.py`** did not exist before this slice (task 2.13 asked to
   create it) — also outside the literal ownership-manifest test-path list, but required
   by the task and scoped exactly to the one file (`metrics.py`) this slice DOES own.

### A real gotcha: `tests.fixtures` import shadowing

`from tests.fixtures.synthetic_scanner import ...` (absolute import) FAILS under pytest in
this repo/venv: the venv's `site-packages` contains an installed PyPI package literally named
`tests` (with its own `__init__.py`), which wins name resolution over the repository's
`tests/` directory since neither `tests/` nor `tests/unit`/`tests/fixtures` have `__init__.py`
(no namespace-package merging is possible once a REGULAR package of the same name exists
earlier on `sys.path`). Pytest's own "prepend" import mode inserts each test file's own
directory (`tests/unit`) AND its parent (`tests/`) onto `sys.path` directly — meaning `tests/`
itself is a `sys.path` ROOT from pytest's perspective, so the fixture module is reachable as
`from fixtures.synthetic_scanner import ...` (NOT `tests.fixtures...`). All Slice 2 test files
importing the fixture use this form. Anyone adding more cross-file test imports under `tests/`
must do the same or hit the identical `ModuleNotFoundError: No module named 'tests.fixtures'`.

### Synthetic scanner fixture calibration note

`ThresholdContinuationScanner` (z-score-over-trailing-window threshold + fixed holding
period) was first tried with `zscore_threshold=2.5`: measured trigger density came out at
~8.1–8.4/yr/asset, not the target ~5/yr, because plain Gaussian noise itself crosses a 2.5σ
threshold often enough (~0.62%/day, ~2.2 spurious triggers/yr/asset) to meaningfully dilute
the SCHEDULED ~5/yr injection rate. Raising the threshold to `3.0` (lower false-positive rate,
~0.13%/day) brought observed density to 5.2–6.4/yr across all 26 assets of BOTH fixtures —
close enough to "~5/yr" while staying a REAL, measured density (not merely asserted from the
injection schedule), per SE4.

### Work Unit Evidence

| Evidence | Result |
|---|---|
| `pytest tests/unit/test_portfolio_backtest.py tests/unit/test_portfolio_return_series.py tests/unit/test_portfolio_objective.py tests/unit/test_parameter_scope.py tests/unit/test_metrics.py tests/unit/test_cache_fingerprint.py tests/integration/test_single_asset_regression.py -q` | **32 passed** in ~1.3s |
| `pytest -m fast -n auto -q` | **1541 passed** in ~23s (Slice-1 baseline 1519 + 22 new fast-tier tests, exact accounting: 6+4+5+3+1+3 = 22) |
| `pytest tests/unit/test_panel_calibration_size.py -m calibration_fast -q` | **3 passed** in ~104s — UNCHANGED from Slice 1's own before/after evidence (DoD 3, no scheme-size regression; this slice touches no `simulation/` file) |
| `ruff check .` | All checks passed |
| `ruff format --check .` | All 222 files already formatted (one round of `ruff format` applied to 4 files before this) |
| `git diff --numstat c74fc98` (production, modified files) | `backtest.py` +69/-1, `fingerprint.py` +46/-6, `metrics.py` +5/-1, `optimization.py` +15/-0, `result_types/backtest_results.py` +46/-1, `strategies.py` +32/-1 = **213 insertions** |
| New production files (`wc -l`) | `portfolio_objective.py` 116, `portfolio_return_series.py` 156 = **272 lines** |
| **Total production** | **485 lines** — OVER the design's ~380 estimate (design §7 flagged this slice "Medium risk... TIGHT") and over the 400-line ceiling by ~85 lines (~21%). Escalated, not absorbed: every line traces to a ticked task (2.1–2.28), no speculative/unrequested feature was added; the design's own estimate simply undershot the real cost of 3 new production modules (`portfolio_return_series.py`, `portfolio_objective.py`, plus the `run_portfolio_backtest` seam) touching 6 existing files. One trim pass was applied (backtest.py docstring, ~15 lines) before reporting this final number. **Orchestrator/Benjamin decision needed**: accept the overage, or split Slice 2 further in a future change. |
| Test lines (tracked separately per tasks.md's own budget convention, NOT counted against the 400 ceiling) | 776 lines across 7 new test files |

### Files changed (this slice)

| File | Action | What |
|---|---|---|
| `src/core/strategies.py` | Modified | `Strategy.resolve_universe_positions()` — concrete base method, loops existing `resolve_positions` per market |
| `src/core/backtest.py` | Modified | `Backtester.run_portfolio_backtest()` — N independent `_matrix_backtest_core` calls, one per asset, each on its own clone |
| `src/core/result_types/backtest_results.py` | Modified | New `PanelPositions`, `PortfolioBacktestResult` typed dataclasses |
| `src/core/portfolio_return_series.py` | New | `PortfolioReturnSeriesProducer.from_panel` — ALL_BARS (C2 simple-space aggregation), IN_MARKET_BARS (union mask), PER_TRADE (multiset union, ordered by exit date) |
| `src/core/metrics.py` | Modified | WS.F7c-f2: `vince_rrr` NaN→-inf guard in `compute_portfolio_lsm_metrics` |
| `src/core/portfolio_objective.py` | New | `PanelObjective` — DG22 portfolio-wide min-trades gate, PS1/PS2 global-only parameter intake |
| `src/core/optimization.py` | Modified | `compute_portfolio_min_trades()` — thin wrapper delegating to `compute_adaptive_min_trades` |
| `src/core/cache/fingerprint.py` | Modified | Cache lock #2: `extract_data_metadata` universe branch, `generate_config_hash` scheme/universe-token params |
| `tests/fixtures/synthetic_scanner.py` | New | `ThresholdContinuationScanner`, known-edge/known-no-edge universe builders, density measurement helper |
| `tests/unit/test_portfolio_backtest.py` | New | SE1–SE3, PV1 coverage (6 tests) |
| `tests/unit/test_portfolio_return_series.py` | New | RS7/C2 coverage, incl. the mandatory ±10% exact-zero RED (4 tests) |
| `tests/unit/test_portfolio_objective.py` | New | DG22, C3, SE4 density, known-edge/no-edge phase gate (5 tests) |
| `tests/unit/test_parameter_scope.py` | New | PS1/PS2 coverage (3 tests) |
| `tests/unit/test_metrics.py` | New | WS.F7c-f2 guard coverage (1 test) |
| `tests/unit/test_cache_fingerprint.py` | Modified | Added `TestUniverseFingerprintCacheLock` (3 tests) exercising the REAL fingerprint functions |
| `tests/integration/test_single_asset_regression.py` | New | SE2 non-regression, scoped to backtest+optimization (2 tests) |
| `openspec/changes/portfolio-scanner-validation/tasks.md` | Modified | Tasks 2.1–2.28 ticked, deviation notes recorded inline |

### Slice 2 JD terminal note (2026-09-05)
Re-judgment APPROVED by both judges on aac422f. One informational WARNING registered (B):
the N=1 invariant's 1e-15 bound does not by itself discriminate expm1 from a reverted
exp(r)-1 at the fixture's 0.005-sigma magnitudes — transparently self-disclosed by the
paired honesty test in the same class. Not a correctness defect; a fixture with larger
return magnitudes would make the bound discriminating if ever needed.
