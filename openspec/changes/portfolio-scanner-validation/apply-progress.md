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

## Work unit: Slice 3a — Judgment Day round 1 fix round

**Date**: 2026-09-05
**Branch / worktree**: `feat/scanner-pipeline`, worktree `.claude/worktrees/scanner-s3`
**Mode**: Strict TDD (RED-before-code per confirmed finding)
**Base commit**: `d4f3f89` (`feat(validation): scanner slice 3a — the panel pipeline, verdict
measured before shipped`) — the Slice 3 apply pass this round fixes. NOT committed — left
for orchestrator verification.

### What Slice 3a shipped (before this round)

Panel dispatch for Layers 3–5 plus the orchestrator (`walk_forward_layer.py`,
`wf_permutation_layer.py`, `position_sizing_layer.py`, `panel_windows.py`,
`execution_context.py`, `orchestrator.py`). Tasks 3.1–3.23 and 3.30 complete; 3.24–3.29
(report rendering + docs) not started, escalated as a budget overage in the STATUS note
above this section. The 5 declared deviations from that apply pass, unchanged by this
round except where noted: task 3.5 (uniform, not per-asset, warm-up; purge formula not
wired into window admission), task 3.8 (boundary-bar Contract-A carry not ported to the
panel branch — **this round's Block 2 CONTAINS its symptom, see below**), tasks 3.10/3.15
(implementation correct, dedicated regression test not written), task 3.19 (block-bootstrap
of max-DD/TUW on the pooled stream, not `vince_drawdown_risk`'s per-trade Vince search),
task 3.23 (no panel Layer 1 — no portfolio grid-search optimizer exists).

### Judge round record

**Round 1** (`s3a-judge-a`, `s3a-judge-b`): converged on three blocks of confirmed findings,
all ratified by Benjamin for this fix round.

1. **[CRITICAL, both judges] Panel verdict guards missing.** `_panel_pooled_verdict`
   (`wf_permutation_layer.py`) ported neither the single-asset replicate-attrition floor
   nor the granularity guard (`p_min > alpha`) — a panel run with heavy replicate attrition
   or too few permutations could report a confident-looking PASS/FAIL instead of
   NOT_VALIDATABLE.
2. **Transition-bar artifact, uncontained and undeclared.** Contract A's D1 execution
   shift forces bar 0 of every per-window backtest to be flat; the panel path (unlike the
   single-asset layer's boundary-carry shift) left this deterministic zero baked into every
   window's cached series, observed and null alike, with no declaration on the typed
   results.
3. **L5 honesty and wiring gaps (batch of 8).** `car_95`/CI fields duplicated across
   semantically distinct quantile levels; the empty-stream and degenerate-cohort-width
   branches fabricated point estimates and zero-width CIs instead of refusing; the
   `compute_path_risk_diagnostic` config flag was ignored on the panel path; the DG22
   admission gate raised a bare `RuntimeError`; the orchestrator's `_resolve_layer_status`
   had no case for either panel result type (both fell through to the "FAIL" default); the
   PP4 digest test only checked non-`None`, never distinctness or the sharing the digest
   structure is supposed to prove; `apply-progress.md` had no Slice 3a section.

### Block 1 — panel verdict guards

Ported `MAX_INVALID_REPLICATE_FRACTION` (as `PANEL_MAX_INVALID_REPLICATE_FRACTION = 0.5`,
same value/semantics) and the `p_min > alpha` granularity guard from the single-asset
`_pooled_verdict` into `_panel_pooled_verdict`, applied to the POOLED `null_totals` series
the verdict is computed from. `PortfolioPooledVerdict` gained a typed `refusal_reason:
Optional[PooledRefusalReason]`, reusing the single-asset enum. The panel null loop's
`except Exception: continue` now increments a per-window `window_failed` counter and prints
it (previously silently swallowed beyond a `warnings.warn`).

### Block 2 — transition-bar containment

D1 forces bar 0 of any array reaching the backtest engine to be flat. Combined with
`OHLCData.compute_log_returns()` needing a prior price to diff against, slicing a window's
market data at exactly `oos_start` ALSO silently drops that bar's own return before D1 even
runs — a double loss, not a single one. Contained (not the full Contract-A carry port,
which is deferred to Slice 3b — task 3.33, registered this round) by prepending one extra
REAL, unpermuted bar (`oos_start - 1`) as a diff anchor — identical in spirit to the
existing warm-up bars — at both call sites (`walk_forward_layer.py::_score_panel_window`
for the observed side, `wf_permutation_layer.py`'s panel null loop for the null side), then
dropping the resulting D1-forced-flat bar (now genuinely the window's own `oos_start`
transition) from the pooled AND every per-asset series before caching. Falls back to the
un-extended, un-trimmed behavior when there is no prior bar to borrow (the true series
origin), mirroring the single-asset no-carry fallback. `PanelOOSWindowArtifact.has_boundary_carry`
(previously dead code — task 3.5/3.6) is now wired into the L3 panel loop as a live
per-window uniformity assertion, exercised on every run (always holds today since warm-up
is config-driven, not per-asset — task 3.3's deviation). All three panel result objects
(`PortfolioConsistencyPanelResult`, `PortfolioPooledVerdict`, `PortfolioPositionSizingResult`)
now carry `transition_bar_excluded: bool = True` and a shared
`transition_bar_exclusion_reason` (the new `panel_windows.TRANSITION_BAR_EXCLUSION_REASON`
constant) so the omission cannot be mistaken for scoring. Task 3.33 registered in tasks.md
under a new "Slice 3b" heading for the full carry port.

**Re-measured end-to-end p-values** (containment changes the pooled series by one bar per
window): known-edge fixture PASS, p≈0.0385 (was p≈0.032 pre-fix); known-no-edge fixture
FAIL, p≈0.6154 (was p≈0.61 pre-fix, unchanged to 4 significant figures). Both directions
hold — reported honestly, not tuned.

### Block 3 — L5 honesty + wiring batch

1. **CI fields.** `car_95`/`car_ci_lower/upper` now use `config.car_confidence` (not a
   hardcoded 95th percentile) and `MAX_DD_QUANTILE_LEVEL`/`car_confidence` each get their
   own `quantile_order_statistic_ci(max_dds, level, PANEL_CI_LEVEL)` call on the SAME
   simulated max-dd distribution — `PANEL_CI_LEVEL = 0.95` mirrors `vince_drawdown_risk`'s
   own `confidence` default, which is what the single-asset call implicitly uses for
   `ci_level` since it never passes that argument explicitly.
2. **Empty pooled stream.** The 4 CI fields (the ones that are actually `Optional` on
   `PathRiskDiagnostic`) are now `None` with a recorded reason, never `0.0`. The
   non-Optional point-estimate fields (`realized_max_dd`, `car_95`, `path_risk_percentile`,
   `tuw_*`) keep their pre-existing degenerate defaults — out of scope for this round, since
   making them `Optional` too would be a larger dataclass-contract change than the confirmed
   finding asked for.
3. **Degenerate cohort width.** `_block_bootstrap_paths` clamps `block_size` to the stream
   length, leaving exactly one valid starting position when `cohort_width >=
   len(pooled_bar_returns)` — every simulated path would then be IDENTICAL (zero variance).
   `PortfolioPositionSizingResult.diagnostic` is now `Optional[PathRiskDiagnostic]` (was
   required); this branch (and the config-flag-off branch below) now returns `diagnostic=None`
   with a `diagnostic_refusal_reason` instead of a fabricated zero-width CI.
4. **`compute_path_risk_diagnostic` flag.** Now gates the panel path's diagnostic
   computation exactly like the single-asset gate (`position_sizing_layer.py:614` after
   this round's edits, `:547` in the pre-fix file the delegate prompt cited) — previously
   ignored entirely on the panel branch.
5. **DG22 typed exception.** New `PanelAdmissionRefusedError(RuntimeError)` in
   `walk_forward_layer.py`, consistent with `CausalityViolationError`'s style in the same
   module, replacing the bare `RuntimeError` the admission gate used to raise.
6. **Orchestrator `_resolve_layer_status`.** Now recognizes `PortfolioPooledResult`
   (reads `.verdict.verdict.value` directly — PASS/FAIL/NOT_VALIDATABLE) and
   `PortfolioPositionSizingResult` (`NOT_VALIDATABLE` when `diagnostic is None` — a refusal
   is not a FAIL — else `DESCRIPTIVE_LAYER_STATUS`, matching Layer 3's own no-verdict
   convention, since panel Layer 5 has no PASS/FAIL criterion). Neither previously matched
   any branch and both fell through to the hardcoded `"FAIL"` default.
7. **PP4 digest test.** `test_shared_index_digest_recorded_per_window` now additionally
   asserts every window's recorded digest is DISTINCT from every other window's (proves
   each window drew its own permutation rather than recycling one draw), and the test/tasks.md
   3.13 wording now states explicitly that the one-digest-per-window STRUCTURE (not a raw
   per-asset comparison) is what proves cross-asset sharing, per
   `PortfolioPermutationEvidence.shared_index_digest`'s own docstring.
8. **This section.**

### Work Unit Evidence (Judgment Day round 1 fixes)

| Block | File(s) | Focused test (RED before fix, green after) | Runtime evidence | Rollback boundary |
|---|---|---|---|---|
| 1 — panel verdict guards | `wf_permutation_layer.py` | `TestPanelVerdictGuards` (2 tests, `test_wf_permutation_layer.py`) | 20.37s combined suite (below) | Revert `_panel_pooled_verdict`, `PortfolioPooledVerdict.refusal_reason`, `PANEL_MAX_INVALID_REPLICATE_FRACTION`, and the two new tests |
| 2 — transition-bar containment | `walk_forward_layer.py`, `wf_permutation_layer.py`, `position_sizing_layer.py`, `panel_windows.py` | `TestTransitionBarContainment` (3, `test_wf_permutation_layer.py`), `TestPanelTransitionBarContainment` (2, `test_position_sizing_layer.py`) | same combined suite; end-to-end p-values re-measured above | Revert `_score_panel_window`'s market-slice extension, the panel null loop's `prior_bars`/`scored_markets`, the 3 typed `transition_bar_excluded` fields, `TRANSITION_BAR_EXCLUSION_REASON`, and the 5 new tests |
| 3.1-3.4 — L5 CI/refusal honesty | `position_sizing_layer.py` | `TestPanelPathRiskCIFields` (5, `test_position_sizing_layer.py`) | same combined suite | Revert the panel diagnostic branch (empty/degenerate/flag-off/normal), `PortfolioPositionSizingResult.diagnostic` back to non-Optional, `PANEL_CI_LEVEL`, and the 5 new tests |
| 3.5 — DG22 typed exception | `walk_forward_layer.py` | `TestDG22TypedAdmissionRefusal` (1, `test_wf_permutation_layer.py`) | same combined suite | Revert `PanelAdmissionRefusedError` and its one raise site |
| 3.6 — orchestrator status | `orchestrator.py` | `TestResolveLayerStatusPanelResults` (4, `test_orchestrator.py`) | same combined suite | Revert the two `isinstance` branches and their imports |
| 3.7 — PP4 digest test | `test_wf_permutation_layer.py`, `tasks.md:161` | included in the 10-test file total below | N/A (test-only) | Revert the digest test body and the 3.13 tick wording |
| 3.8 — apply-progress record | `apply-progress.md` | N/A (docs) | N/A | Delete this section |

### Full verification (post-fix)

| Evidence | Result |
|---|---|
| `pytest tests/unit/test_wf_permutation_layer.py tests/unit/test_position_sizing_layer.py tests/unit/test_walk_forward* tests/unit/test_orchestrator.py tests/unit/test_panel_windows.py tests/integration/test_portfolio_pipeline.py -q` | **89 passed** in 20.37s |
| `pytest -m fast -n auto -q` | **1583 passed** in 16.36s (baseline 1566 + 17 new fast-tier tests: 6 in `test_wf_permutation_layer.py`, 7 in `test_position_sizing_layer.py`, 4 in `test_orchestrator.py`) |
| `pytest tests/calibration -m calibration_fast -q` | **73 passed, 10 deselected** in 209.67s — unchanged, this round touches no `simulation/` file |
| `pytest tests/integration/test_single_asset_regression.py -q` | **2 passed** — non-regression re-confirmed, single-asset path untouched |
| `ruff check .` | All checks passed |
| `ruff format .` | 228 files already formatted, no changes |
| `git diff --numstat d4f3f89` | `tasks.md` +21/-2, `position_sizing_layer.py` +93/-26, `walk_forward_layer.py` +66/-4, `wf_permutation_layer.py` +99/-7, `orchestrator.py` +26/-3, `panel_windows.py` +18/-0, `test_orchestrator.py` +76/-2, `test_position_sizing_layer.py` +105/-0 (new file, all additions), `test_wf_permutation_layer.py` +128/-2 |

### Files changed (this round)

| File | Action | What |
|---|---|---|
| `src/core/validation/layers/wf_permutation_layer.py` | Modified | Block 1 guards + `refusal_reason`; Block 2 transition-bar extension/drop in the panel null loop + `transition_bar_excluded` fields; per-window failure counting |
| `src/core/validation/layers/walk_forward_layer.py` | Modified | Block 2 transition-bar extension/drop in `_score_panel_window` + `PanelOOSWindowArtifact.has_boundary_carry` wiring + result fields; Block 3.5 `PanelAdmissionRefusedError` |
| `src/core/validation/layers/position_sizing_layer.py` | Modified | Block 3.1-3.4 CI/refusal honesty, `PANEL_CI_LEVEL`, `Optional[PathRiskDiagnostic]`, `diagnostic_refusal_reason`; Block 2 declared fields |
| `src/core/validation/orchestrator.py` | Modified | Block 3.6 `_resolve_layer_status` panel-result branches |
| `src/core/validation/panel_windows.py` | Modified | `TRANSITION_BAR_EXCLUSION_REASON` shared constant |
| `tests/unit/test_wf_permutation_layer.py` | Modified | `TestPanelVerdictGuards`, `TestTransitionBarContainment`, `TestDG22TypedAdmissionRefusal`; PP4 digest test strengthened |
| `tests/unit/test_position_sizing_layer.py` | Modified | `TestPanelPathRiskCIFields`, `TestPanelTransitionBarContainment` |
| `tests/unit/test_orchestrator.py` | Modified | `TestResolveLayerStatusPanelResults` |
| `openspec/changes/portfolio-scanner-validation/tasks.md` | Modified | Task 3.8 update note, task 3.13 tick wording, new "Slice 3b" heading + task 3.33 |
| `openspec/changes/portfolio-scanner-validation/apply-progress.md` | Modified | This section |

### Follow-ups (registered, not fixed this round)

- Task 3.33 (Slice 3b): the full Contract-A boundary-carry port to the panel branch, per-asset,
  across N assets — this round contained the symptom (a deterministic zero bar), it did not
  recover the real return the single-asset layer's carry shift would.
- Tasks 3.3/3.5's per-asset warm-up/purge-formula wiring: still not connected to window
  admission (unchanged from Slice 3's own apply pass, out of scope for this fix round).
- The non-Optional `PathRiskDiagnostic` point-estimate fields in the empty-stream branch
  (`realized_max_dd=0.0`, `path_risk_percentile=0.5`, `tuw_*=0.0`) keep their pre-existing
  fabricated defaults — only the 4 Optional CI fields were brought into scope by the
  confirmed finding.

## Work unit: Slice 3b — Reports, docs, and the Contract-A carry port (tasks 3.24-3.31, 3.33)

Branch `feat/scanner-reports`, base `6dead37` (Slices 1, 2, 3a merged). Two apply agents died on session
limits mid-run; the orchestrator checkpointed the first agent's green work as a WIP commit (`90c1aeb`)
before relaunching, then finished verification, lint, measurement and this record itself.

### Part 1 — Portfolio report (VT11-VT13, ratified C)
- NEW `src/visualization/generators/portfolio_validation_generator.py` + `templates/portfolio_validation_report.html`
  + `tests/unit/test_portfolio_report_generator.py`. The renderer consumes typed fields only (the P11 rule).
- Rendered: permutation scheme with a plain-language rationale and assumptions; the INDEPENDENT_PER_ASSET
  justification verbatim with its caveat when opted in; universe symbols + as-of date; the mandatory survivorship
  caveat (R2) on PASS and FAIL reports; transaction-cost sensitivity; composite-null caveat; series labels;
  the pooled verdict (one p-value, valid/attempted counts, refusal reasons verbatim); L3 per ratified A3 (count +
  bootstrap range, no p-value); L5 CIs at their distinct quantile levels or the refusal reason.
- Attribution per ratified C: `effective_asset_count` (1/HHI) and `top3_share` are computed IN THE LAYER
  (`walk_forward_layer.py::_concentration_stats`) and carried on `PortfolioConsistencyPanelResult`; the
  generator only formats them.

### Part 2 — Docs
- `docs/STATISTICAL_FRAMEWORK.md`: portfolio-null section (TIME_ALIGNED_JOINT group invariance, SC12 measured
  evidence incl. the LOW-side pooled-total-return finding) and the explicit supersession of an earlier note.
- `docs/FACTORY_RISKS.md`: R10 closed (the portfolio path exists), R5 substantially mitigated, R2 unchanged but
  caveated in every report.

### Part 3 — Contract-A boundary carry (task 3.33)
- The position decided at each window's last training/warm-up bar (`oos_start - 1`) now carries into the
  window's `oos_start` bar, which scores a REAL return instead of the D1-forced flat bar. Applied identically
  to observed scoring (L3), null replicates (L4 — each replicate carries its own last-training position on the
  permuted panel, DG4 symmetry preserved) and L5's pooled stream; Slice 3a's containment is superseded.
- Typed declaration kept honest: `transition_bar_excluded=False` with a carry-active reason; no bar is excluded
  from the observed, null, or pooled streams. `has_boundary_carry` uniformity assertion still live.
- End-to-end re-measured by the orchestrator through the real orchestrator path, not tuned: known-edge PASS
  p=0.0385, known-no-edge FAIL p=0.6154. With `n_permutations=25` the attainable grid is k/26, so both
  exceedance counts are unchanged versus the containment era.

### Verification (orchestrator, exit codes preserved)
focused 54 passed (incl. the SE2 single-asset regression, byte-unchanged) · `-m fast -n auto` 1606 passed
(1587 at the 3a merge) · `ruff check` + `ruff format --check` clean after a mechanical import-order/format
pass on files the second agent had not yet linted.

### Open follow-ups (registered, not fixed)
Disconnected config fields (`per_asset_lookback`, `embargo_bars`, `PanelWindowPlanner.purge_bars`); no
portfolio grid-search optimizer / panel Layer 1; CPU-only per-asset permutation apply loop at deep tier.

### Judgment Day round 1 (dual-judge, fix round)

Two judges (`s3b-judge-a`, `s3b-judge-b`) reviewed the branch. Both flagged that `BOUNDARY_CARRY_PORTED_REASON`
and related docs/comments overclaimed the carry mirrors the single-asset `carry_boundary` mechanic "exactly,
including on the null side" — implying the panel path also delivers the single-asset layer's DG5 property
(the permutation basis sitting on the last training bar, so the transition bar is itself permuted and scored).
Judge A additionally derived that the panel null loop's permutation basis actually sits at `oos_start`, not
`oos_start - 1`, meaning the carried transition bar is never part of the resampled null. Judge B's derivation
of what that implies for verdict validity was wrong on that specific point (it does not compromise validity or
size, since the carried contribution is an identical additive constant on the observed total and every null
total and cannot move a rank-based pooled p-value).

The orchestrator adjudicated the disagreement empirically: ran `generate_portfolio_permutation_batch` across 6
seeds and confirmed bar 0 of every replicate is a fixed real anchor identical to the observed `oos_start` bar
(only bar 1 onward varies per seed) — judge A right on the mechanism, judge B's derivation of a validity/size
defect from it was wrong. Benjamin's ratified choice: document the carry's true scope honestly (real on both
observed and null sides, benefits Layer 3's descriptive statistics and Layer 5's pooled stream, verdict-inert
for Layer 4, no single-asset DG5 parity) rather than move the panel permutation basis to `oos_start - 1` this
round — true DG5 parity is registered as task 3.34 in `tasks.md`, not implemented here.

What this round changed: `docs/STATISTICAL_FRAMEWORK.md` §6.3 rewritten to describe the shipped carry and its
verified scope with the re-measured p-values; `panel_windows.BOUNDARY_CARRY_PORTED_REASON` and the
`wf_permutation_layer.py` module docstring's DG5 bullet and `OOSWindowArtifact.has_boundary_carry` docstring
scoped to the single-asset path with an explicit panel-path narrowing note;
`TestBoundaryCarryPort::test_null_replicate_transition_bar_matches_observed_across_seeds` added (pins the
verified scope: transition bar identical across 3 seeds, a later bar differs); `tasks.md`'s Slice 3b heading
and preamble corrected from "registered, NOT started" to "3.33 SHIPPED", with task 3.34 registered for DG5
parity. Separately, `_concentration_stats`' undefined-domain branch (`total <= 0.0`) was returning `(0.0, 0.0)`
outside its documented `[1, len(symbols)]`/`[0, 1]` range; `effective_asset_count`/`top3_share` on
`PortfolioConsistencyPanelResult` are now `Optional[float]` (`None` when undefined), the template renders an
explicit "N/A — attribution undefined" instead of "0.0 of N", and new REDs cover both the unit-level branch
(`tests/unit/test_portfolio_concentration_stats.py`) and the rendered HTML
(`tests/unit/test_portfolio_report_generator.py::TestPortfolioReportAttributionUndefinedDomain`).

Verification: focused suite (37 tests, incl. the new REDs) green · `-m fast -n auto` 1611 passed (1606 + 5 new
tests) · `ruff check` and `ruff format --check` clean.
