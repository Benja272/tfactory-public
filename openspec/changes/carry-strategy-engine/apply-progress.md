# Apply progress: carry-strategy-engine (slice 1)

Mode: Strict TDD (RED seen failing, then GREEN, then REFACTOR). Branch `feat/carry-strategy-engine`, single PR.

## Work units

| Unit | Status | Commit |
|---|---|---|
| C1 foundation + HAC | done | a913dab feat(simulation): add Newey-West and fixed-b HAC inference |
| C2 window | done | 434d1ff feat(core): add carry data window and leak admission guard |
| C3 series | done | 57745c1 feat(core): add typed carry series, fee schedules and spread provenance |
| C4 aggregation | done | 13fe959 feat(core): aggregate carry markets to window-days with explicit coverage |
| C5 ledger | done | 7011373 feat(core): add vectorised carry pair ledger with fees, spread and carry-forward |
| C6 hedge cost | done | ab565c4 feat(core): add side-dependent hedge cost model |
| C7 bridge | done | 6f01ae0 feat(core): bridge carry ledger to ReturnSeries with explicit valid mask |
| C8 chunk planner (unit E) | done (deferral reversed 2026-11-23) | 15bef91 feat(core): add overlapping chunk planner with a transport port |
| C9 calibration | done | c54216f test(simulation): add fixed-b HAC size calibration |

## Checkpoint after C5 and deferral

After C5 the measured production total was 615 lines (git diff --numstat, blanks and docstrings counted), above the
~560 threshold. Per the deferral order, unit E (`chunking.py`, `test_carry_chunking.py`, spec chunked-fetch-planning)
is deferred to the slice-4 fetcher change. `hedge_cost.py` was kept. Final production total: 697 lines (<= 800).
Adding E (~70-80 lines) would have landed near 777; the rule was applied as written. Orchestrator may reverse it.

## Final measurements (`git diff --numstat main...HEAD`)

- Production (src): +697. Tests: +1331. 20 files changed, 2028 insertions.
- Fast suite: 2227 passed. `ruff check .` and `ruff format --check` clean.
- Calibration (`calibration_fast`): fixed-b weekly t, N1, 20,000 replicates, alpha 0.025, bandwidth 5:
  size 0.02395 (n_weeks 25) and 0.02485 (n_weeks 44); alpha inside the Clopper-Pearson interval. No tuning.

## Deviations from design

1. `CarryLedgerResult` gains a `held` field (any non-zero position), needed for `time_in_market = mean(on)` because
   `in_market` also covers flat rows that book carried costs.
2. `window.py` has `first_day`/`last_day` properties and `admit_days` also rejects days outside the window (strict).
3. `SpreadSeries.as_of(days)` returns a typed `SpreadLookup(half_spreads, age_days)` used for `max_spread_age_days`.
4. `weekly_means` returns `WeeklyMeans(weeks: PeriodIndex, means, counts)`; `weekly_precision_weighted_t` returns
   `WeeklyStatistic(mean, z, t_statistic, lags, n_weeks)`.
5. Ledger truncation test cuts the data at D 00:00 but gives the cut ledger a path through day D (decided from data
   through D-1). The close-into-flat attribution reads the next path row, which is a holdings input, not data.
6. `src/core/return_series.py` module docstring still names `from_backtest` only (not updated, outside the manifest).

## Not committed

`openspec/changes/carry-strategy-engine/` is untracked in the repo; this file and the tasks.md ticks were left
uncommitted for the orchestrator.

## Batch 2: C8 chunk planner (2026-11-23)

Maintainer reversed the deferral. Strict TDD: RED (collection ImportError), GREEN (13/14, the conflict test failed
because open-interval chunks only share on-grid stamps on inclusive venues, so that fake uses inclusive endpoints),
REFACTOR (ruff format). `src/carry/chunking.py` 86 lines; `tests/unit/test_carry_chunking.py` 14 tests.
Totals after C8 (`git diff --numstat main...HEAD`): production 783 (<= 800), tests 1466.
Design choices: `ChunkPlan` carries `first_stamp`/`last_stamp` so `fetch_planned` can trim; `SettlementPage(stamps,
rates)` is the page type; `fetch_planned` returns a merged `SettlementPage`; `SettlementTransport` is
`runtime_checkable`. Fast suite: 2242 expected; one run showed a single unrelated failure in
`test_report_visibility_fields` (report-writing test, not touched here) that passed in the commit hook run.

## TDD Cycle Evidence (added at verify remediation, 2026-11-23)
| Unit | Commit | RED (test written first, seen failing) | GREEN | REFACTOR |
|---|---|---|---|---|
| C1 HAC inference + skeleton + import guard | a913dab | tests/unit/test_hac_inference.py, test_carry_import_guard.py: ImportError then fixture failures | NW(4) SE sqrt(13/80), weekly mu 0.25 t sqrt(5/13), fixed-b 2.566/2.521/2.302 | shared validation helpers |
| C2 window | 434d1ff | tests/unit/test_carry_window.py: ImportError | WindowLeakError, exclusion windows, frozen window | - |
| C3 series | 57745c1 | tests/unit/test_carry_series.py: ImportError | fee steps, spread as-of, MissingSpreadError, ASSUMED tag | as-of shared by fees and spread |
| C4 aggregation | 13fe959 | tests/unit/test_carry_aggregation.py: ImportError | 24*sum(rate)/sum(covered), 8 h case, truncation | - |
| C5 ledger | 7011373 | tests/unit/test_carry_ledger.py: ImportError then toy-oracle failures | toy ledger + V1-V6, forward-only booking, parity (long exact, short identity) | vectorisation |
| C6 hedge cost | ab565c4 | tests/unit/test_carry_hedge_cost.py: ImportError | pure (side, paying/receiving) cost | - |
| C7 bridge | 6f01ae0 | tests/unit/test_return_series_carry.py: AttributeError (no from_carry_ledger / valid) | log1p(net/c), ruin, valid mask; 3 constructions updated | - |
| C8 chunk planner | 15bef91 | tests/unit/test_carry_chunking.py: ImportError, then 1 failing conflict test | overlap chunks, truncation and duplicate errors | conflict fake moved to inclusive endpoints |
| C9 calibration | c54216f | tests/calibration/test_hac_fixed_b_size.py | size 0.02395 (n 25), 0.02485 (n 44) in Clopper-Pearson interval | - |
| Verify remediation | (this batch) | characterisation test `test_backtest_series_are_fully_valid` (behaviour already present; RED not applicable) | passes | return_series.py docstring names both producers |
Note: the ledger runtime reported the apply objective complete, so this remediation (one characterisation test, one
docstring, this table) was applied directly by the orchestrator.
