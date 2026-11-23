# Tasks: Carry strategy engine, slice 1 (window, aggregation, pair ledger, bridge, chunk planner, HAC)

> Strict TDD is binding. Every unit is RED (failing test written from a spec scenario or a pinned design
> oracle, never from the implementation), then GREEN (minimum code), then REFACTOR (tests stay green, ruff clean).
> Order follows design section 10. Commits are work units: tests ship with the code they verify.
> Absolute imports at the top of files, no dicts or `typing.Any` at interfaces, `Optional[T]` for None defaults.
> Run tests with `venv/bin/pytest` (pre-commit runs ruff and `venv/bin/pytest -m fast -n auto`).

## Review Workload Forecast

| Unit | Production lines (design section 11) | Test lines (estimate, separate, never counted) |
|---|---|---|
| Foundation: errors + `__init__` + import guard | 35 + ~2 | ~50 |
| F HAC (`hac_inference.py`) | 115 | ~150 |
| A window (`window.py`) | 60 | ~90 |
| A series (`series.py`) | 115 | ~130 |
| B aggregation (`aggregation.py`) | 60 | ~150 |
| C ledger (`ledger.py`) | 175 | ~350 |
| C hedge cost (`hedge_cost.py`) | 40 | ~60 |
| D bridge (`return_series.py`) | 45 | ~120 |
| E chunking (`chunking.py`) | 70 | ~150 |
| Calibration (`tests/calibration/test_hac_fixed_b_size.py`) | 0 | ~50 |
| **Total** | **~717 (range 690-760)** | **~1,300 (separate)** |

Estimated production lines: ~717 (design total ~715; 85-line margin to the 800 budget; docstrings counted).
Estimated test lines: ~1,300, reported separately and not counted against the budget.
400-line budget risk: High (against the skill's generic 400; the session ceiling is 800 production lines, where the risk is Low-Medium).
Chained PRs recommended: No (single-pr; ~717 is under the 800 session budget).
Decision needed before apply: No. The forecast fits 800 with ~85 lines of margin.

Deferral order if the measured production diff passes 800 (decision then needed): defer unit E first
(`chunking.py` and `test_carry_chunking.py`, about -70, to the slice-4 fetcher change); then `hedge_cost.py` and
`test_carry_hedge_cost.py` (about -40, to slice 4, its first consumer). Deferring both lands at ~607. Checkpoint
measurement: re-count production lines after the ledger commit (C5), the heaviest unit; if the running total is
above ~560 at that point, plan E's deferral before starting it.

Docs: no non-test docs ship in this slice beyond module docstrings (already counted).

## Suggested Work Units (one commit each, in order; single PR)

| Unit | Goal | Focused test command | Runtime harness | Rollback boundary |
|---|---|---|---|---|
| C1 | Error types, package skeleton, import guard, HAC | `venv/bin/pytest tests/unit/test_carry_import_guard.py tests/unit/test_hac_inference.py` | `venv/bin/pytest -m fast -n auto` | New files only: `src/carry/__init__.py`, `errors.py`, `src/simulation/hac_inference.py` and their tests |
| C2 | Window and admission guard | `venv/bin/pytest tests/unit/test_carry_window.py tests/unit/test_carry_import_guard.py` | same | `src/carry/window.py` and its test |
| C3 | Typed series, fees, spread, markets | `venv/bin/pytest tests/unit/test_carry_series.py` | same | `src/carry/series.py` and its test |
| C4 | Window-day aggregation | `venv/bin/pytest tests/unit/test_carry_aggregation.py` | same | `src/carry/aggregation.py` and its test |
| C5 | Pair ledger | `venv/bin/pytest tests/unit/test_carry_ledger.py` | `venv/bin/pytest tests/unit/test_panel_kernel.py` (parity oracle untouched) | `src/carry/ledger.py` and its test |
| C6 | Hedge cost | `venv/bin/pytest tests/unit/test_carry_hedge_cost.py` | same | `src/carry/hedge_cost.py` and its test |
| C7 | ReturnSeries `valid` field and `from_carry_ledger` | `venv/bin/pytest tests/unit/test_return_series_carry.py tests/unit/test_return_series.py` | `venv/bin/pytest tests/unit/test_autocorr_ladder.py tests/unit/test_autocorr_ladder_multiplicity.py` | `src/core/return_series.py` plus the 3 updated test constructions |
| C8 | Chunk planner and fake-transport shell | `venv/bin/pytest tests/unit/test_carry_chunking.py` | same | `src/carry/chunking.py` and its test (first unit to defer) |
| C9 | Fixed-b size calibration | `venv/bin/pytest tests/calibration/test_hac_fixed_b_size.py -m calibration_fast` | `venv/bin/pytest -m fast -n auto` | One test file |

Commit messages are conventional, outcome-focused, with no AI attribution, for example
`feat(core): add carry data window and admission guard`.

## Tasks

### C1. Foundation and HAC (Unit F) - ~152 production lines

- [x] 1.1 RED: `tests/unit/test_carry_import_guard.py`. AST check over every `src/carry/*.py` and
  `src/simulation/hac_inference.py`: allowed imports are `dataclasses`, `enum`, `typing`, `math`, `numpy`, `pandas`,
  and `src.carry.*` (not for hac); relative imports rejected; no scipy, no `src.core.*`, no `src.simulation` from
  carry. Fails while `src/carry` is absent. Spec: carry-market-data (pure core), hac-inference (no scipy).
- [x] 1.2 GREEN: `src/carry/__init__.py` (docstring only, no re-exports) and `src/carry/errors.py` (`CarryDataError`
  and the 12 subclasses in design section 8). ~37 lines.
- [x] 1.3 RED: `tests/unit/test_hac_inference.py`. NW(4) on `x = [1,3,-2,4,0,2,-1,5]`: mean 1.5,
  `se = sqrt(13/80)`, `t = sqrt(180/13)`; lags 0 gives `se = sqrt(42/64)`; `lags >= n` and constant series raise
  `HACInputError`; fixed-b at `b = 5/n` equals the polynomial at 1e-12 and 2.566/2.521/2.302 within 5e-4;
  `alpha != 0.025` raises `UnsupportedAlphaError`; `b` outside `(0,1]` raises; weekly fixture
  (`n_w=[2,4,4,4,4,4,5,5]`, `mu=0.25`, `t=sqrt(5/13)`); equal weeks give `mu = mean(ybar) = 0.1625`; a week with no
  valid day is dropped; no public `p_value` attribute and no scipy import. Spec: hac-inference (all four
  requirements).
- [x] 1.4 GREEN: `src/simulation/hac_inference.py` with `NeweyWestResult`, `newey_west_se`,
  `fixed_b_critical_value`, `WeeklyMeans`, `weekly_means`, `WeeklyStatistic`, `weekly_precision_weighted_t`,
  `HACInputError`, `UnsupportedAlphaError`. ~115 lines.
- [x] 1.5 REFACTOR: single NW implementation, ruff clean. Commit: `feat(simulation): add Newey-West and fixed-b HAC inference`
  (includes the skeleton and guard; tests with code).

### C2. Window (Unit A, part 1) - ~60 lines

- [x] 2.1 RED: `tests/unit/test_carry_window.py`. `window_day` boundaries (00:00 belongs to the previous day; naive
  stamp rejected); stamp after `last_stamp` raises `WindowLeakError`; exclusion applies to one market only and
  `admit_days` inside it raises; assignment raises `FrozenInstanceError`; arrays read-only. Spec: carry-market-data
  "Frozen DataWindow with admission guard".
- [x] 2.2 GREEN: `src/carry/window.py` (`WindowRole`, `ExclusionWindow`, `DataWindow`, `admit_stamps`,
  `admit_days`, `window_day`). ~60 lines.
- [x] 2.3 REFACTOR + guard re-run. Commit: `feat(core): add carry data window and leak admission guard`.

### C3. Series, fees, spread, markets (Unit A, part 2) - ~115 lines

- [x] 3.1 RED: `tests/unit/test_carry_series.py`. Fee step function (days 10/11 give 0.05%/0.06%); spread as-of and
  provenance (ESTIMATED, RECORDED, ASSUMED allowed only when tagged); `MarketSpec` without a `SpreadSeries` raises
  `MissingSpreadError`; ragged spans kept per market; unsorted or duplicate indexes raise `SeriesFormatError`;
  `covered_hours` outside `(0,24]` raises; arrays copied and `writeable=False`; funding sign convention. Spec:
  carry-market-data "Typed series", "Time-varying fee type", "Per-market ragged calendars", "Holding past a
  market's end" (the `end_day` field).
- [x] 3.2 GREEN: `src/carry/series.py` (`SpreadProvenance`, `FundingSettlements`, `PriceObservations`,
  `SpreadSeries`, `FeeSchedule`, `MarketSpec`, `Market`, `DailyMarket`, `as_of_positions`). ~115 lines.
- [x] 3.3 REFACTOR. Commit: `feat(core): add typed carry series, fee schedules and spread provenance`.

### C4. Aggregation (Unit B) - ~60 lines

- [x] 4.1 RED: `tests/unit/test_carry_aggregation.py`. 20 rows of 1e-5 give 24e-5; 19 rows give NaN; omitted
  `coverage` or `price_staleness` raises `TypeError`; bad coverage raises `CoverageRuleError`; 8 h venue (3 x 1e-4
  over 24 h gives 3e-4; 2 settlements give NaN); staleness window reproduces `[D 18:00, D 23:00]` for 1 h and 2 h
  candles; truncation at `D 00:00` with `assert_array_equal` on rows `<= D-1`; test-local leaky control mapping
  `floor(s) - 1 day` is caught. Spec: carry-market-data "Hourly-to-window-day aggregation with explicit coverage",
  execution-contract "Single engine-side execution shift" (no shift, truncation).
- [x] 4.2 GREEN: `src/carry/aggregation.py` (`CoverageRule`, `aggregate_market`). ~60 lines.
- [x] 4.3 REFACTOR. Commit: `feat(core): aggregate carry markets to window-days with explicit coverage`.

### C5. Ledger (Unit C, part 1) - ~175 lines (checkpoint: re-measure production total)

- [x] 5.1 RED: `tests/unit/test_carry_ledger.py`, built on the design section 9 toy oracle (40 days, markets A/B/C,
  fees 0/9e-5/5e-4, half-spreads 1e-4 RECORDED/2e-4/3e-4 ESTIMATED, holdings A +1 on 14..39, B -1 on 14..30,
  C -1 on 31..39). All rows at 1e-12 including `net = funding + basis - fees - spread`; totals fills 6, fees
  1.18e-3, spread 1.2e-3. Variants V1-V6 (V1 missing funding moves open costs to row 15; V2 missing closes put
  close costs on the terminal row; V3 exclusion then flat moves close costs to day 36; V4 fee step to 1.9e-4 gives
  switch fee 6.9e-4; V5 `end_day` 29 raises `MarketSpanError`; V6 ASSUMED 2e-4 tag reaches the result). Funding sign
  (single long +1e-4 gives -1e-4). Ledger truncation bitwise on rows `<= D-1` plus a test-local trailing-mean
  chooser reading day D caught. Single-leg parity with `panel_kernel.net_bar_returns(np, decided, log_returns, 0.0)`
  (long at 1e-12, short via `ln(1 - (rho - 1)^2)` identity, fills equal `Delta` through the attribution rule and in
  total `sum |Delta held| + |held_T|`; zero spreads tagged ASSUMED). Seed basis identity
  `exact - log = (expm1(r_l) - r_l) - (expm1(r_h) - r_h)` and its bound. Missing fee or spread on a fill raises
  `FeeScheduleError`/`MissingSpreadError`. Spec: carry-pair-ledger "Exact simple-term accounting identity",
  "Mandatory per-fill spread", "Time-varying taker fees", "Fee carry-forward over invalid days",
  "Single-leg parity with the panel kernel"; carry-market-data "Holding past a market's end".
- [x] 5.2 GREEN: `src/carry/ledger.py` (`HoldingsPath`, `CarryLedgerResult`, `compute_carry_ledger`; vectorised
  `(K, N)`, loops only over K, terminal flat row, reverse `minimum.accumulate` carry-forward, spread provenance and
  `max_spread_age_days` on the result). ~175 lines.
- [x] 5.3 REFACTOR. Re-measure production lines (`git diff --stat -- src`); apply the deferral rule if the running
  total exceeds ~560. Commit: `feat(core): add vectorised carry pair ledger with fees, spread and carry-forward`.

### C6. Hedge cost (Unit C, part 2) - ~40 lines (second deferral candidate)

- [x] 6.1 RED: `tests/unit/test_carry_hedge_cost.py`. Exness EURUSD (paying `(44,143) DAY`, receiving 0, forfeits):
  long carry -1e-5 costs `44 DAY`, short costs `143 DAY`, carry +2e-5 costs 2e-5 either side, carry 0 takes the
  paying branch; futures model costs `20 DAY` everywhere; permuting days permutes costs; side 0 costs 0; negative
  rates and a held side with non-finite carry raise. Spec: carry-pair-ledger "Side-dependent hedge cost".
- [x] 6.2 GREEN: `src/carry/hedge_cost.py` (`SideRates`, `HedgeCostModel`, `hedge_cost`). ~40 lines.
- [x] 6.3 REFACTOR. Commit: `feat(core): add side-dependent hedge cost model`.

### C7. Bridge (Unit D) - ~45 lines

- [x] 7.1 RED: `tests/unit/test_return_series_carry.py`. Toy at `c = 1` gives `values = log1p(net)`; `c = 1e-4`
  raises `CarryRuinError` (row 14, `net/c ~ -1.90`) and `net = -c` exactly raises; non-finite or non-positive
  capital raises `CarryCapitalError`; omitted capital raises `TypeError`; invalid rows are NaN with `valid=False`;
  `IN_MARKET_BARS` selects `ledger.in_market` rows; `PER_TRADE` raises `UnsupportedSeriesKindError`;
  `time_in_market = mean(on)`; `from_backtest` yields all-True `valid`. Also update the three existing
  constructions (`test_autocorr_ladder.py` x2, `test_autocorr_ladder_multiplicity.py` x1) for the required field;
  `test_return_series.py` still passes. Spec: return-series-conventions "ReturnSeries carries a required validity
  mask" and "Single producer for all three series".
- [x] 7.2 GREEN: `src/core/return_series.py`: required `valid` field, `from_backtest` passes all-True,
  `from_carry_ledger(ledger, capital_per_unit_notional, kind)`; absolute imports of `src.carry.ledger` and
  `src.carry.errors` at the top (existing relative imports untouched). ~45 lines.
- [x] 7.3 REFACTOR. Commit: `feat(core): bridge carry ledger to ReturnSeries with explicit valid mask`.

### C8. Chunk planner (Unit E) - implemented 2026-11-23 (maintainer reversed the deferral)

- [x] 8.1 RED: `tests/unit/test_carry_chunking.py` with a module-level `FakeTransport` supporting exclusive and
  inclusive endpoints. Year window, 1 h step, page limit 750 gives 12 chunks with no boundary loss; 8 h step with
  page limit 6; requests stay inside `[fetch_start, fetch_end]` and kept stamps inside the window; dedupe complete;
  unequal duplicates raise `ConflictingDuplicateError`; a page with `>= page_limit` rows raises
  `ChunkTruncationError`; `page_limit < 4` raises `ChunkPlanError`; no network, no sleep. Spec: chunked-fetch-planning
  (all five requirements).
- [x] 8.2 GREEN: `src/carry/chunking.py` (`ChunkRequest`, `ChunkPlan`, `SettlementPage`,
  `SettlementTransport` Protocol, `plan_chunks`, `fetch_planned`). ~70 lines.
- [x] 8.3 REFACTOR. Commit: `feat(core): add overlapping chunk planner with a transport port`.

### C9. Calibration and end-of-change gate - 0 production lines

- [x] 9.1 RED/GREEN: `tests/calibration/test_hac_fixed_b_size.py` (`calibration_fast`). N1 generator, `n_weeks` in
  {25, 44}, equal counts, 20,000 replicates each; reject when `t > fixed_b_critical_value(n, 5, 0.025)`; call
  `assert_size_contains_alpha(..., generator_id="N1", b=0)` (`b` counts resamples, none used). Spec: hac-inference
  "Fixed-b critical value". If size misses alpha, stop and ask the maintainer (no tuning of coefficients).
- [x] 9.2 Gate: `venv/bin/pytest -m fast -n auto`, `venv/bin/pytest tests/unit/test_return_series.py
  tests/unit/test_autocorr_ladder.py`, and `ruff check` / `ruff format --check`. Confirm
  `git status` shows no `.work/` change and measured production lines `<= 800`. Commit:
  `test(simulation): add fixed-b HAC size calibration`.

## Dependency graph

Sequential spine: C1 -> C2 -> C3 -> C4 -> C5 -> C7 (ledger feeds the bridge). C6 depends only on C1 (errors) and
could run parallel to C4/C5; C8 depends only on C1 and C2 (window); C9 depends on C1 only. With one writer (routing
rule), run them sequentially in the listed order. The independent units (C6, C8, C9) make deferral clean.
