# Design: Carry strategy engine, slice 1 (window, aggregation, pair ledger, bridge, chunk planner, HAC)

Designed against `main` at 3780e94, the proposal (including its binding "Orchestrator gate"), `explore.md`, the six
delta specs, and the read-only seeds (`g/scripts/{glib,grule,size_g,fetch_g,selftest_g}.py`, `g/tests/`,
`s7/scripts/q1_hedge.py`). Where a spec line conflicts with exact arithmetic, the conflict is listed under
**Spec alignment** and resolved here.

## 1. Architecture

The design is a functional core with one effect seam. `src/carry/` is pure (numpy, pandas, stdlib). The transport
`Protocol` is its only port, and no adapter ships in this slice. Raw series are parsed once at the `DataWindow` edge.
Every type re-checks its own invariant in `__post_init__`, so an unadmitted value cannot be built directly. Imports go
one way: `src.core.return_series -> src.carry`. Nothing in `src.carry` or `hac_inference` imports `src.core` or
`src.simulation`.

| File | Contents | Unit |
|---|---|---|
| `src/carry/__init__.py` | Docstring only, with no re-exports and no import side effects | - |
| `src/carry/errors.py` | Error types (section 8) | A-E |
| `src/carry/window.py` | `WindowRole`, `ExclusionWindow`, `DataWindow`, `window_day()` | A |
| `src/carry/series.py` | `SpreadProvenance`, `FundingSettlements`, `PriceObservations`, `SpreadSeries`, `FeeSchedule`, `MarketSpec`, `Market`, `DailyMarket`, `as_of_positions()` | A |
| `src/carry/aggregation.py` | `CoverageRule`, `aggregate_market()` | B |
| `src/carry/ledger.py` | `HoldingsPath`, `CarryLedgerResult`, `compute_carry_ledger()` | C |
| `src/carry/hedge_cost.py` | `SideRates`, `HedgeCostModel`, `hedge_cost()` | C |
| `src/carry/chunking.py` | `ChunkRequest`, `ChunkPlan`, `SettlementPage`, `SettlementTransport`, `plan_chunks()`, `fetch_planned()` | E |
| `src/simulation/hac_inference.py` | `NeweyWestResult`, `newey_west_se()`, `fixed_b_critical_value()`, `WeeklyMeans`, `weekly_means()`, `WeeklyStatistic`, `weekly_precision_weighted_t()` | F |
| `src/core/return_series.py` | Required `ReturnSeries.valid` field; `from_carry_ledger()` | D |

## 2. Types and invariants (A)

| Decision | Choice | Rejected | Why |
|---|---|---|---|
| Time axis | Window-day `D` = stamps in `(D 00:00, D+1 00:00]`; `window_day(s) = s.ceil("D") - 1 day`, returned tz-naive. Stamps must be tz-aware UTC. | The seed's `(s - 1h).floor("D")` | Exact for any stamp, not only hour-aligned ones. One map serves funding and prices. |
| Window | Frozen `DataWindow(first_stamp, last_stamp, role, exclusions: Tuple[ExclusionWindow, ...])`, closed `[first, last]`. Exclusions are `(market_key, first_day, last_day)`, inclusive, in window-days. | Module globals (seed) | The spec forbids global state. A frozen dataclass makes assignment raise. |
| Admission | `admit_stamps(key, stamps)` and `admit_days(key, days)` raise `WindowLeakError` on a stamp outside the window or a day inside that market's exclusion. The edge must drop excluded rows; admission never filters. | Silent filtering | Absent data must be the caller's explicit act. |
| Arrays | Copied at construction and set `writeable=False`. Indexes are sorted and unique, otherwise `SeriesFormatError`. | Mutable arrays | Immutability must hold for the contents too, not only the fields. |
| Funding | `FundingSettlements(stamps, rates, covered_hours)`, per settlement; positive = longs pay; `covered_hours` in `(0, 24]`. | Daily storage | Spec. It also lets one formula serve 1 h and 8 h venues. |
| Prices | `PriceObservations(stamps, prices)`. A stamp is the instant the price refers to (candle close time). | Candle open stamps | The open-to-close conversion belongs to the adapter. |
| Fees | `FeeSchedule(effective_days, taker_rates)` is a step function: the rate in force on `D` is the last effective day `<= D`. | Per-venue `if` (seed `Market.fee`) | Data, not code. |
| Spread | `SpreadSeries(days, half_spreads, provenance)` with `SpreadProvenance{ESTIMATED, RECORDED, ASSUMED}` (ASSUMED = a spread the caller asserts; allowed only when tagged, carried to the ledger result), read as-of. The value used on day `D` is the last observation `<= D`. | Daily-complete series | One as-of rule (`as_of_positions`, shared with fees) fits irregular book snapshots and prices fills on excluded days without excluded data. |
| Market | `MarketSpec(key, fees, spread, first_day, end_day)`; `Market(spec, funding, prices)`; `DailyMarket(spec, window, days, funding, close)`. Each market keeps its own `days`. | One shared calendar | Spec (ragged spans). Alignment happens inside the ledger only. |
| Missing spread | `MarketSpec.__post_init__` raises `MissingSpreadError` unless `spread` is a `SpreadSeries`. A fill with no observation at or before it also raises. | Default zero | Maintainer realism mandate. |

## 3. Aggregation (B)

`aggregate_market(window, market, *, coverage: CoverageRule, price_staleness: pd.Timedelta) -> DailyMarket`

1. Admit all funding and price stamps and all spread days. Leaks raise.
2. Funding: group by `window_day`, then `value = 24 * sum(rate) / sum(covered_hours)`. The day is valid only if
   `sum(covered_hours) >= coverage.min_covered_hours`; otherwise the value is NaN, never zero. With 1 h covered per
   settlement this is exactly the seed's `mean x 24 if >= 20 rows`. For 8 h venues it is the seed's covered-hours
   scaling.
3. Close for `D`: the last observation with `ceil(s) - s < price_staleness`, i.e. stamped in
   `(D+1 00:00 - staleness, D+1 00:00]`. With the seed value of 6 h this reproduces its `[D 18:00, D 23:00]`
   candle-open rule for both 1 h and 2 h candles.

`coverage` and `price_staleness` are keyword-only with no default, so omitting either raises `TypeError`.
`CoverageRule.min_covered_hours` outside `(0, 24]` raises `CoverageRuleError`.

Truncation: row `D-1` reads only stamps `<= D 00:00`, so cutting the data at `D 00:00` leaves every row `<= D-1`
unchanged. No shift is applied anywhere (execution-contract delta).

## 4. Ledger (C)

`compute_carry_ledger(universe: Tuple[DailyMarket, ...], path: HoldingsPath) -> CarryLedgerResult`

`HoldingsPath(days, holdings)` takes contiguous daily `days` and an `int8 (K, N)` holdings array with values in
`{-1, 0, +1}`. Each value is one unit of notional per leg, and row `k` is `universe[k]`. A pair is `+1` long / `-1`
short. One leg is the parity case.

The computation is vectorised over `(K, N)`. Python loops run only over the K markets (alignment, span messages),
never over days. Below, `F` is daily funding, `P[k,j]` is the close of day `j` (the price at `j+1` 00:00),
`phi`/`s` are the as-of fee rate and half-spread, and `on_j = any_k H[k,j] != 0`.

| Step | Rule |
|---|---|
| Guards | All markets share one `DataWindow`, and the path lies inside it. Otherwise `WindowLeakError`. Holding outside `[first_day, end_day]` raises `MarketSpanError`. |
| Terms | `funding_j = -sum_k H F` (longs pay); `basis_j = sum_k H (P[k,j]/P[k,j-1] - 1)` (exact simple returns) |
| Validity | A positioned day is valid iff every held market has finite `F`, `P[j]` and `P[j-1]` and is not excluded on `j`. Flat days are valid. |
| Terminal row | One flat row after the last path day, always valid. It absorbs costs that have no later valid day. |
| Fills | `Delta[k,j] = abs(H[k,j] - H[k,j-1])` for `j = 0..N`, with zero columns at `-1` and `N`. Then `fills[k,j] = Delta[k,j] on_j + Delta[k,j+1] (1 - on_{j+1})`. A close into a flat day is booked on the last positioned day (seed convention). Open and switch fills are booked on the first day of the new book. |
| Pricing | `fee_raw_j = sum_k fills phi_k(j)`; `spread_raw_j = sum_k fills s_k(j)`. A fill with a NaN rate or spread raises `FeeScheduleError` or `MissingSpreadError`. |
| Carry-forward | `target(j)` = the first valid row `>= j`, found by a reverse `minimum.accumulate` (seed `fast_ledger`). `booked = bincount(target, weights)`. Booking is forward only. |
| Output | `funding`, `basis` and `net` are NaN on invalid rows. Booked `fees`, `spread` and `fills` are 0 there. `net = funding + basis - fees - spread`. `in_market_j = on_j or fills_j > 0`. |

`CarryLedgerResult` fields: `market_keys`, `days` (N+1), `funding`, `basis`, `fees`, `spread`, `net`, `fills`,
`valid`, `in_market`, `spread_provenance: Tuple[SpreadProvenance, ...]`, `max_spread_age_days`.

| Decision | Choice | Rejected | Why |
|---|---|---|---|
| Book shape | General `{-1,0,1}` holdings matrix | Pair index arrays | One code path covers pairs and the single-leg parity case. |
| Trailing costs | Terminal row (forward only) | Seed back-booking onto the last valid day | Back-booking changes row `D-1` when the data are cut at `D`, which breaks the truncation contract. |
| Carry target | Next valid day, flat or positioned (spec wording) | Seed: next valid positioned day | Keeps the cost near the time it was paid. `in_market` keeps it in the in-market stream. |
| Hedge cost | Standalone pure function. It is not added to pair `net`. | A hedge term in `net` | There is no off-venue hedge leg in this slice. Its carry input (overnight rates) arrives in slice 4. |

`hedge_cost(model, side, hedge_carry) -> NDArray` is elementwise, so it has no history. It ports
`q1_hedge.scenario_costs`:

```python
receiving = hedge_carry > 0                       # carry == 0 counts as paying
rate = where(side > 0, where(receiving, m.receiving.long, m.paying.long),
                       where(receiving, m.receiving.short, m.paying.short))
cost = where(side == 0, 0.0, rate + where(receiving & m.forfeits_receiving_carry, hedge_carry, 0.0))
```

`side` takes values in `{-1, 0, +1}`. Rates are decimal per day and at least 0. A held side with non-finite carry
raises.

## 5. Bridge and RS2 amendment (D)

- `ReturnSeries` gains a required field `valid: NDArray[np.bool_]`. `from_backtest` passes all-True. Its numbers do
  not change, and no `ReturnSeries` is persisted (checked in `result_types/`, `validation/results/`), so the
  `return_series` token stays `v1`. Three test constructions are updated: `test_autocorr_ladder.py` x2 and
  `test_autocorr_ladder_multiplicity.py` x1.
- `from_carry_ledger(ledger, capital_per_unit_notional: float, kind) -> ReturnSeries` is a static method on the same
  producer:
  - A capital that is not finite or not `> 0` raises `CarryCapitalError`; omitting it raises `TypeError`.
  - On valid rows, `r = net`. If `r <= -c` the call raises `CarryRuinError`. Otherwise
    `values = log1p(r / c)`, computed once.
  - Invalid rows hold NaN with `valid=False`, so an unaware consumer fails loudly instead of counting a zero.
  - `ALL_BARS` covers every row. `IN_MARKET_BARS` covers rows where `ledger.in_market` is true. `PER_TRADE` raises
    `UnsupportedSeriesKindError` in this slice.
  - `time_in_market = mean(on)` over the ALL_BARS rows.
- Imports are absolute and at the top of the file (`src.carry.ledger`, `src.carry.errors`). The file's existing
  relative imports are left as they are.

## 6. Chunk planner (E)

`plan_chunks(window, step, page_limit) -> ChunkPlan` is pure and does not depend on endpoint semantics:

- `fetch_start = first_stamp - step` and `fetch_end = last_stamp + step / 2`.
- `span = (page_limit - 2) * step`. A `page_limit < 4` raises `ChunkPlanError`.
- `start_i = fetch_start + i (span - step)` and `end_i = min(start_i + span, fetch_end)`, so consecutive chunks
  overlap by one step.

The open intervals `(start_i, end_i)` chain because the overlap is positive and the span is at least 2 steps. Their
union is `(fetch_start, fetch_end)`, which contains `[first, last]` under both exclusive and inclusive endpoints.

`fetch_planned(transport, plan, page_limit)` is the thin shell. It makes one `transport.fetch(request)` call per
chunk, and the loop does not branch. A page with `>= page_limit` rows raises `ChunkTruncationError`, because an
on-grid chunk returns at most `page_limit - 1` rows, so a full page may have been cut off. Pages are merged sorted
and deduped by stamp. Equal duplicates collapse; unequal ones raise `ConflictingDuplicateError`. The result is
trimmed to `[first_stamp, last_stamp]`. The planner holds no dates, sleeps and performs no I/O.

## 7. HAC (F)

| Function | Definition |
|---|---|
| `newey_west_se(x, lags)` | `u = x - mean`; `omega = u.u/n + 2 sum_{k<=L} (1 - k/(L+1)) u[k:].u[:-k]/n`; `se = sqrt(omega/n)`. `lags >= n` or `omega <= 0` raises `HACInputError` (no clipping, unlike the seed's `1e-300`). Returns `NeweyWestResult(mean, standard_error, t_statistic, lags, n_obs)`. This is the single implementation of the seeds' three `nw_se` copies. |
| `fixed_b_critical_value(n, bandwidth, alpha)` | `b = bandwidth / n`; `cv = 1.9600 + 2.9694 b + 0.4160 b^2 - 0.5324 b^3` (KV 2005, Bartlett, 97.5%). `alpha != 0.025` raises `UnsupportedAlphaError`; `b` outside `(0, 1]` raises `HACInputError`. NW(L) uses `bandwidth = L + 1`. |
| `weekly_means(values, index, valid)` | W-SUN weeks over valid days only. A week with no valid day is dropped, not zeroed. |
| `weekly_precision_weighted_t(weeks, lags)` | `mu = sum(n_w ybar_w) / sum(n_w)`; `z_w = n_w (ybar_w - mu) / mean(n)`; `t = mu / newey_west_se(z, lags).standard_error`. Requires every `n_w >= 1`. |

There is no p-value API, and the module does not import scipy. Size-calibrated critical values come in slice 2.

## 8. Errors, imports, tokens

`errors.py` defines `CarryDataError(ValueError)` and these subclasses: `WindowLeakError`, `SeriesFormatError`,
`MarketSpanError`, `MissingSpreadError`, `FeeScheduleError`, `CoverageRuleError`, `CarryCapitalError`,
`CarryRuinError`, `UnsupportedSeriesKindError`, `ChunkPlanError`, `ChunkTruncationError`,
`ConflictingDuplicateError`. `HACInputError` and `UnsupportedAlphaError(ValueError)` live in `hac_inference.py`.

Import guard: an AST test checks every `src/carry/*.py` file. Allowed imports are `dataclasses`, `enum`, `typing`,
`math`, `numpy`, `pandas` and `src.carry.*`. Relative imports are rejected. The same check applies to
`hac_inference.py` without `src.carry`. This also enforces no I/O, no sleep, no scipy, and no `src.core.validation`
or `src.core.cache`.

No `algo_registry` token is added, because no cached layer consumes these primitives yet.

## 9. Pinned oracles

**Toy ledger** (seed `selftest_g.toy`, path given as input):
- Days: 40 days from 2026-01-01. Window `[2025-12-31 01:00, 2026-02-10 00:00] UTC`, role DEVELOPMENT.
- Markets A, B, C:
  - Taker fees: 0, 9e-5, 5e-4.
  - Half-spreads: 1e-4 (RECORDED), 2e-4 (ESTIMATED), 3e-4 (ESTIMATED).
  - Daily funding: 1e-4, 5e-4, and 3e-4 rising to 9e-4 from index 25.
  - Closes: A = C = `100 exp(0.001 i)`; B = A `exp(0.0002 i)`.
- Holdings: A `+1` on 14..39; B `-1` on 14..30; C `-1` on 31..39.
- Notation: `e1 = exp(0.001)`, `e2 = exp(0.0012)`.

| Rows | funding | basis | fees | spread | fills | in_market |
|---|---|---|---|---|---|---|
| 0-13, terminal (2026-02-10) | 0 | 0 | 0 | 0 | 0 | False |
| 14 (open) | 4e-4 | `e1 - e2` | 9e-5 | 3e-4 | 2 | True |
| 15-30 | 4e-4 | `e1 - e2` | 0 | 0 | 0 | True |
| 31 (switch) | 8e-4 | 0 | 5.9e-4 | 5e-4 | 2 | True |
| 32-38 | 8e-4 | 0 | 0 | 0 | 0 | True |
| 39 (close) | 8e-4 | 0 | 5e-4 | 4e-4 | 2 | True |

All rows are checked at 1e-12, including the identity. Totals: fills 6, fees 1.18e-3, spread 1.2e-3. Variants:
- **V1:** B funding missing on day 14. Row 14 is invalid, and the open costs move to row 15 with totals unchanged.
- **V2:** A closes missing on days 38-39. The close costs go to the terminal row, which becomes in-market.
- **V3:** C excluded on day 35 and the path goes flat from day 36. The close costs go to day 36.
- **V4:** B's fee steps to 1.9e-4 from day 31, so the switch fee is 6.9e-4.
- **V5:** B's `end_day` is day 29, so the path raises `MarketSpanError`.
- **V6:** uniform half-spread 2e-4 tagged `ASSUMED`, so the open-day spread is 4e-4 and the result carries the `ASSUMED` tag.

**NW(4):**
- `x = [1, 3, -2, 4, 0, 2, -1, 5]`: mean 1.5, `se = sqrt(13/80)`, `t = sqrt(180/13)`.
- With lags 0: `se = sqrt(42/64)`.

**Weekly statistic:**
- `n_w = [2, 4, 4, 4, 4, 4, 5, 5]`
- `ybar = [-0.75, 1.75, -3.25, 2.75, -1.25, 0.75, -1.75, 3.05]`
- Then `mu = 0.25` and `z = [-0.5, 1.5, -3.5, 2.5, -1.5, 0.5, -2.5, 3.5]`, so `t = sqrt(5/13)`.
- Equal weeks (`n_w = 5`) give `mu = mean(ybar) = 0.1625`.

**Fixed-b** (`b = 5/n`): 2.5662608 (n 25), 2.5207739 (n 27), 2.3020225 (n 44). Tests check against the polynomial at
1e-12 and against 2.566, 2.521 and 2.302 within 5e-4.

**Hedge** (`DAY = 1/365/1e4`):
- Exness EURUSD: paying `(44, 143) DAY`, receiving 0, forfeits.
  - Long, carry -1e-5: cost `44 DAY`. Short, carry -1e-5: cost `143 DAY`.
  - Either side, carry +2e-5: cost 2e-5.
  - Carry 0 takes the paying branch.
- Futures model: `20 DAY` on both sides, no forfeit. Cost is `20 DAY` everywhere.
- Permuting the days permutes the costs.

## 10. Test plan (Strict TDD order; each step RED, then GREEN, then REFACTOR)

1. `tests/unit/test_carry_import_guard.py`: the AST guard. It fails while `src/carry` is absent.
2. `tests/unit/test_hac_inference.py`: NW fixtures, fixed-b values, the alpha error, weekly and equal-week fixtures,
   the `lags >= n` and constant-series errors, and no public `p_value`.
3. `tests/unit/test_carry_window.py`: the `window_day` boundaries (00:00 belongs to the previous day); a stamp after
   the end; an exclusion that applies to one market only; assignment raising `FrozenInstanceError`.
4. `tests/unit/test_carry_series.py`: fees on days 10/11 (0.05%, 0.06%); spread as-of and provenance; ragged spans
   kept as they are; `MissingSpreadError`; an `ASSUMED`-tagged spread is accepted and an untagged one is not; format errors.
5. `tests/unit/test_carry_aggregation.py`:
   - Coverage: 20 rows of 1e-5 gives 24e-5; 19 rows give NaN.
   - Missing parameters raise `TypeError`; bad values raise `CoverageRuleError`.
   - 8 h: three settlements of 1e-4 covering 8 h each give 3e-4 (24 h covered); two give NaN (16 h).
   - Staleness window.
   - Truncation at `D 00:00` with `assert_array_equal` on rows `<= D-1`. A test-local leaky control mapping
     `floor(s) - 1 day` must be caught.
6. `tests/unit/test_carry_ledger.py`:
   - The toy table and V1-V6, plus the funding sign (single long +1e-4 gives -1e-4); the `ASSUMED` tag of V6 and of the parity tests reaches the ledger result.
   - Ledger truncation on rows `<= D-1`, bitwise. A test-local trailing-mean chooser that reads day D must be caught.
   - Parity with `panel_kernel.net_bar_returns(np, decided, log_returns, 0.0)` on one leg with zero costs:
     - Long: the bridged values equal the kernel at 1e-12.
     - Short: the exact identity `bridged - kernel = ln(1 - (rho - 1)^2)` holds at 1e-12.
     - Fills per day equal `Delta` mapped through the attribution rule. In total they equal
       `sum |Delta held| + |held_T|`.
   - Seed basis on a pair: `exact - log = (expm1(r_l) - r_l) - (expm1(r_h) - r_h)` at 1e-12, and
     `|diff| <= max(r_l^2, r_h^2)/2 exp(max(r_l, r_h, 0))`.
7. `tests/unit/test_carry_hedge_cost.py`: the section 9 hedge fixtures.
8. `tests/unit/test_return_series_carry.py`:
   - The toy at `c = 1`, where `values = log1p(net)`.
   - Ruin: `c = 1e-4` raises (row 14 has `net/c ~ -1.90`), and `net = -c` exactly also raises.
   - NaN on invalid rows; the IN_MARKET rows; `PER_TRADE` raising.
   - The existing `test_return_series.py` still passes.
9. `tests/unit/test_carry_chunking.py`, with a module-level `FakeTransport` (exclusive and inclusive):
   - Year window, 1 h step, page limit 750: 12 chunks, nothing lost at boundaries.
   - 8 h step with page limit 6.
   - Requests stay inside `[fetch_start, fetch_end]`, and kept stamps stay inside the window.
   - Dedupe is complete; conflicts raise; a full page raises.
10. `tests/calibration/test_hac_fixed_b_size.py` (`calibration_fast`):
    - N1 with `n_weeks` in {25, 44}, equal counts, 20,000 replicates each.
    - The test rejects when `t > fixed_b_critical_value(n, 5, 0.025)`.
    - It calls `assert_size_contains_alpha(..., generator_id="N1", b=0)`; `b` there counts resamples, and none are used.

## 11. Line budget (production lines, docstrings included)

| errors | window | series | aggregation | ledger | hedge | chunking | hac | return_series | Total |
|---|---|---|---|---|---|---|---|---|---|
| 35 | 60 | 115 | 60 | 175 | 40 | 70 | 115 | +45 | ~715 |

That is under 800 with about 85 lines of margin. If the tasks forecast or the measured diff goes over, defer E first
(`chunking.py` and its tests, to the slice-4 fetcher change). After that, defer `hedge_cost.py` (also to slice 4, its
first consumer).

## Spec alignment

1. The spec's `min_rows` is implemented as `CoverageRule.min_covered_hours`. The two are identical for 1 h venues,
   and the covered-hours form is required for 8 h venues.
2. The market's "first/end stamp" becomes `first_day`/`end_day` in window-days, matching the seed and the per-day
   holding check.
3. The basis tolerance `abs(r_l^2 - r_h^2)/2` is the leading term, not a bound. With `r_l = -r_h = 0.01` the
   difference is 3.3e-7, while the stated bound is 0. The exact identity and the valid bound in step 6 replace it.
4. Price-term parity at 1e-12 holds for long legs only, because the kernel's log-space short is not an exact simple
   short. Short legs are tested by the exact identity instead.
5. "Fills equal abs(delta held)" holds per day after the seed attribution rule, and in total including the terminal
   close.
6. Trailing costs go to the terminal row instead of the seed's backward booking.

## Threat Matrix

N/A. There is no routing, shell, subprocess, VCS/PR automation, executable-file classification or process-integration
boundary. The transport is an in-process `Protocol` with no adapter, and tests use a fake only.

## Migration / Rollout

No data migration and no token bump. The change is additive apart from the required `ReturnSeries.valid` field, which
touches three test constructions. Rollback is `git revert` of the PR. No `.work/` file is touched.

## Open Questions

- [x] Add `SpreadProvenance.ASSUMED` for spreads the caller asserts, such as the zero spreads in the parity tests. Decided (orchestrator, 2026-11-23): yes; allowed only when tagged, carried to the result.
  The zero spreads of the parity tests are tagged `ASSUMED`.
- [ ] `PER_TRADE` for carry needs an episode definition: does a pair switch start a new trade? Deferred to the rule
  slice.
- [ ] Existing `ReturnSeries` consumers (for example `AutocorrelationGate`) ignore `valid`. Should they reject series
  with an invalid row? This does not matter until a carry series reaches them.
