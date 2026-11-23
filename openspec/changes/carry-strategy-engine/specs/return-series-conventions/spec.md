# Delta for Return Series Conventions

## ADDED Requirements

### Requirement: ReturnSeries carries a required validity mask

`ReturnSeries` MUST have a required `valid` boolean field of the same length as its values. `from_backtest` MUST set it all True, with its numbers unchanged. Rows where `valid` is False MUST hold NaN, so a consumer unaware of the mask fails loudly instead of counting a zero.

#### Scenario: Backtest series are fully valid

- GIVEN a series from `from_backtest`
- WHEN `valid` is read
- THEN it is all True and the values equal the pre-change values

#### Scenario: Invalid rows are NaN

- GIVEN a carry series with an invalid day
- WHEN the row is read
- THEN `valid` is False and the value is NaN, never 0

## MODIFIED Requirements

### Requirement: Single producer for all three series

All three series MUST be produced by a single producer. The producer MAY expose more than one entry point (`from_backtest`, and `from_carry_ledger` for carry ledgers). Layers, metrics, and simulation code MUST obtain series from that producer and MUST NOT construct their own return series inline. No other producer class or helper MAY be introduced.
(Previously: a single helper with no named carry-ledger entry point.)

#### Scenario: No inline series construction

- GIVEN any consumer of return series in `src/`
- WHEN it needs a return series
- THEN it requests one of the three enum members from the single producer

#### Scenario: Carry bridge is log of one plus return

- GIVEN a daily simple net return `r` and capital per unit notional `c`
- WHEN `from_carry_ledger` is called
- THEN the series is `ln(1 + r / c)`, applied once, with an explicit `valid` mask
- AND on the toy ledger at `c = 1`, `values = log1p(net)`

#### Scenario: Capital is required

- GIVEN a call without capital per unit notional
- WHEN `from_carry_ledger` runs
- THEN a typed error is raised (`TypeError`)
- AND a capital that is not finite or not `> 0` raises `CarryCapitalError`

#### Scenario: Ruin raises

- GIVEN a day with `r <= -c`
- WHEN the bridge runs
- THEN a typed error (`CarryRuinError`) is raised
- AND on the toy ledger `c = 1e-4` raises (open-day `net/c` is about -1.90), as does `net = -c` exactly

#### Scenario: Invalid days are masked

- GIVEN a ledger with invalid days
- WHEN bridged
- THEN the `valid` mask is False and the value is NaN on those days, so they are not counted as zero returns

#### Scenario: Series kinds

- GIVEN a carry ledger
- WHEN `ALL_BARS` is requested
- THEN every row is covered, and `time_in_market` is the mean of the held-days indicator over those rows
- AND `IN_MARKET_BARS` covers only rows where the ledger's `in_market` is true
- AND `PER_TRADE` raises `UnsupportedSeriesKindError` in this slice
