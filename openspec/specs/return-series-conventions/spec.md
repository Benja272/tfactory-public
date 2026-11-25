# Specification: Return Series Conventions

New capability. Registry item 20. Delivered in phase P2.

## Requirements

### Requirement: Three named return series as a typed enum

The system MUST define exactly three named return series as a typed enum:
`ALL_BARS` (calendar time, flat bars included as 0.0), `IN_MARKET_BARS` (exposure time,
flat bars excluded), and `PER_TRADE` (decision time, one summed log return per closed
trade). Untyped or ad-hoc series conventions MUST NOT be introduced.
(Registry: item 20 decision; Phase: P2.)

#### Scenario: The same history yields three different n

- GIVEN one backtest with 10 bars, 5 of them in market, forming 2 trades
- WHEN each series is produced
- THEN `ALL_BARS` has length 10, `IN_MARKET_BARS` has length 5, and `PER_TRADE` has
  length 2

### Requirement: Single producer for all three series

All three series MUST be produced by a single producer. The producer MAY expose more than one entry point (`from_backtest`, and `from_carry_ledger` for carry ledgers). Layers, metrics, and simulation code MUST obtain series from that producer and MUST NOT construct their own return series inline. No other producer class or helper MAY be introduced.
(Registry: item 20 decision, same prevention pattern as item 1; Phase: P2.)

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

### Requirement: Every test declares the series it consumes

Every statistical test, metric, and resampling procedure MUST DECLARE which series it
consumes as a typed attribute, not as a tacit convention. The declaration MUST be
inspectable from the result object.
(Registry: item 20 decision; Phase: P2, surfaced by P11.)

#### Scenario: Declaration is machine-readable

- GIVEN any completed statistical test
- WHEN its result object is inspected
- THEN the consumed series is present as a typed enum value

### Requirement: Default series assignment by test family

Unless a test declares otherwise with a documented reason, equity curve, drawdown, and
time-under-water MUST consume `ALL_BARS`; mean tests, autocorrelation checks, resampling,
and resampling-method selection MUST consume `IN_MARKET_BARS`; win rate, expectancy, and
position sizing (Vince HPRs) MUST consume `PER_TRADE`.
(Registry: item 20 decision 1-3; Phase: P2.)

#### Scenario: Drawdown counts flat days

- GIVEN a strategy that is flat for a stretch while below its equity peak
- WHEN time-under-water is computed
- THEN the flat bars are counted, because the metric consumes `ALL_BARS`

#### Scenario: Position sizing uses per-trade returns

- GIVEN a Layer 5 position-sizing run
- WHEN its input series is inspected
- THEN it is `PER_TRADE`

### Requirement: Scale-sensitive metrics are labelled by series

Metrics whose value depends on the series length MUST be labelled with their series
wherever they are reported (for example "in-market Sharpe"). An unlabelled scale-sensitive
metric MUST NOT appear in a report.
(Registry: item 20, measured 0.117 -> 0.074 Sharpe distortion at 40% exposure;
Phase: P2 for the label field, P11 for rendering.)

#### Scenario: Sharpe carries its series

- GIVEN a Sharpe ratio computed on `IN_MARKET_BARS`
- WHEN it is rendered in a report
- THEN it is labelled as in-market Sharpe, not as a bare "Sharpe"

### Requirement: Zeros never drive autocorrelation or method selection

Out-of-market zeros MUST NOT feed autocorrelation detection, block-length estimation, or
resampling-method selection. Those consumers MUST use `IN_MARKET_BARS`.
(Registry: item 20 measured artifact: ACF(1) -0.016 -> +0.031, block length 2 -> 7,
`recommend_method` flipping 'simple' -> 'block'; Phase: P2.)

#### Scenario: Method selection is not flipped by padding

- GIVEN a return history padded with out-of-market zeros
- WHEN the resampling method and block length are selected
- THEN the selection is computed on `IN_MARKET_BARS` and is unchanged by the padding

## ADDED Requirements

### Requirement: Portfolio and per-asset streams each declare their series type

The aggregate portfolio stream and every per-asset stream that feeds it MUST each
declare which of the three enum members (`ALL_BARS`, `IN_MARKET_BARS`, `PER_TRADE`)
they are, obtained from the SAME single producer used by the single-asset path. No
portfolio-specific parallel series construction MUST exist.
(Decision: item 20, generalized to the panel; Phase: slice 2.)

#### Scenario: Portfolio equity curve is ALL_BARS

- GIVEN a completed portfolio backtest
- WHEN the portfolio equity curve is produced
- THEN it is declared `ALL_BARS` and was obtained from the single producer

#### Scenario: Portfolio-wide min-trades count is PER_TRADE

- GIVEN the DG22 portfolio-wide min-trades gate
- WHEN its input series is inspected
- THEN it is declared `PER_TRADE`, counted across the whole universe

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
