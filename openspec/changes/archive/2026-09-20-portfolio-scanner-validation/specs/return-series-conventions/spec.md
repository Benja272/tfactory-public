# Delta for Return Series Conventions

Extends the three-series typed enum and its single producer to the portfolio aggregate
and every per-asset stream feeding it. The existing single-asset requirements and their
scenarios are unchanged.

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
