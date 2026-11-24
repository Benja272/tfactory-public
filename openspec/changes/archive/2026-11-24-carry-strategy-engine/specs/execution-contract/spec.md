# Delta for Execution Contract

## MODIFIED Requirements

### Requirement: Single engine-side execution shift

The execution shift MUST live in exactly one place in the engine (the matrix core / positions-to-returns path). No strategy, optimizer, or validation layer may apply its own shift, and the engine MUST NOT apply the shift twice. The carry pair ledger MUST apply no shift: window-day D is held on data through D-1 (settlements at or before D 00:00), and a truncation test is the guard of that contract.
(Previously: stated only the matrix-core shift, with no carry-ledger clause.)

#### Scenario: Shift is applied once

- GIVEN a position series and its aligned log-return series
- WHEN P&L is computed by the engine
- THEN the position held during bar `t` is the one decided with information up to `t-1`
- AND no additional shift is applied by any caller

#### Scenario: No per-strategy shifting

- GIVEN any strategy in `strategies/` or `src/core/strategies.py`
- WHEN its signal generation is inspected
- THEN it contains no execution shift of its own

#### Scenario: Carry ledger truncation

- GIVEN inputs cut at D 00:00
- WHEN aggregates and ledger rows through D-1 are recomputed
- THEN they equal those from the uncut inputs

#### Scenario: Leaky control is caught

- GIVEN a control that reads data at or after D 00:00 to decide day D
- WHEN the truncation test runs
- THEN the test fails
