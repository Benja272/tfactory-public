# Specification: Execution Contract

New capability. Registry item 10 (CRITICAL). Delivered entirely in phase P1.

## Requirements

### Requirement: Contract A is the declared signal/execution semantics

The `Strategy` interface MUST document Contract A explicitly: a signal emitted for bar
`t` MAY read information up to and including bar `t`, and its execution is credited from
bar `t+1` onward. Strategies MUST NOT shift their own signals to achieve causality.
(Registry: item 10 decision 1-2; Phase: P1.)

#### Scenario: Contract is discoverable from the interface

- GIVEN a developer reading the `Strategy` base class
- WHEN they inspect the signal-generation contract
- THEN Contract A is stated in the interface documentation, including which bar a signal
  may read and which bar pays it

### Requirement: Single engine-side execution shift

The execution shift MUST live in exactly one place in the engine (the matrix core /
positions-to-returns path). No strategy, optimizer, or validation layer may apply its own
shift, and the engine MUST NOT apply the shift twice. The carry pair ledger MUST apply no shift: window-day D is held on data through D-1 (settlements at or before D 00:00), and a truncation test is the guard of that contract.
(Registry: item 10 decision 1; Phase: P1.)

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

### Requirement: Contract-level guard test

A guard test MUST assert the CONTRACT, not the implementation: with a synthetic series
containing a single large price jump and an entry signal emitted ON the jump bar, the
resulting `total_return` MUST be exactly `0.0`. The test MUST NOT be written against
internal shift mechanics, so any future re-implementation that reintroduces lookahead
fails it.
(Registry: item 10 decision 3; today's reproduced value is 0.09531; Phase: P1.)

#### Scenario: Jump bar is not credited

- GIVEN a synthetic series with a +9.53% log jump at bar 5
- WHEN a strategy emits an entry signal on bar 5
- THEN `total_return` is exactly 0.0

#### Scenario: Next-bar move is credited

- GIVEN the same series with the jump at bar 6
- WHEN a strategy emits an entry signal on bar 5
- THEN the jump IS credited, confirming the guard is not merely suppressing P&L

### Requirement: Cache invalidation via algorithm token

The persistent-cache fingerprint MUST include an algorithm token that is bumped by this
phase, so every entry computed under the non-causal engine misses. Manual cache surgery
MUST NOT be required.
(Registry: item 10 decision 4; Phase: P1, repeated per later phase that changes results.)

#### Scenario: Stale entry misses

- GIVEN a cached result produced before the contract fix
- WHEN the same configuration is requested after the token bump
- THEN the cache misses and the result is recomputed

### Requirement: Curated regeneration of published artifacts

P1 MUST NOT leave stale artifacts in the repository. At the START of P1 an inventory
proposing which reports are KEPT (canonical showcase, to be regenerated) and which are
RETIRED (obsolete or temporary validation artifacts, removed rather than regenerated) MUST
be submitted for approval. Only approved keeps are regenerated; approved retirements are
deleted.
(Ratification decision 5; Registry: R4; Phase: P1.)

#### Scenario: Inventory precedes regeneration

- GIVEN P1 has started
- WHEN regeneration work is planned
- THEN a keep/retire inventory has been proposed and approved first

#### Scenario: No stale artifact survives

- GIVEN P1 has completed
- WHEN `test_outputs/` and published report directories are inspected
- THEN every remaining artifact was regenerated on the causal engine, and every
  non-regenerated artifact has been removed

### Requirement: Documented scope of `enable_causality_check`

The real scope of `enable_causality_check` MUST be documented, including the explicit
statement that it does NOT detect the Contract A/B mismatch corrected here.
(Registry: item 10 decision 6; Phase: P1.)

#### Scenario: Guardrail scope is not overstated

- GIVEN documentation of `enable_causality_check`
- WHEN a reader asks whether it protects against execution-shift lookahead
- THEN the documentation states that it does not, and names the guard test that does

### Requirement: Reproducibility break is declared

The regeneration MUST be documented as a reproducibility break: prior conclusions that
rest on MAGNITUDES rather than mechanisms must be re-evaluated, and momentum strategies
are expected to show LOWER metrics after the fix.
(Registry: R4; Phase: P1, surfaced by P11.)

#### Scenario: Break is recorded, not silently absorbed

- GIVEN post-P1 documentation and reports
- WHEN a user compares new numbers with historical ones
- THEN the reproducibility break and its expected direction are stated in plain language
