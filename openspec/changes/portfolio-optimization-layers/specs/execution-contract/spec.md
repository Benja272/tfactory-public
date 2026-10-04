# Delta for Execution Contract

## ADDED Requirements

### Requirement: Batch signal generation raises on per-combo failure

The default `Strategy.generate_signals_batch` MUST raise when any per-parameter-combo
`generate_signals()` call fails. It MUST NOT catch the exception, print it, and continue
with a silently zero-filled column.
(Registry: prerequisite, `strategies.py:227-273`; Design: an earlier note — a crashing combo
must fail, never become a zero column.)

#### Scenario: A crashing combo raises

- GIVEN a parameter grid where one combination raises inside `generate_signals`
- WHEN `generate_signals_batch` runs that grid
- THEN the exception propagates and no all-zero signal column is produced

#### Scenario: Panel L1 inherits the same contract

- GIVEN the Panel L1 grid optimizer calling `generate_signals_batch` per asset
- WHEN one combination for one asset crashes
- THEN the panel L1 run raises instead of silently scoring a zero column

### Requirement: Algorithm token is bumped for panel re-optimization

The persistent-cache algorithm token MUST be bumped when panel per-window and
per-replicate re-optimization ships, so entries computed under the pre-re-optimization
panel path miss.
(Registry: recurrence of the item-10 token requirement; Design: an earlier note trap list.)

#### Scenario: Pre-change panel cache entry misses

- GIVEN a panel cache entry computed before per-window re-optimization shipped
- WHEN the same configuration is requested after the token bump
- THEN the cache misses and the result is recomputed
