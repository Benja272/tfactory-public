# Carry Market Data Specification

## Purpose

Typed carry series, markets, fees, a frozen data window with exclusion windows, a typed leak error, and hourly-to-window-day aggregation. Slice 1, units A and B. Pure: no network, no `src.core.validation` or `src.core.cache` imports.

## Requirements

### Requirement: Typed series with a fixed funding convention

The system MUST represent funding, price, fee and spread series as typed objects (no dicts, no `typing.Any`). Funding MUST be stored as a per-settlement rate plus covered hours, positive = longs pay. Each spread series MUST carry a provenance tag: `ESTIMATED` (OHLC), `RECORDED` (book), or `ASSUMED` (a value the caller asserts, for example a zero spread in a parity test). A spread that is an assumption MUST be admitted only when tagged `ASSUMED`; it MUST NOT enter as a silent default or under another tag. The tag MUST be carried through to the ledger result.

#### Scenario: Funding sign

- GIVEN a settlement rate of +0.0001
- WHEN a long position is charged
- THEN the long pays and a short receives the same amount

#### Scenario: Provenance is carried

- GIVEN a spread series tagged `RECORDED`
- WHEN it is admitted through a window
- THEN the tag is readable on the admitted series

#### Scenario: Assumed spread is explicit

- GIVEN a spread the caller asserts rather than measures (for example 0)
- WHEN it is built
- THEN it carries the `ASSUMED` tag, and a market with no spread series at all raises a typed error

### Requirement: Time-varying fee type

A fee type MUST give a taker fee rate per day, so a rate change takes effect from its effective day. A market MUST bundle its series, fee schedule, `first_day` and `end_day`, both in window-days (inclusive).

#### Scenario: Fee change

- GIVEN a schedule 0.05% until day 10 and 0.06% from day 11
- WHEN the rate is queried for days 10 and 11
- THEN it returns 0.05% and 0.06%

### Requirement: Frozen DataWindow with admission guard

A `DataWindow` MUST be immutable and hold first stamp, last stamp, role, and per-market exclusion windows. Series MUST be admitted only through it. Any stamp outside the window, or inside a market's exclusion window, MUST raise `WindowLeakError`. No module-global window state MAY exist.

#### Scenario: Stamp after the window

- GIVEN a window ending at day D
- WHEN a series with a stamp after D is admitted
- THEN `WindowLeakError` is raised

#### Scenario: Stamp inside an exclusion window

- GIVEN market M excluded for days 20-25
- WHEN M's series containing day 22 is admitted
- THEN `WindowLeakError` is raised; the same stamps for another market are admitted

#### Scenario: Immutability

- GIVEN a constructed window
- WHEN a caller assigns to any field
- THEN the assignment raises

### Requirement: Per-market ragged calendars

Markets MUST be allowed different start and end dates. The system MUST NOT require identical indexes across markets.

#### Scenario: Two venues, different spans

- GIVEN market A from day 0 and market B from day 30
- WHEN both are admitted
- THEN both are accepted and no reindexing to a shared calendar occurs

### Requirement: Hourly-to-window-day aggregation with explicit coverage

Hourly rows MUST be aggregated to window days using a required `min_covered_hours` coverage parameter (no default), valid in `(0, 24]`. Each settlement carries its covered hours. A day whose summed covered hours reach `min_covered_hours` has daily funding = `24 * sum(rate) / sum(covered_hours)`; a day below it is invalid (NaN, not zero). For 1-hour venues this equals mean hourly rate x 24 with `min_covered_hours` = number of rows; for 8-hour venues it scales by covered hours.

#### Scenario: Coverage met

- GIVEN a day with 20 hourly settlements each 1e-5 covering 1 h, and `min_covered_hours` = 20
- WHEN aggregated
- THEN the day is valid with funding 24e-5

#### Scenario: Coverage missed

- GIVEN a day with 19 hourly settlements and `min_covered_hours` = 20
- WHEN aggregated
- THEN the day is marked invalid (NaN)

#### Scenario: Eight-hour venue

- GIVEN three settlements of 1e-4, each covering 8 h, and `min_covered_hours` = 24
- WHEN aggregated
- THEN the day is valid with funding 3e-4
- AND two such settlements (16 h) give an invalid day

#### Scenario: Missing or bad parameter

- GIVEN a call without `min_covered_hours`
- WHEN aggregation is requested
- THEN a typed error is raised (`TypeError`)
- AND a value outside `(0, 24]` raises `CoverageRuleError`

#### Scenario: Truncation invariance

- GIVEN data cut at day D 00:00
- WHEN aggregates through D-1 are recomputed
- THEN they equal the aggregates from the uncut data; a control aggregator that peeks past D 00:00 fails this test

### Requirement: Holding past a market's end

A path holding a market outside `[first_day, end_day]` MUST raise a typed error (`MarketSpanError`). A path holding a market inside an exclusion window is handled as an invalid day (see carry-pair-ledger).

#### Scenario: Past end

- GIVEN market B with `end_day` = day 90
- WHEN a path holds B on day 91
- THEN a typed error is raised
