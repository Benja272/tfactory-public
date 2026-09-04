# Specification: Scanner Strategy Execution

New capability. Universe execution interface and portfolio backtest, additive to the
existing single-asset path.

## Requirements

### Requirement: Additive universe execution hook

`Strategy` MUST expose a universe hook that generates per-asset signals over a
`MultiMarketOHLC` panel, additive to the existing single-`OHLCData` interface. Existing
single-asset `Strategy` subclasses MUST require no change.
(Decision: Affected Areas — `strategies.py:62`; Phase: slice 2.)

#### Scenario: Existing strategies unaffected

- GIVEN an existing single-asset `Strategy` subclass
- WHEN the universe hook is added to the base class
- THEN the subclass compiles and backtests unchanged

### Requirement: run_portfolio_backtest is a non-regressing sibling

`Backtester.run_portfolio_backtest` MUST exist as a sibling to `run_backtest` over
`MultiMarketOHLC`. The existing single-asset `run_backtest` path MUST be
byte-for-byte unchanged.
(Decision: Affected Areas — `backtest.py:89`; proposal Success Criteria; Phase: slice 2.)

#### Scenario: Single-asset path reproduces exactly

- GIVEN a single-asset validation run on `main` post re-posing
- WHEN the same run is executed after this change ships
- THEN its results are byte-identical, with no output difference attributable to the
  portfolio path

### Requirement: Universe is an explicit declared symbol list with as-of date

The universe MUST be an explicitly declared, fixed ex-ante symbol list with an as-of
date, recorded on the portfolio result. Ragged (non-identical) calendars MUST be
rejected with an explicit error — no index intersection and no forward-fill.
(Ratification decision 2; Decisions of record — ragged universes; Phase: slice 2.)

#### Scenario: Misaligned calendar fails explicitly

- GIVEN two assets with non-identical trading calendars
- WHEN the universe panel is constructed
- THEN construction fails with an explicit alignment error, never a silent intersection

#### Scenario: Universe is recorded

- GIVEN a completed portfolio backtest
- WHEN its result is inspected
- THEN the declared symbol list and its as-of date are present

### Requirement: Synthetic test-only scanner fixtures

The change MUST ship synthetic, test-only scanner fixtures — one known-edge and one
known-no-edge — at realistic trigger density (~5 triggers/yr/asset), so the pipeline is
exercised end-to-end without any research claim riding on them.
(Ratification decision 4; Phase: slice 3.)

#### Scenario: Realistic density

- GIVEN either synthetic fixture over a 10y, 26-asset universe
- WHEN triggers are counted
- THEN the observed density is consistent with ~5 triggers/yr/asset, exercising the
  portfolio-wide min-trades gate genuinely
