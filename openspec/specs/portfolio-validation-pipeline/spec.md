# Specification: Portfolio Validation Pipeline

New capability. L1-L5 orchestration over the aggregate: aggregation, panel walk-forward
with warm-up and boundary handling, OOS concatenation, descriptive L3 panel, portfolio
L5 resampling. The pooled L4 verdict and the portfolio-wide min-trades gate are DELTA
requirements on `validation-decision-gates` (DG21, DG22); series typing is a DELTA on
`return-series-conventions` (RS7).

## Requirements

### Requirement: One portfolio log-return stream via a single aggregator

Per-asset trade streams MUST combine into exactly ONE portfolio log-return stream via
`compute_portfolio_lsm_metrics`. Adoption MUST include aligning the missing `isnan`
guard on that function (follow-up WS.F7c-f2) before any portfolio verdict consumes it.
(Decision: Affected Areas — `metrics.py:405`; Phase: slice 2.)

#### Scenario: NaN-safe aggregation

- GIVEN a period where one asset in the universe has zero trades
- WHEN the portfolio stream is aggregated
- THEN the missing per-asset contribution does not propagate a NaN into the portfolio
  stream

### Requirement: Panel walk-forward is calendar-aligned with real per-asset warm-up

Walk-forward windows MUST be calendar-aligned and date-indexed (not positional), with
fixed per-window parameters. Each asset MUST receive its own REAL, unpermuted warm-up
before its OOS slice. Purge MUST be at least the max per-asset warm-up lookback plus
embargo.
(Decision: items 2+3, 11; Phase: slice 3.)

#### Scenario: Per-asset warm-up is real

- GIVEN assets with different indicator lookbacks
- WHEN a window's OOS slice begins
- THEN each asset was preceded by its own real, unpermuted warm-up of at least its
  lookback

#### Scenario: Purge covers the max lookback

- GIVEN per-asset lookbacks of 10, 20, and 45 bars and an embargo of 5 bars
- WHEN the window boundary is computed
- THEN purge is at least 50 bars

### Requirement: Training-to-OOS boundary is scored symmetrically per asset

The training-to-OOS transition bar MUST be scored, for every asset, in both the
observed panel and the permuted null, before contributing to the concatenated
portfolio stream.
(Decision: item 19; Phase: slice 3.)

#### Scenario: Boundary bar is not dropped

- GIVEN K windows across N assets
- WHEN the OOS record is assembled
- THEN every asset's transition-bar change is scored in every window, on both observed
  and null sides

### Requirement: OOS aggregation is by concatenation

Per-window portfolio OOS records MUST be aggregated by CONCATENATION into one stream,
preserving the compounding path, feeding the DG21 pooled verdict.
(Decision: items 2+3; Phase: slice 3.)

#### Scenario: Compounding path preserved

- GIVEN K OOS windows
- WHEN the portfolio stream is assembled
- THEN it is the ordered concatenation of per-window portfolio returns, not an average
  or a per-window summary

### Requirement: Layer 3 is a descriptive panel with per-asset attribution

Portfolio Layer 3 MUST carry no formal verdict. It MUST report an operational dry-run
plus a descriptive consistency panel: fraction of positive windows, worst window,
dispersion, and per-asset attribution.
(Decision: items 2+3; Ratification decision 1; Phase: slice 3.)

#### Scenario: No badge, attribution present

- GIVEN a completed portfolio Layer 3 result
- WHEN it is inspected
- THEN it carries no PASS/FAIL badge and includes a per-asset attribution breakdown

**Ratified design decision (2026-09-04, A3)**: the descriptive panel shows the count of
positive windows and a block-bootstrap range on the pooled OOS mean. No p-value is rendered
anywhere in the panel. It may be promoted to a gate only after its own size study under
correlated N6 panels, never by adding a threshold to it.

### Requirement: Layer 5 resamples portfolio-stream date cohorts

Portfolio Layer 5 MUST resample date cohorts / time blocks of the PORTFOLIO stream, not
individual trades, to preserve cross-asset concurrency. It MUST reuse the existing
`PathRiskDiagnostic` contract, including its CI fields, at the portfolio-stream level.
(Decision: item 4; Phase: slice 3.)

#### Scenario: Concurrency is preserved

- GIVEN a synchronized drawdown across multiple assets in one window
- WHEN Layer 5 resamples
- THEN the resampled cohorts keep that window's assets together, never shuffling
  individual trades independently

**Ratified design decision (2026-09-04, B3 with a B2 floor)**: cohort width is
`max(Politis-White length on the portfolio IN_MARKET_BARS stream, p90 holding period)`.
Both inputs are recorded on the typed result. A cohort width at or above the pooled stream
length is refused with a reason instead of producing a zero-variance bootstrap.

### Requirement: Synthetic scanners exercise the pipeline end-to-end

The known-edge synthetic scanner fixture MUST clear the portfolio Layer 4 verdict; the
known-no-edge fixture MUST NOT.
(Proposal Success Criteria; Phase: slice 3.)

#### Scenario: Known edge and known non-edge separate

- GIVEN both synthetic fixtures run through the full pipeline
- WHEN the portfolio Layer 4 verdict is compared
- THEN the known-edge fixture passes and the known-no-edge fixture does not
