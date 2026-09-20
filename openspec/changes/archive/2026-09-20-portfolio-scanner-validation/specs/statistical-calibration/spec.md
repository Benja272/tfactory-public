# Delta for Statistical Calibration

Extends the harness so the portfolio permutation scheme (`PermutationScheme`) can be
measured, not asserted, before any scanner strategy runs through it.

## ADDED Requirements

### Requirement: Correlated multi-asset panel null generator for row-permutation size

The harness MUST provide a correlated multi-asset panel null generator (N6-style,
common-factor induced correlation across N ASSET return series — distinct from
existing N6's cross-STRATEGY panel) so `TIME_ALIGNED_JOINT` and
`INDEPENDENT_PER_ASSET` can be measured for empirical size on realistic cross-asset
correlation. This gates every scanner strategy run (proposal risk: "new scheme is
itself miscalibrated").
(Registry: item 9 closure; Phase: slice 1, blocking gate for slice 2+.)

#### Scenario: TIME_ALIGNED_JOINT holds nominal size

- GIVEN a correlated no-edge asset panel with realistic cross-asset correlation
- WHEN empirical size of `TIME_ALIGNED_JOINT` is measured
- THEN nominal alpha lies inside the Clopper-Pearson interval

#### Scenario: INDEPENDENT_PER_ASSET measurably fails

- GIVEN the same correlated no-edge asset panel
- WHEN empirical size of `INDEPENDENT_PER_ASSET` is measured
- THEN the rejection rate falls OUTSIDE the Clopper-Pearson interval, demonstrating the
  anti-conservative bias rather than asserting it
