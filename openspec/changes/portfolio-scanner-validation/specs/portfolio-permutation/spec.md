# Specification: Portfolio Permutation

New capability. Permutation group semantics over a T×N asset panel: scheme selection,
shared index generation, shared blocks, per-window draw independence. Generalizes the
single-series permutation primitive without changing it.

## Requirements

### Requirement: PermutationScheme is an explicit, defaulted config field

The system MUST define a `PermutationScheme` enum with exactly three members:
`TIME_ALIGNED_JOINT` (default for every aggregate statistic), `INDEPENDENT_PER_ASSET`
(opt-in only), `CROSS_SECTIONAL_LABELS` (reserved). The scheme MUST be an explicit
config field and MUST NEVER be inferred from data.
(Decision: item 9; Phase: slice 1.)

#### Scenario: Default is the joint scheme

- GIVEN a portfolio permutation batch is generated with no scheme specified
- WHEN the config is validated
- THEN `TIME_ALIGNED_JOINT` is selected, not inferred silently

#### Scenario: Cross-sectional labels is not implemented

- GIVEN `CROSS_SECTIONAL_LABELS` is selected
- WHEN a batch is requested
- THEN `NotImplementedError` is raised

### Requirement: TIME_ALIGNED_JOINT draws one time index for all assets

Under `TIME_ALIGNED_JOINT`, the `MultiMarketOHLC` overload of
`generate_permutation_batch` MUST draw permutation indices ONCE and apply them to every
asset column, preserving cross-asset covariance exactly. `preserve_trend` block
boundaries MUST also be the SAME across assets.
(Decision: item 9; Phase: slice 1.)

#### Scenario: One draw, all columns

- GIVEN N assets and a replicate index b
- WHEN the batch is generated under `TIME_ALIGNED_JOINT`
- THEN all N asset columns carry the identical permutation index array for replicate b

### Requirement: INDEPENDENT_PER_ASSET requires explicit documented opt-in

`INDEPENDENT_PER_ASSET` MUST draw a separate index per asset and MUST require an
explicit config opt-in that states validity holds only under cross-asset independence.
It MUST NOT be silently substituted for the default.
(Decision: item 9; Phase: slice 1.)

#### Scenario: Opt-in is explicit

- GIVEN a caller wants `INDEPENDENT_PER_ASSET`
- WHEN the config is constructed
- THEN the scheme must be set explicitly, and the resulting config carries the
  documented independence-assumption caveat

### Requirement: Draws are independent per window, shared across assets within it

Permutation indices for the panel MUST be drawn independently per window, seeded from
`(random_state, period_idx, perm_idx)`, and the SAME draw MUST apply to every asset
within that window and replicate. This pairing is the whole portfolio generalization.
(Decision: items 17 + 9; Phase: slice 3.)

#### Scenario: Shared within window, different across windows

- GIVEN two windows of equal length and N assets
- WHEN their index arrays are compared
- THEN all N assets share one array within a window, and the arrays differ between
  windows

#### Scenario: Determinism preserved

- GIVEN the same `(random_state, period_idx, perm_idx)` triple
- WHEN the draw is repeated
- THEN the index array is identical
