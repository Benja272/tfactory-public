# Delta for Validation Decision Gates

## ADDED Requirements

### Requirement: Panel Layer 2 replicates re-run the grid search procedure (panel DG17)

Panel Layer 2 null replicates MUST generate joint (`TIME_ALIGNED_JOINT`) permutations and
re-run the SAME Panel L1 grid search on each replicate, comparing the max_θ metric
statistic. `resampling_p_value`, the `MAX_INVALID_PERMUTATION_FRACTION` attrition guard,
and the degenerate-null guard MUST be reused as-is. One permutation draw MUST be shared
across every asset AND every grid column within a replicate; a replicate invalidated by
the panel min-trades gate MUST count against the attrition floor. Argmax ties MUST be
resolved by one deterministic, documented rule, never by incidental grid iteration order.
(Registry: panel analogue of DG17; Design: an earlier note trap list.)

#### Scenario: Same procedure as the observed run

- GIVEN an observed Panel L1 run over a grid of P parameter combinations
- WHEN a Layer 2 null replicate is generated
- THEN it re-runs the grid search over the same P combinations

#### Scenario: One shared draw per replicate

- GIVEN a replicate with N assets and P grid columns
- WHEN its permutation index array is inspected
- THEN the same array was applied to every asset and every grid column

#### Scenario: Min-trades invalidation counts against attrition

- GIVEN a replicate where the panel min-trades gate invalidates one asset's column
- WHEN the attrition fraction is computed
- THEN that replicate counts as invalid toward `MAX_INVALID_PERMUTATION_FRACTION`

#### Scenario: Tie-break is deterministic

- GIVEN two grid columns tied at the max_θ metric
- WHEN the winner is selected
- THEN the same documented rule picks the same winner on repeated runs, independent of
  grid iteration order

### Requirement: Panel causality guard rejects non-causal signals

The panel path MUST run a 1-bar-extension causality guard per window: extend the warm
slice by one bar, re-run `resolve_universe_positions`, and compare per asset. A mismatch
MUST raise `PanelCausalityViolationError`.
(Registry: panel analogue of the single-asset 1-bar-extension guard; Design: an earlier note.)

#### Scenario: Causal strategy passes

- GIVEN a strategy whose signal at bar t depends only on bars ≤ t
- WHEN the panel causality guard runs
- THEN no error is raised

#### Scenario: Non-causal strategy is rejected

- GIVEN a deliberately non-causal test strategy
- WHEN the panel causality guard runs
- THEN `PanelCausalityViolationError` is raised

### Requirement: Panel Layer 4 remains conditional on per-window θ̂_w

Panel Layer 4 MUST NOT re-select parameters inside its replicates. Its verdict is
conditional on the θ̂_w each window's Layer 3 already selected on that window's TRAIN
slice.
(Design: an earlier note orchestrator gate note; supersedes any single-parameter-set reading.)

#### Scenario: No re-selection inside replicates

- GIVEN a Layer 4 replicate for window w
- WHEN its criterion is computed
- THEN θ̂_w is held fixed and no optimizer call happens inside the replicate loop
