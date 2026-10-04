# Delta for Validation Decision Gates

## ADDED Requirements

### Requirement: Panel Layer 2 replicates re-run the grid search procedure (panel DG17)

Panel Layer 2 null replicates MUST generate joint (`TIME_ALIGNED_JOINT`) permutations and
re-run the SAME Panel L1 grid search on each replicate, comparing the max_θ metric
statistic. `resampling_p_value`, the `MAX_INVALID_PERMUTATION_FRACTION` attrition guard,
and the degenerate-null guard MUST be reused as-is. One permutation draw MUST be shared
across every asset AND every grid column within a replicate; a replicate is invalid ONLY when the
portfolio-wide min-trades gate leaves zero admissible grid columns (there is no per-asset
gate), and an invalid replicate MUST count against the attrition floor (D-005). Argmax ties MUST be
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

- GIVEN a replicate where the portfolio-wide min-trades gate leaves zero admissible grid
  columns
- WHEN the attrition fraction is computed
- THEN that replicate is NaN and counts as invalid toward `MAX_INVALID_PERMUTATION_FRACTION`
  (pinned by `tests/unit/test_permutation_layer.py:284`; D-005)

#### Scenario: A gated single asset does not invalidate the replicate

- GIVEN a replicate where at least one grid column is admissible under the portfolio-wide
  min-trades gate
- WHEN the replicate statistic is computed
- THEN the replicate is valid and its statistic is the max over the admissible columns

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

### Requirement: Panel Layer 2 verdicts do not depend on the host (near-tie CPU re-score)

When Panel Layer 2 scores a replicate batch on a device, every replicate whose device
statistic lies within `1e-12 * max(1, |observed|)` of the observed statistic MUST be re-scored
on the CPU before the exceedance comparison, so the p-value equals the CPU-only host's.
The guarantee relies on the measured GPU/CPU parity bound (max observed 1.9e-15); that bound
is re-verified only where a device is present, because the parity tests skip on CPU-only CI.
(Decision: D-007; Design: §7.)

#### Scenario: Near-tie replicates are re-scored on CPU

- GIVEN a device-scored replicate whose max is within the tolerance of the observed statistic
- WHEN the exceedance decision is made
- THEN that replicate carries the CPU-scored evaluation and replicates far from the observed
  statistic keep their device evaluation
  (`tests/unit/test_permutation_layer.py:749`, `_cpu_rescored_near_observed`)

### Requirement: Panel Layer 4 null replicates are stitched in the observed markets' space

Each Panel Layer 4 null replicate MUST be stitched onto the observed warm-up and prior bars
in the observed market's own space (log or price). The engine returns log-space replicates;
converting them to price space unconditionally puts a level jump at the junction on a
log-space universe, so the layer could never reject. This corrects a defect that predates
this change (commit 60724df; D-006); the single-asset path is byte-identical.

#### Scenario: Replicates telescope to the observed total in either space

- GIVEN a panel held long through every warm-up and OOS bar, on a log-space or a price-space
  universe
- WHEN null replicates are stitched
- THEN every replicate's pooled total equals the observed pooled total
  (`tests/unit/test_wf_permutation_layer.py`, `TestPanelNullReplicateSpace`)
