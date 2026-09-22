# Delta for Parameter Scope Declaration

## ADDED Requirements

### Requirement: Per-asset scope rejection applies to the batched grid path

The PS1 per-asset parameter scope rejection (`PanelObjective._reject_per_asset_scope`)
MUST be enforced on the batched Panel L1 grid path, not only on single-parameter-set
`PanelObjective.evaluate` calls.
(Decision: item 9; explore.md — "PS1 must be reused for the batched path".)

#### Scenario: Batched grid also rejects per-asset overrides

- GIVEN a batched Panel L1 grid search configured with a per-asset parameter override
- WHEN the grid search validates its config
- THEN it is rejected the same way a single-evaluation call would be rejected
