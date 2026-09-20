# Delta for Validation Decision Gates

Generalizes the existing single-series pooled Layer 4 verdict ("Layer 4 emits exactly
one pooled OOS verdict") to a T×N asset panel, and moves the min-trades gate to
portfolio-wide counting. The single-asset requirement and its scenarios are unchanged.

## ADDED Requirements

### Requirement: Layer 4 emits exactly one pooled OOS verdict over the portfolio panel

For a portfolio run, Layer 4 MUST permute WITHIN each OOS window with rows shared
across every asset in that window (same draw applied to all N columns — see
`portfolio-permutation`), stitch the windows, compute the criterion on the
CONCATENATED PORTFOLIO stream, and derive exactly ONE p-value from the existing
`(b+1)/(m+1)` primitive. No per-asset p-value, no per-window p-value, and no composite
gate MUST exist in the portfolio path.
(Registry: items 2, 3, 9, 17; generalizes the existing single-series requirement;
Phase: slice 3.)

#### Scenario: One verdict for N assets and K windows

- GIVEN a portfolio walk-forward run with N assets and K windows
- WHEN Layer 4 completes
- THEN exactly one p-value and one verdict are emitted, and no per-asset or per-window
  gate is evaluated

#### Scenario: The gate does not compute per-asset draws

- GIVEN a completed portfolio Layer 4 replicate
- WHEN its permutation draw is inspected per window
- THEN the same index array was applied to every asset in that window

### Requirement: Min-trades gate counts PER_TRADE observations portfolio-wide

The min-trades gate (`optimization.py:34`) MUST be evaluated on `PER_TRADE`
observations counted PORTFOLIO-WIDE across the declared universe, never per asset and
never on bar counts.
(Decision: proposal Scope — aggregation and series typing; Affected Areas —
`optimization.py:34`; Phase: slice 3.)

#### Scenario: Aggregate count clears a gate no single asset clears

- GIVEN 26 assets each producing ~5 trades/yr, none individually clearing the
  single-asset min-trades floor
- WHEN the portfolio-wide `PER_TRADE` count is evaluated
- THEN the gate is evaluated against the pooled count, and passes if that pooled count
  clears the floor
