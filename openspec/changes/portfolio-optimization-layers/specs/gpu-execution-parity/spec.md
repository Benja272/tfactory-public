# Specification: GPU Execution Parity

## Purpose

Batched execution on GPU for the panel Layer 1/2 grid search and permutation replicates,
with device gating, a semantically identical CPU fallback, and asserted numerical parity.
New capability. Only the NEW deterministic panel Layer 1/2 batch kernel is GPU-gated; the
six randomness-drawing engine sites stay CPU-only so that permutation and
bootstrap draws remain reproducible across hosts.

## Requirements

### Requirement: GPU execution is gated on device availability

The panel Layer 1/2 batch kernel MUST select GPU execution only when
`gpu_device_available()` returns true, and MUST draw all randomness (permutation indices,
seeds) on the CPU with numpy before any device transfer, so that the same seed produces the
same null on every host. No code path MAY perform an unguarded `import cupy`.
The six engine sites that draw randomness MUST stay pinned to CPU, each with the literal
`use_gpu=False` (pinned by the AST test in `tests/unit/test_panel_kernel.py:70-92`):
`walk_forward_layer.py:454` and `:1134` (BootstrapEngine), `wf_permutation_layer.py:368` and
`:689` (MonteCarloEngine), `permutation_layer.py:412` (single-asset) and `:677` (panel Layer 2's
own permutation engine) (MonteCarloEngine). Their GPU paths draw from `cp.random`, so enabling them
would change the null on a GPU host and break the byte-identical single-asset regression.
(Design: §7, Contradiction G1, resolved 2026-09-22; an earlier note.)

#### Scenario: No GPU present

- GIVEN a host with no usable GPU device
- WHEN the panel Layer 1/2 batch kernel executes
- THEN it runs on CPU and no cupy import is attempted

#### Scenario: GPU present is used

- GIVEN `gpu_device_available()` returns true
- WHEN the panel Layer 1/2 batch kernel executes
- THEN it dispatches to the GPU path
- AND its permutation draws are identical to the CPU run with the same seed

#### Scenario: Randomness-drawing engine sites stay on CPU

- GIVEN `gpu_device_available()` returns true
- WHEN any of the six pinned engine sites runs
- THEN it executes on CPU and its null matches a CPU-only host bit-for-bit

### Requirement: CPU fallback is semantically identical, with asserted parity

The CPU fallback MUST implement the same batching semantics as the GPU path (same
per-(asset, θ) signal computation, same per-segment reduction, same aggregation
formula). CPU and GPU outputs MUST be asserted numerically equal, within floating-point
tolerance, on every batched path before it ships.
(Design: an earlier note risk "GPU/CPU divergence".)

#### Scenario: Parity holds on the panel grid

- GIVEN the same panel dataset and parameter grid run once on CPU and once on GPU
- WHEN the two objective-value matrices are compared
- THEN they agree within floating-point tolerance for every grid column

### Requirement: Cumulative log sums use float64 on GPU

Any cumulative sum of log returns computed on GPU MUST accumulate in float64.
(Design: an earlier note trap list — float64 in cumulative sums accumulated on GPU.)

#### Scenario: Long series does not lose precision

- GIVEN a GPU-batched cumulative log-return sum over a multi-year series
- WHEN it is compared to the CPU float64 result
- THEN the two agree within float64 rounding error, not float32 error

### Requirement: Sequential stopping is allowed; null-side grid shrinking is not

Besag-Clifford sequential stopping of permutation replicates MAY be used, provided the
returned p-value is the valid Besag-Clifford estimate (`besag_clifford_p_value`, `src/simulation/resampling.py`):
- STOPPED: the h-th valid exceedance occurs at attempted replicate L within the planned R. Then
  `p = h / L_valid`, where `L_valid` is the number of valid (finite) replicates among the first L.
  Invalid replicates leave the denominator but still count in `n_attempted` for the attrition
  guard, which is evaluated over the first L attempted replicates. The zero-variance null guard is
  skipped on a stopped prefix, since h exceedances already prove the null is not collapsed (D-007).
- NOT STOPPED after all R: the existing fixed-R estimator `resampling_p_value`,
  `p = (b + 1) / (m + 1)` with b valid exceedances among m valid replicates. Shrinking the parameter grid
evaluated INSIDE the null distribution MUST NOT be used, because it would bias the null
relative to the observed statistic's full-grid search.
(Design: an earlier note — shrinking the grid only inside the null is illegitimate.)

#### Scenario: Early stopping preserves validity

- GIVEN a replicate loop using Besag-Clifford stopping
- WHEN it stops early
- THEN the reported p-value is `h / L_valid` and, when it does not stop, the fixed-R
  `(b + 1) / (m + 1)` of `resampling_p_value` (`tests/unit/test_resampling_primitive.py:112-200`)

#### Scenario: Grid shrinking inside the null is rejected

- GIVEN a null-replicate optimizer call
- WHEN its grid is inspected
- THEN it is the same full grid used for the observed statistic, never a reduced one

### Requirement: Panel scoring refuses positions outside {-1, 0, 1}

The panel kernel carries positions as int8. Panel scoring MUST raise `ValueError` when any
resolved position is outside {-1, 0, 1} (fractional or NaN) instead of casting it silently.
(Decision: D-007; `src/core/panel_grid_evaluator.py:200-210`.)

#### Scenario: A fractional position is refused

- GIVEN a position matrix holding 0.5
- WHEN it is scored through `score_replicate_batch`
- THEN `ValueError` is raised naming `{-1, 0, 1}`
  (`tests/unit/test_panel_kernel.py:400`)
