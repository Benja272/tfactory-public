# Specification: GPU Execution Parity

## Purpose

Batched execution on GPU for the panel Layer 1/2 grid search and permutation replicates,
with device gating, a semantically identical CPU fallback, and asserted numerical parity.
New capability. Only the NEW deterministic panel Layer 1/2 batch kernel is GPU-gated; the
four pre-existing randomness-drawing engine sites stay CPU-only so that permutation and
bootstrap draws remain reproducible across hosts.

## Requirements

### Requirement: GPU execution is gated on device availability

The panel Layer 1/2 batch kernel MUST select GPU execution only when
`gpu_device_available()` returns true, and MUST draw all randomness (permutation indices,
seeds) on the CPU with numpy before any device transfer, so that the same seed produces the
same null on every host. No code path MAY perform an unguarded `import cupy`.
The four pre-existing engine sites that draw randomness (`walk_forward_layer.py` BootstrapEngine
call, the two `wf_permutation_layer.py` MonteCarloEngine calls, and the `permutation_layer.py`
MonteCarloEngine call) MUST stay pinned to CPU: their GPU paths draw from `cp.random`, so
enabling them would change the null on a GPU host and break the byte-identical single-asset
regression.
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
- WHEN any of the four pre-existing engine sites runs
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
returned p-value remains a valid `(b+1)/(m+1)` estimate. Shrinking the parameter grid
evaluated INSIDE the null distribution MUST NOT be used, because it would bias the null
relative to the observed statistic's full-grid search.
(Design: an earlier note — shrinking the grid only inside the null is illegitimate.)

#### Scenario: Early stopping preserves validity

- GIVEN a replicate loop using Besag-Clifford stopping
- WHEN it stops early
- THEN the reported p-value is still a valid resampling p-value from the primitive

#### Scenario: Grid shrinking inside the null is rejected

- GIVEN a null-replicate optimizer call
- WHEN its grid is inspected
- THEN it is the same full grid used for the observed statistic, never a reduced one
