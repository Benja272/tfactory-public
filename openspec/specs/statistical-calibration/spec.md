# Specification: Statistical Calibration Harness

New capability. Every requirement traces to the agreed registry
(`docs/STATISTICAL_AUDIT_REVIEW.md`) and to the phase that delivers it.

## Requirements

### Requirement: Null generators N1-N6

The harness MUST provide six typed, seeded null generators: N1 IID Gaussian log returns,
N2 IID Student-t (df=4), N3 GARCH(1,1)-t, N4 AR(1) with small rho, N5 stationary-block
resampled real returns (mean-centered), and N6 an M-strategy equicorrelated panel at
rho in {0, 0.5, 0.9}. N6 MUST draw one time index and apply it to all M series, so
cross-strategy dependence survives resampling.
(Registry: items 5, 9 rationale; Phase: P0, consumed by P7a.)

#### Scenario: Reproducible draw

- GIVEN a generator id and a seed
- WHEN the generator is invoked twice with the same seed
- THEN both draws are element-wise identical

#### Scenario: N6 preserves cross-strategy correlation

- GIVEN N6 configured with M=10 and rho=0.9
- WHEN a null panel is drawn
- THEN the measured average pairwise correlation of the panel is within Monte Carlo
  error of 0.9
- AND all M columns share the same resampled row indices

### Requirement: Clopper-Pearson size assertions at level 0.001

Size assertions MUST be expressed as "nominal alpha lies inside the Clopper-Pearson
interval of the observed rejection count", never as an absolute tolerance on the point
estimate. Each assertion MUST run at level 0.001 so a ~30-assertion suite carries roughly
3% whole-suite false-failure probability. Every reported rejection rate MUST be
accompanied by its Monte Carlo standard error.
(Registry: methodology section 0 self-defense rule; Phase: P0.)

#### Scenario: Correctly sized test passes

- GIVEN a test whose true level equals alpha
- WHEN empirical size is measured over n_sim replicates
- THEN alpha lies inside the Clopper-Pearson interval and the assertion passes

#### Scenario: Inflated test fails with a measured number

- GIVEN a test whose true level is 2x alpha
- WHEN empirical size is measured at the fast tier
- THEN the assertion fails AND the failure reports the measured size, its interval, and
  n_sim

### Requirement: P-value uniformity via Anderson-Darling

The harness MUST test p-value uniformity with Anderson-Darling rather than
Kolmogorov-Smirnov, and MUST treat the null p-value distribution as DISCRETE uniform on
{1/(m+1), ..., 1}. A point binomial check at alpha MUST accompany the global uniformity
test.
(Registry: item 1 evidence, Phipson-Smyth 2010; Phase: P0.)

#### Scenario: Discreteness is not mistaken for miscalibration

- GIVEN B=99 resamples under N1
- WHEN uniformity is assessed
- THEN the reference distribution is the discrete uniform on {1/100, ..., 1}
- AND the test does not fail solely because of the 1/(m+1) discretization

### Requirement: Exact-level resample counts

Calibration studies MUST choose B so that alpha*(B+1) is an integer (B in {99, 199, 999,
1999} at alpha=0.05) and MUST NOT use B=1000. The chosen B and its exact attained level
MUST be recorded in the calibration report.
(Registry: item 1 bonus; Phase: P0.)

#### Scenario: Fast tier uses an exactly level test

- GIVEN the `calibration_fast` tier at alpha=0.05
- WHEN a permutation study is configured
- THEN B=99 is used AND the report states the attained level is exactly 0.05

### Requirement: Two calibration tiers

The harness MUST expose exactly two tiers. `calibration_fast` MUST complete in CI in
under 60 seconds, use B=99, n_sim of about 200, and MUST state that it detects size
inflation of roughly 2x. `calibration_deep` MUST run on demand at n_sim >= 1420, MUST
state that it detects roughly 1.3x inflation, and MUST be reproducible from its recorded
seeds.
(Registry: implementation conditions; Phase: P0.)

#### Scenario: CI budget respected

- GIVEN the fast tier marker
- WHEN the calibration suite runs in CI
- THEN wall-clock time is under 60 seconds

#### Scenario: Deep tier reproducibility

- GIVEN a persisted `calibration_deep` report and its seeds
- WHEN the study is re-run from those seeds
- THEN every measured size is reproduced exactly

### Requirement: Estimator stability under n vs 4n

For any estimator suspected of not converging in the number of simulations, the harness
MUST measure it at n and at 4n and MUST require that the reported value does not move
beyond Monte Carlo error.
(Registry: item 4b; Phase: P0, gate of P6.)

#### Scenario: Non-convergent estimator is caught

- GIVEN an estimator defined as the maximum over simulated paths
- WHEN it is measured at n and 4n
- THEN the stability check FAILS and identifies the estimator as n-dependent

### Requirement: Typed calibration reports

Calibration results MUST be returned as typed objects, never dicts and never
`typing.Any`. Each report MUST carry at minimum: method under test, null generator id,
seed, n_sim, B, nominal alpha, measured size, its Clopper-Pearson interval, Monte Carlo
standard error, uniformity statistic, and the verdict (asserted or characterized).
(Registry: cross-cutting; project rule "no dicts, return typed objects"; Phase: P0.)

#### Scenario: Report is self-describing

- GIVEN any completed calibration study
- WHEN its report object is inspected
- THEN every field above is populated and the report states whether the null justified
  an assertion or only a characterization

### Requirement: Honest-null rule

The harness MUST assert size = alpha ONLY under nulls where exchangeability holds by
construction (N1, N2, N6). Under N3, N4, and N5 it MUST characterize and document the
distortion instead of asserting a level. A characterized distortion MUST NOT be reported
as a pass or a failure.
(Registry: R1, R8; Phase: P0.)

#### Scenario: GARCH null is characterized, not asserted

- GIVEN a variance-sensitive statistic calibrated under N3
- WHEN the study completes
- THEN the report records the measured distortion and its direction
- AND no size assertion is raised for that pairing

### Requirement: Null granularity measurement

The harness MUST measure the granularity of the permutation null at the project's real
OOS window sizes (60-150 bars) by counting distinct criterion values across B replicates.
When granularity is insufficient to support the reported resolution, the affected verdict
MUST degrade to NOT_VALIDATABLE rather than report a p-value.
(Registry: item 2 open sub-question, item 17; Phase: P0, gate of P4b.)

#### Scenario: Lumpy null degrades the verdict

- GIVEN OOS windows of 60 bars and B replicates
- WHEN the count of distinct criterion values cannot resolve alpha
- THEN the verdict is NOT_VALIDATABLE AND the measured granularity is recorded

### Requirement: Baselines B0 and B1

The change MUST record and persist two baselines: `B0` measured on the as-shipped
(non-causal) engine, and `B1` the same baseline re-measured on the causal engine. The
`B0 -> B1` delta MUST be reported as the isolated cost of the lookahead. `B1` MUST be the
reference for every later before/after comparison.
(Registry: item 10; Ratification decision 1; Phases: P0 for B0, P1 for B1.)

#### Scenario: Baseline pair is persisted

- GIVEN P1 has landed
- WHEN the calibration artifacts are inspected
- THEN both B0 and B1 exist as typed persisted reports
- AND the delta between them is reported as an attributable lookahead cost

#### Scenario: Later phases compare against B1

- GIVEN any phase after P1 producing before/after evidence
- WHEN its calibration pair is assembled
- THEN the "before" side is B1 or a later post-B1 measurement, never B0

### Requirement: Harness self-validation

Assertion primitives MUST be validated against closed-form ground truth (binomial
coverage for Clopper-Pearson, analytically known behavior under N1) BEFORE being used to
judge production code. Every fix MUST start from a RED harness assertion against
analytical ground truth, never against the embedded implementation.
(Registry: methodology self-defense rule; implementation condition 3; Phase: P0.)

#### Scenario: Primitive verified before use

- GIVEN the Clopper-Pearson assertion primitive
- WHEN it is exercised against a simulated binomial with known coverage
- THEN measured coverage matches the closed-form value within Monte Carlo error

#### Scenario: Fix that does not move size is rejected

- GIVEN a phase fix accompanied by its calibration pair
- WHEN measured size does not move toward alpha
- THEN the phase gate FAILS regardless of supporting literature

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
