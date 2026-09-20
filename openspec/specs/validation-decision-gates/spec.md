# Specification: Validation Decision Gates

New capability. Covers the corrected level and semantics of every decision gate. Each
requirement names its registry item and delivering phase.

## Requirements

### Requirement: Single resampling p-value primitive

All resampling p-values MUST come from one primitive implementing `(b+1)/(m+1)` for the
three alternatives (greater, less, two-sided). Call sites MUST NOT recompute the formula
inline. A p-value of exactly 0.0 MUST be unreachable.
(Registry: item 1, Phipson-Smyth 2010; Phase: P2.)

#### Scenario: Floor is respected

- GIVEN m valid resamples and none more extreme than the observed statistic
- WHEN the p-value is computed
- THEN it equals `1/(m+1)`, never 0.0

#### Scenario: Reintroducing b/m turns CI red

- GIVEN a call site that bypasses the primitive with `b/m`
- WHEN the fast calibration tier runs
- THEN the size/uniformity assertion for that test FAILS

### Requirement: Failed replicates are excluded, never filled

Failed replicates MUST be excluded from the null distribution and the denominator reduced:
`p = (n_better + 1)/(n_valid + 1)`. A value of `0.0` MUST NEVER be inserted into a null
distribution. The NOT_VALIDATABLE guard MUST measure the failure fraction over the
ATTEMPTED replicates, not over the valid ones.
(Registry: item 16; Phase: P2.)

#### Scenario: Sparse evidence cannot claim significance

- GIVEN 15 valid replicates
- WHEN the p-value is computed
- THEN the smallest attainable p-value is 0.0625, which cannot clear alpha=0.05

#### Scenario: Majority failure is not validatable

- GIVEN more than 50% of attempted replicates failed
- WHEN the verdict is produced
- THEN it is NOT_VALIDATABLE and the attempted/valid counts are reported

### Requirement: Layer 4 emits exactly one pooled OOS verdict

Layer 4 MUST produce a single formal verdict: permute bars WITHIN each OOS window with
that window's parameters fixed, stitch the windows, compute the criterion on the
CONCATENATED OOS stream, and derive one p-value from the primitive. Per-window p-values,
composite gates such as `significance_rate > 0.5 AND mean_p_value < alpha`, and p-value
combination functions MUST be removed.
(Registry: items 2 and 3, Masters FACTORY.CPP pooled criterion, Ojala-Garriga JMLR 2010
Test 2; Phase: P4b.)

#### Scenario: One verdict, measured level

- GIVEN a walk-forward run with K windows
- WHEN Layer 4 completes
- THEN exactly one p-value and one verdict are emitted for the pooled OOS stream
- AND no per-window gate is evaluated

#### Scenario: Level is measured, not assumed

- GIVEN the pooled verdict under N1
- WHEN calibration measures its empirical size
- THEN alpha lies inside the Clopper-Pearson interval at the deep tier

### Requirement: Null replicates receive real, unpermuted warm-up

Each permuted window MUST be preceded by the REAL, unpermuted, unscored warm-up bars used
purely as indicator context, so a null replicate trades the same number of bars as the
observed run. Observed and null MUST differ ONLY in the intra-window OOS arrangement.
(Registry: item 11; Masters FACTORY.CPP identical-pipeline rule; Phase: P4a.)

#### Scenario: Warm-up symmetry

- GIVEN an OOS window of 60 bars and an indicator lookback of 20
- WHEN a null replicate is scored
- THEN it trades the same 60 bars as the observed run, with no NaN-dead prefix

#### Scenario: Warm-up is context, not evidence

- GIVEN the prepended warm-up bars
- WHEN the criterion is computed
- THEN no warm-up bar contributes to the score, and no warm-up bar is permuted

### Requirement: Permutation basis at the last training bar

The permutation basis MUST be anchored at the LAST TRAINING bar so the first permuted
change IS the first OOS change. The training-to-OOS transition bar MUST be scored
symmetrically on the observed side (Layer 3) and the null side (Layer 4). Position
continuity across folds MUST come from the warm-up slice, not from a separate inheritance
mechanism.
(Registry: item 19, PRICE_PERMUTE.CPP:41-47; Phase: P4a.)

#### Scenario: Boundary bar is not silently dropped

- GIVEN 10 folds of 60 OOS bars
- WHEN the OOS record is assembled
- THEN the training-to-OOS transition change is scored in every fold, on both observed
  and null sides

### Requirement: Independent permutation draws per window

Permutation indices MUST be drawn INDEPENDENTLY per window, with a deterministic seed
derived from the triple `(random_state, period_idx, perm_idx)`. Dead per-period seeding
that is later overwritten MUST be removed.
(Registry: item 17; rationale: maximizes the permutation space as the product of
per-window factorials, mitigating Masters' small-fold warning; Phase: P4a.)

#### Scenario: Replicate b differs across windows

- GIVEN replicate index b and two windows of equal length
- WHEN their permutation index arrays are compared
- THEN the arrays differ

#### Scenario: Determinism preserved

- GIVEN the same `(random_state, period_idx, perm_idx)`
- WHEN the draw is repeated
- THEN the index array is identical

### Requirement: Layer 3 is a descriptive panel, not a gate

Layer 3 MUST stop emitting formal decisions: `ttest_1samp` and `levene` MUST be removed as
gates. It MUST report an operational simulation plus a descriptive consistency panel
(fraction of positive windows, worst window, dispersion, sign test as an informative
indicator). The validation summary MUST read as "4 formal gates + 1 descriptive
consistency panel" and Layer 3 MUST show no PASS/FAIL badge.
(Registry: items 2 and 3; Ratification decision 4; Phase: P4b, rendered in P11.)

#### Scenario: No formal verdict from Layer 3

- GIVEN a completed validation run
- WHEN the Layer 3 result is inspected
- THEN it carries no PASS/FAIL verdict and contributes no gate to the overall outcome

#### Scenario: Summary wording

- GIVEN the validation summary
- WHEN the gate count is rendered
- THEN it states 4 formal gates plus 1 descriptive consistency panel

**Deferred to design**: the exact indicator set and thresholds of the descriptive panel
(the "Eje B" panel), including whether the sign test is promoted to a simulation-calibrated
gate later.

### Requirement: Autocorrelation pre-flight ladder

Before any permutation or bootstrap, the series to be resampled MUST pass an
autocorrelation pre-flight (Ljung-Box) with three outcomes:
(1) not significant -> proceed AND report the check result as positive evidence of
legality; (2) significant -> escalate automatically to block permutation
(`preserve_trend`) with a Politis-White block length plus a prominent warning;
(3) significant and blocks not applicable -> verdict NOT_VALIDATABLE. A test known to be
illegal MUST NEVER be run and its p-value reported. `MonteCarloResult.autocorrelation`
MUST be populated.
(Registry: item 13; Masters p. 13/18; Phase: P3.)

#### Scenario: Clean series proceeds with evidence

- GIVEN daily log returns with no significant serial correlation
- WHEN the pre-flight runs
- THEN the permutation proceeds AND the check result is recorded on the layer result

#### Scenario: Serial correlation escalates

- GIVEN a series with significant Ljung-Box autocorrelation
- WHEN the pre-flight runs
- THEN block permutation with a Politis-White block length is used and a warning is
  attached

#### Scenario: Short series cannot be blocked

- GIVEN significant autocorrelation and a series too short for usable blocks
- WHEN the pre-flight runs
- THEN the verdict is NOT_VALIDATABLE and no p-value is reported

**Deferred to design**: the applicability criterion that separates ladder tier 2 from
tier 3 (minimum usable block count for a given series length).

### Requirement: Single block-length provider

Block length MUST come from one Politis-White provider used by every resampling path,
including the stationary bootstrap path that currently uses a flat `max(3, 0.1n)`. The
provider MUST be verified to include the Patton, Politis & White (2009) correction.
(Registry: item 8; Phase: P3.)

#### Scenario: Stationary path uses the automatic rule

- GIVEN n=2000 observations and the stationary bootstrap
- WHEN the block length is selected
- THEN it comes from the Politis-White provider, not from a flat 0.1n rule

### Requirement: Independent gap permutation pass

OHLC bar permutation MUST use two independent Fisher-Yates passes: one for the intrabar
group (high/low/close relative to open) and a separate one for gaps.
(Registry: item 18, PRICE_PERMUTE.CPP:329-362; Phase: P3.)

#### Scenario: Gap draw is independent

- GIVEN a permuted OHLC batch
- WHEN the gap ordering and the intrabar ordering are compared
- THEN they are drawn from independent passes

#### Scenario: Close-only strategies are unaffected

- GIVEN a close-only strategy
- WHEN the two-pass permutation is applied
- THEN close-to-close returns remain a valid single-price permutation null

### Requirement: Structure-preserving monkey test with one scoring path

The monkey null MUST take the strategy's REAL position series (direction, duration and gap
blocks) and randomize only PLACEMENT. Every monkey MUST match the strategy's n_trades,
durations, long/short mix, and fraction of time in market. Monkey positions MUST be scored
through the real pipeline (`run_backtest` + `extract_trades`) with the same costs,
alignment and return definition as the observed statistic. Observed and null MUST NOT have
separate scoring paths.
(Registry: item 12, measured 2.89x scale mismatch; Phase: P5.)

#### Scenario: Structure is matched

- GIVEN an observed run with 12 trades, a given duration profile and 40% time in market
- WHEN a monkey replicate is generated
- THEN it has 12 trades, the same duration multiset, the same long/short mix and 40% time
  in market

#### Scenario: One scoring path

- GIVEN the observed statistic and any monkey statistic
- WHEN their provenance is inspected
- THEN both were produced by the same scoring function on the same declared return series

**Deferred to design**: the placement randomization algorithm (circular rotation versus
non-overlapping block offset) and the harness-sized monkey count.

### Requirement: Position sizing sampling and estimators

Layer 5 drawdown/ruin simulation MUST sample sequences WITH replacement (`n^q` sequences,
per Vince eq. 5.04/5.05), MUST report a high quantile (p99) instead of the maximum over
paths, and MUST size `n_sims` per target estimator (proportion formula for ruin risk,
quantile-precision criterion for CAR). No reported Layer 5 number may move materially
between n and 4n simulations.
(Registry: item 4a/4b/4c, book verified; Phase: P6.)

#### Scenario: Repeated losses are reachable

- GIVEN a set of trade outcomes
- WHEN sequences are sampled
- THEN sequences that repeat the same losing outcome are generated, and terminal equity
  varies across paths

#### Scenario: Stability under 4n

- GIVEN the Layer 5 report at n simulations
- WHEN it is recomputed at 4n
- THEN every reported number is stable within Monte Carlo error

### Requirement: Closed-form geometric sojourn null for regime persistence

Regime-persistence testing MUST use the HMM's own parametric null: the closed-form
survival function `P(D >= d) = p_ii^(d-1)` as the primary number, reported alongside the
anti-selection context `P(max of n regimes >= d) = 1 - (1 - S(d))^n`. Bootstrapping an
extreme order statistic MUST be removed. The existing descriptive percentile rank is
retained.
(Registry: item 14; Phase: P8.)

#### Scenario: Unprecedented duration is graded, not zeroed

- GIVEN an observed regime duration longer than any historical duration
- WHEN persistence is tested
- THEN a finite, graded probability is reported instead of a mechanical p = 0.0

#### Scenario: Selection context accompanies the number

- GIVEN n observed regimes
- WHEN the persistence result is reported
- THEN both the single-regime survival and the max-of-n probability are present

### Requirement: Shared row indices in every null generator

All three multiple-testing null generators (permute, residual bootstrap, block bootstrap)
MUST draw row indices ONCE and apply them to every strategy column. The dual code path
that switches generator by problem size MUST be removed, so results do not depend on how
many strategies are passed.
(Registry: items 5 and 15.1; Anderson 2001, Romano-Tirlea 2022, White 2000, Hansen 2005,
Fama-French 2010; Phase: P7a.)

#### Scenario: Cross-strategy dependence survives

- GIVEN M correlated strategies
- WHEN a null panel is generated by any of the three variants
- THEN all columns share one resampled row index vector

#### Scenario: Same analysis, any problem size

- GIVEN the same strategies analyzed below and above the former 5000-element threshold
- WHEN results are compared
- THEN one code path produced both, with no statistically distinct behavior

#### Scenario: Power recovered under correlation

- GIVEN N6 at rho >= 0.5
- WHEN Romano-Wolf is calibrated
- THEN empirical FWER <= alpha AND power strictly exceeds Bonferroni

### Requirement: Romano-Wolf procedure fidelity

Romano-Wolf MUST use studentized statistics with null statistics centered on the ORIGINAL
estimate (Clarke-Romano-Wolf Eq. 4-5), MUST emit adjusted p-values with enforced
monotonicity via cummax (Algorithm 4.2), MUST report `critical_values` completely or as
explicit NaN for untested hypotheses (never a silent 0.0), and `_estimate_power` MUST
measure rejection under INJECTED ALTERNATIVES, not under null draws.
(Registry: items 6, 15.2, 15.3, 15.4; Phase: P7b.)

#### Scenario: Adjusted p-values are monotone

- GIVEN a step-down run with S hypotheses
- WHEN adjusted p-values are returned
- THEN they are non-decreasing in the step order

#### Scenario: Power means power

- GIVEN injected alternatives of known effect size
- WHEN `_estimate_power` runs
- THEN it reports the rejection rate under those alternatives, and size is reported
  separately

#### Scenario: No silent zeros

- GIVEN a step-down that terminates early
- WHEN `critical_values` are inspected
- THEN untested hypotheses carry explicit NaN, not 0.0

### Requirement: Westfall-Young is a true maxT procedure

The Gaussian copula over p-values with a fabricated flat off-diagonal correlation MUST be
replaced by a true maxT procedure over the shared-index null of the requirement above.
(Registry: item 7, Westfall & Young 1993; Phase: P7b.)

#### Scenario: No fabricated correlation

- GIVEN a Westfall-Young run
- WHEN its null construction is inspected
- THEN the null comes from resampled data with shared row indices, and no correlation
  value is assumed

### Requirement: Layer 2 replicates use the original search procedure

Layer 2 null replicates MUST run the SAME search procedure and the SAME budget as the
original run, including Bayesian and hybrid optimizers. A replicate MUST NOT substitute a
cheaper or different search.
(Registry: item 2 reporting requirement, Masters MCPT_TRN.CPP; Phase: P9.)

#### Scenario: Bayesian search is mirrored

- GIVEN an original run optimized with the hybrid Bayesian optimizer at a given budget
- WHEN a null replicate is executed
- THEN it uses the same optimizer and the same budget

### Requirement: Trend/bias/skill decomposition in Layer 2

Layer 2 MUST report the decomposition of total return into market drift, optimization
bias, and skill, using the empirical `E[max]` already produced by the replicates it runs.
(Registry: improvement M5; Phase: P9, rendered in P11.)

#### Scenario: Decomposition is reported

- GIVEN a completed Layer 2 run
- WHEN its result is inspected
- THEN drift, optimization bias and skill components are present and sum to the total

### Requirement: Deflated performance reporting

The system MUST report PSR and the Deflated Sharpe Ratio next to the raw Sharpe, using a
non-annualized SR and an `N_eff` MEASURED from the real correlation structure of the
parameter grid. `N_eff` MUST NEVER be assumed. Skew and kurtosis inputs MUST be available
in metrics.
(Registry: improvements M1 and M4; Phase: P10.)

#### Scenario: N_eff is measured

- GIVEN an optimization over a grid with correlated neighbours
- WHEN DSR is computed
- THEN `N_eff` is derived from the measured grid correlation and is reported alongside the
  raw trial count

#### Scenario: Correlated grid is not over-deflated

- GIVEN a grid whose neighbours are highly correlated
- WHEN DSR is computed with measured `N_eff`
- THEN the deflation is strictly weaker than deflation by the raw N

**Deferred to design**: the exact `N_eff` estimator (for example correlation-eigenvalue
based versus effective-number-of-independent-tests formulations).

### Requirement: MinBTL is conditional on primary-source verification

The MinBTL pre-flight MUST NOT be implemented unless its formula is verified against the
primary source. If implemented it MUST be a WARNING only, never a gate, and MUST use the
raw N as a conservative bound until a measured `N_eff` is available.
(Registry: improvement M3, R9; Phase: P10 if and only if the source is obtained.)

#### Scenario: No primary source, no code

- GIVEN the MinBTL primary source has not been obtained
- WHEN P10 is implemented
- THEN no MinBTL computation ships, and the omission is recorded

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
