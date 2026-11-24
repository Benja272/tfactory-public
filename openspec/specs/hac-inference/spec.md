# HAC Inference Specification

## Purpose

Newey-West standard error, Kiefer-Vogelsang fixed-b critical value, and a weekly precision-weighted statistic, in `src/simulation/hac_inference.py`. Slice 1, unit F.

## Requirements

### Requirement: Newey-West standard error

The system MUST compute the NW SE with Bartlett weights at a given lag, returning a typed result, and MUST be the single implementation.

#### Scenario: Hand fixture

- GIVEN `x = [1, 3, -2, 4, 0, 2, -1, 5]`
- WHEN the NW(4) SE is computed
- THEN mean = 1.5, `SE = sqrt(13/80)` and `t = sqrt(180/13)` within 1e-12
- AND with lags 0, `SE = sqrt(42/64)`

#### Scenario: Invalid inputs

- GIVEN `lags >= n`, or a constant series (zero long-run variance)
- WHEN the SE is computed
- THEN a typed error (`HACInputError`) is raised, with no clipping

### Requirement: Fixed-b critical value, one-sided 0.025 only

The system MUST return the fixed-b critical value at one-sided alpha 0.025 for `b = bandwidth / n`. Any other alpha MUST raise a typed error.

#### Scenario: Check values

- GIVEN b = 5/n (NW(L) uses bandwidth L + 1) and `cv = 1.9600 + 2.9694 b + 0.4160 b^2 - 0.5324 b^3`
- WHEN n = 25, 27 and 44
- THEN the values are 2.5662608, 2.5207739 and 2.3020225 (checked against the polynomial at 1e-12)
- AND they match 2.566, 2.521 and 2.302 within 5e-4
- AND `b` outside `(0, 1]` raises `HACInputError`

#### Scenario: Other alpha

- GIVEN alpha = 0.05
- WHEN a critical value is requested
- THEN the typed error is raised

### Requirement: Weekly precision-weighted statistic

With week means `ybar_w` over `n_w` days: `mu = sum(n_w ybar_w) / sum(n_w)`, `z_w = n_w (ybar_w - mu) / mean(n)`, and `t = mu / NW SE(z_w)`.

#### Scenario: Hand fixture

- GIVEN `n_w = [2, 4, 4, 4, 4, 4, 5, 5]` and `ybar = [-0.75, 1.75, -3.25, 2.75, -1.25, 0.75, -1.75, 3.05]`
- WHEN the statistic is computed with NW(4)
- THEN `mu = 0.25`, `z = [-0.5, 1.5, -3.5, 2.5, -1.5, 0.5, -2.5, 3.5]` and `t = sqrt(5/13)` within 1e-12

#### Scenario: Equal weeks

- GIVEN all `n_w` equal (5)
- WHEN computed on the same `ybar`
- THEN `mu` equals the plain mean of `ybar_w` (0.1625)

#### Scenario: Invalid days are dropped, not zeroed

- GIVEN daily values with a validity mask over W-SUN weeks
- WHEN weekly means are built
- THEN only valid days count toward each week, and a week with no valid day is dropped

### Requirement: No df = n - 1 p-value

The module MUST NOT expose a `df = n - 1` p-value; inference is by the fixed-b critical value.

#### Scenario: API surface

- GIVEN the module
- WHEN its public names are inspected
- THEN none returns a t-distribution p-value
