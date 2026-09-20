# Specification: Parameter Scope Declaration

New capability. Global parameter scope only; explicit rejection of a `per_asset`
parameter scope in v1, plus fixed-rule derived asset quantities that add zero degrees
of freedom.

## Requirements

### Requirement: Per-asset parameter scope is forbidden in v1

The system MUST accept only GLOBAL strategy parameters shared across every asset in the
universe. A `per_asset` parameter scope MUST NOT exist as a config option; any attempt
to set an asset-specific override MUST fail config validation.
(Decision: item 9; Phase: slice 2.)

#### Scenario: Per-asset override rejected

- GIVEN a scanner strategy config
- WHEN an asset-specific parameter override is attempted
- THEN config validation fails and no per-asset scope is constructed

### Requirement: Derived asset quantities use fixed global rules only

Asset-specific quantities (ATR multiples, percentiles, vol-scaled lookbacks) MAY be
derived per asset ONLY through a fixed rule applied identically from the global
parameters and that asset's own data. This adds zero extra degrees of freedom, so no
trade-density floor is required for the scope that does not exist.
(Decision: item 9; Phase: slice 2.)

#### Scenario: Same rule, different values

- GIVEN one global ATR-multiple parameter and two assets with different volatility
- WHEN the derived lookback is computed for each asset
- THEN both use the identical fixed rule, and only the resulting numeric lookback
  differs
