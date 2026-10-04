# Delta for Validation Transparency

## ADDED Requirements

### Requirement: Panel Layer 1 diagnostics are labeled, never gates

Panel Layer 1 MUST report DSR, N_eff, and MBL as unit-labeled DIAGNOSTIC fields, never as
gates. DSR and N_eff MUST share one basis: per-bar, non-annualized portfolio ALL_BARS
returns (DSR on the selected column, N_eff over the admissible non-constant columns), and
each field MUST carry that basis as its label. This removes the single-asset mixed-units
defect (DSR on trade returns, N_eff on bar returns, `optimization.py` ~598 vs ~621) on the
panel path. When the L1 objective is not Sharpe, the report MUST disclose that DSR's
argmax-Sharpe assumption does not describe the actual selection criterion.
(Registry: panel analogue of VT11-13; Design: an earlier note — DSR/N_eff unit mismatch and
ROMAD-objective caveat.)

#### Scenario: Units are labeled

- GIVEN a completed Panel Layer 1 report
- WHEN DSR and N_eff are rendered
- THEN both are labeled as per-bar, non-annualized portfolio ALL_BARS based
- AND no panel diagnostic is computed on trade returns

#### Scenario: Non-Sharpe objective caveat

- GIVEN a Panel Layer 1 run optimized under a non-Sharpe objective (e.g. TOTAL_RETURN)
- WHEN the report renders DSR
- THEN it discloses that DSR describes an argmax-Sharpe selection, not the
  selection under the configured objective actually performed
