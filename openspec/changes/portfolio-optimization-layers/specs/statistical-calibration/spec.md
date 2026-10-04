# Delta for Statistical Calibration Harness

## ADDED Requirements

### Requirement: Panel optimizer size and power calibration

The harness MUST measure empirical size of the panel Layer 2 and Layer 4 rejection rates
on no-edge N6 panels (ρ in {0, 0.5, 0.9}, P >= 36 grid combinations, >= 200 histories) run
through the full L1→L4 pipeline with per-window re-selection, asserting nominal alpha
lies inside the Clopper-Pearson interval for both gates. Power on a common-factor
known-edge panel MUST be reported, never gated, with no minimum power target recorded.
(Registry: panel analogue of SC12; Proposal question round #3, resolved 2026-09-22;
Design: an earlier note gates list. Template: `tests/unit/test_panel_calibration_size.py`.)

#### Scenario: Size holds under no edge

- GIVEN a no-edge N6 panel at rho=0.5, P=36, 200 histories
- WHEN Layer 2 and Layer 4 rejection rates are measured
- THEN nominal alpha lies inside the Clopper-Pearson interval for both

#### Scenario: Power is reported without a gate

- GIVEN a common-factor known-edge panel
- WHEN Layer 4's rejection rate is measured
- THEN it is recorded in the report and does NOT cause a pass/fail assertion
