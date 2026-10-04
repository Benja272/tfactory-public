# Judgment Day — PR #36 (feat/portfolio-optimization-layers)

Mode: judgment_day, receipt-driven review disabled (gentle-ai review mode: off) → `disabled/unmanaged`,
ledger kept here. Target identity: `sha256:ec716809965b6a030cd28addf95ebe99fcb18d19b9629f788c11baf3e902336d`
(`git diff f57a6fd..29fc825`, 66 files, +9164/−428). Judges: A and B, blind, sonnet, identical scope.
Judge A reported `skill_resolution: none` (Bash disabled in its session; reviewed from files + CLAUDE.md).

## Round 1 — frozen ledger

| ID | Location | A | B | Class | Status |
|---|---|---|---|---|---|
| JD-01 | optimization_layer.py:370 exact `!=` between grid sum (axis=-2 sequential) and oracle sum (1-D pairwise) can raise RuntimeError on valid data | MAJOR | WARNING | inferential | both judges; severity split → empirical verification pending |
| JD-02 | resampling.py:213 Besag-Clifford stop point not capped at n_planned (latent, public primitive) | WARNING | WARNING | deterministic | both judges → info, cheap fix |
| JD-03 | panel_kernel.py:115 device chunk budget assumes 3 float64 intermediates; actual peak ≈ 7-8 per asset plus retained per-asset net returns | WARNING | WARNING | inferential | both judges → info, follow-up |
| JD-04 | permutation_layer.py:716 host memory unbounded when GPU chunk is large | — | WARNING | inferential | suspect → info |
| JD-05 | wf_permutation_layer.py:460 bare `except Exception` turns programming defects into counted failed replicates | — | WARNING | deterministic | suspect; violates CLAUDE.md "no swallowing" → cheap fix |
| JD-06 | walk_forward_layer.py:465 bootstrap range `except Exception` swallowed, bounds None indistinguishable from disabled | — | WARNING | deterministic | suspect; same rule → cheap fix |
| JD-07 | panel_grid_evaluator.py:206 int8 cast before {-1,0,1} validation emits RuntimeWarning first | SUGGESTION | — | deterministic | info, cheap fix |
| JD-08 | walk_forward_layer.py:568 INCREMENTAL audit at first boundary only | SUGGESTION | — | inferential | info = design §6, already in D-006 |
| JD-09 | wf_permutation_layer.py:421 shared_index_digests keeps only the last replicate's digest per window | SUGGESTION | — | deterministic | info, cheap fix |
| JD-10 | resampling.py:40 in-function import (documented circular-import exception) | SUGGESTION | — | deterministic | info, keep |
| JD-11 | permutation_layer.py:758 selected_indices may differ GPU vs CPU within GP2 tolerance (p-value protected) | — | SUGGESTION | inferential | info, document |
| JD-12 | config_classes.py:52 `sequential_stop_h` docstring says h/L, code reports h/n_valid(L) | — | SUGGESTION | deterministic | info, cheap fix |

Counts: confirmed severe 0 (JD-01 pending verification), suspect 4 (JD-04..06 B-only, JD-07..12 single-judge),
contradictions 0 (severity split on JD-01 is not a contradiction of fact), info 11.

## Round 1 — verification and correction decision (2026-10-01)

JD-01 empirically REFUTED as a present defect: panel Layer 1 run 60 times (N=5, T∈{250,1500,2500},
36-combo grid, 20 seeds each) never raised; 0 exact mismatches among 1368 finite column comparisons.
Mechanism: the aggregated (1,T,P) array is Fortran-contiguous, so the `axis=-2` reduction and the
oracle's 1-D sum both use pairwise summation. On a C-ordered array 29/36 columns differ by up to 2.8e-16,
so the bit-identity is a layout invariant, not a guarantee → downgraded to WARNING, hardened in round 1.

Confirmed severe: 0. Round-one correction is pre-authorized by the goal directive (decision-log D-001
scope); the orchestrator applies the deterministic cheap fixes as one bounded delta and leaves the
inferential GPU-memory items (JD-03, JD-04) and the design-level items (JD-08, JD-10, JD-11) as
documented follow-ups.

Fix scope (round 1): JD-01 hardening, JD-02, JD-05, JD-06, JD-07, JD-09, JD-12.

## Round 1 — fix delta

| ID | Status | Commit | Test |
|---|---|---|---|
| JD-01 | fixed | 3f06b1d | tests/unit/test_optimization_layer.py (tolerance check + bit-identical pin at N=5, T=1500, 36 combos) |
| JD-02 | fixed | 4816047 | tests/unit/test_resampling_primitive.py::TestBesagCliffordCapAtPlanned |
| JD-05 | fixed | 39d7264 | tests/unit/test_wf_permutation_layer.py::TestPanelVerdictGuards (TypeError propagates, ValueError counted) |
| JD-06 | fixed | a7fe20d | tests/unit/test_walk_forward_layer.py::TestPanelBootstrapRangeIsNotSwallowed |
| JD-07 | fixed | 13d4c3d | tests/unit/test_panel_grid_evaluator.py::TestPositionValidationPrecedesCast |
| JD-09 | fixed | 97d0103 | tests/unit/test_wf_permutation_layer.py::TestPanelSharedDrawPP4 |
| JD-12 | fixed | 2aa5367 | docstring only, N/A |

## Round 1 — scoped re-judgment (2026-10-01)

Fix delta `git diff 29fc825..54f287b` (sha256 fd462b0b…). Both judges reported `skill_resolution: none`
(no shell in their sessions; files reviewed at HEAD).

| ID | A | B | Outcome |
|---|---|---|---|
| JD-01h | resolved | WARNING: `>` comparison is False on NaN, so a NaN oracle value now passes where exact `!=` raised | fix-caused strictness loss → round 2 (finite guard) |
| JD-02 | resolved | resolved | closed |
| JD-05 | WARNING: `ValueError` boundary still swallows numpy/pandas shape errors | same (pre-existing/unknown) | both judges, WARNING → follow-up: needs a typed domain refusal at `backtest.py:53` before the boundary can be narrowed further; attrition guard bounds the damage |
| JD-06 | WARNING: zero-variance pooled OOS now raises in `estimate_power` | resolved (flat series return d=0) | CONTRADICTION → empirically CONFIRMED (A right): `bootstrap_ttest` raises statsmodels `ValueError: Cannot detect an effect-size of 0` on a zero-variance pooled OOS of < ~250 bars; reachable end to end by a strategy that trades in TRAIN and is flat in OOS (DG22 checks TRAIN only). Pre-fix returned None bounds with a warning. → round 2 |
| JD-07 | resolved | resolved | closed |
| JD-09 | resolved | resolved | closed |
| JD-12 | resolved | resolved | closed |

Round 2 fix scope (final): JD-01h finite guard; JD-06 explicit, typed skip of the bootstrap range on a
zero-variance pooled OOS stream (recorded reason, no silent swallow, no raise on an honest flat outcome).

## Round 2 — fix delta

| ID | Status | Commit | Test |
|---|---|---|---|
| JD-01h | fixed | 7f506d9 | tests/unit/test_optimization_layer.py::TestPanelLayer1RuntimeOracleCrossCheck::test_oracle_check_refuses_a_non_finite_oracle_value (NaN oracle -> RuntimeError; the selected column is admissible, so any non-finite side is refused) |
| JD-06 | fixed | cd083b3 | tests/unit/test_walk_forward_layer.py::TestPanelBootstrapStatusIsExplicit (SKIPPED_ZERO_VARIANCE, SKIPPED_TOO_SHORT, RAN, DISABLED); tests/unit/test_portfolio_report_generator.py (status rendered) |

JD-06 uses a typed `BootstrapStatus` enum on the Layer 3 panel result, a 1e-12 std threshold (same value as the
permutation layer's degenerate tolerance, redefined locally because importing it creates a circular import), and the
report renders the reason. No bare try/except was reintroduced.

## Round 2 — scoped re-judgment and terminal verdict (2026-10-01)

Both judges returned `{"findings": []}` over the round-2 delta (7f506d9, cd083b3). Independent final
verification by the orchestrator at 84ac9f3: fast suite 1878 passed; ruff check and format clean;
single-asset regression and portfolio pipeline 8 passed.

```yaml
target_identity: sha256:ec716809965b6a030cd28addf95ebe99fcb18d19b9629f788c11baf3e902336d
round: 2
confirmed: []            # no CRITICAL/MAJOR confirmed by both judges; JD-01 refuted empirically, hardened
suspect: [JD-04, JD-05, JD-06(round-1 state)]
contradictions: [JD-06 at re-judgment 1 → resolved empirically in favour of judge A]
info: [JD-02, JD-03, JD-07, JD-08, JD-09, JD-10, JD-11, JD-12]
fix_work_units: [3f06b1d, 4816047, 2aa5367, 13d4c3d, 39d7264, 97d0103, a7fe20d, 7f506d9, cd083b3]
scoped_rejudgment: approved
terminal_state: approved
skill_resolution: judges none (no shell in judge sessions) · fix actors paths-injected
```

Follow-ups left open (info): JD-03/JD-04 device and host memory budgets for the GPU chunking (inferential,
no reproduction on the RTX 4060); JD-05 the `ValueError` boundary in the panel Layer 4 replicate loop
needs a typed domain refusal at `backtest.py:53` before it can be narrowed further; JD-11 `selected_indices`
may differ between GPU and CPU runs within the parity tolerance while the p-value is protected.

JUDGMENT: APPROVED ✅
