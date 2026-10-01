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
