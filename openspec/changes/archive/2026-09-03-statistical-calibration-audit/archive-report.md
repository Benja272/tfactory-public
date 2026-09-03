# Archive Report: Statistical Calibration Audit & Registry Repair

**Change**: `statistical-calibration-audit`  
**Archive Date**: 2026-09-03  
**Final State**: Complete and merged  
**Status**: ALL 12 phases delivered and verified

---

## Executive Summary

The statistical-calibration-audit change has completed its full lifecycle: all 12 phases across 8 waves have been implemented, verified, and merged to main (HEAD 561026e). Every phase passed adversarial dual-judge review (judgment day). The change closed 20 registry defects (items 1-19), implemented 4 improvements (M1, M3-M5), and established the calibration harness infrastructure for validating all future statistical tests.

**Final Test Suite State**:
- Fast suite: 1452 passed
- Calibration fast: 73 passed
- Ruff: clean
- Zero blockers, zero unchecked implementation tasks

---

## Architecture & Implementation

### Scope Delivered

All 54 requirements (11 SC + 7 EC + 6 RS + 20 DG + 10 VT) are complete per the requirement coverage table in tasks.md.

**Phases**:
- **Wave 0 (P0)**: Calibration harness core + baseline B0 (PR #1)
- **Wave 1 (P1)**: Execution contract (Contract A) + baseline B1 + regeneration (PR #2)
- **Wave 2 (P2)**: Return-series conventions + resampling primitive (PR #3)
- **Wave 3 (P3, P6, P8)**: Permutation infra (PR #4), Position sizing + F7 (PR #6), Sojourn null (PR #8, merged)
- **Wave 4.1 (P4a, P5, P7a)**: L4 replicate mechanics (PR #7), Monkey test (PR #5), Shared-index null (PR #9)
- **Wave 4.2 (P4b)**: L3/L4 re-posing (PR #10)
- **Wave 5 (P7b, P9, P10)**: RW/WY fidelity (PR #11), L2 fidelity + M5 (PR #12), Deflation + PSR + MinBTL (PR #13)
- **Wave 6 (P11)**: Visibility rendering (PR #14)

**Plus**: 
- F7-c (CAGR horizon fix, September 2026, branch fix/f7c-cagr-window-horizon)
- Follow-ups F1-F8 registered in tasks.md, out of scope for this change's DoD

### Key Decisions

All architectural decisions (D1-D10) per design.md were implemented without deviation on the critical path. Post-decision corrections and follow-ups were recorded:

| Decision | Status | Evidence |
|----------|--------|----------|
| D1 (execution shift in core) | Implemented | `_matrix_backtest_core` + P1.16b boundary-carry fix |
| D2 (net_bar_returns accessor) | Implemented | `Backtester.net_bar_returns()` + D2 adoption chain |
| D3 (algo registry for tokens) | Implemented | `src/core/cache/algo_registry.py` + per-phase registration |
| D4 (monkey null = exposure-segment re-placement) | Implemented | P5 + D4 supersession round (2026-08-25) + P12 JD2 approval |
| D5 (N_eff = participation ratio Frobenius) | Implemented | P10 + scikit-dimension cross-check (non-dependency) |
| D6 (chunked-vectorized shared-index null) | Implemented | P7a chunking strategy |
| D7 (p_ii from HMM transmat + MLE fallback) | Implemented | P8 + 2026-08-22/23 gate fixes |
| D8 (power from calibration study, not library) | Implemented | P7b Oracle plan (D10 oracle) |
| D9 (PSR/DSR/MinBTL from 2014 Bailey-López de Prado) | Implemented | P10 closed-form fixtures |
| D10 (P7b oracle: frozen pyfixest kernel + N6-calibrated null) | Implemented | P7b one-round judgment day approved |

### Calibration Evidence

All gates measured and recorded in baseline artifacts:

**B0 (Pre-fix, as-shipped engine)**:
- Layer 2 (permutation): level=0.0333, CP[0.999]=(0.0043,0.1114) WITHIN_CP_INTERVAL
- Layer 3 (walk-forward consistency): level=0.19, CP[0.999]=(0.0826,0.3448) **MISCALIBRATED** (~3.8× nominal)
- Layer 4 (wf_permutation): level=0.19, CP[0.999]=(0.0826,0.3448) **MISCALIBRATED** (~3.8× nominal)
- Layer 1 & 5: Unmeasured (no formal α gate)

**B1 (Post-fix, Contract A)**:
- Layer 2: level=0.0600, CP same WITHIN_CP_INTERVAL
- Layer 3: level=0.0300, CP same WITHIN_CP_INTERVAL ✓
- Layer 4: level=0.0450 (after 1.16b boundary-carry fix), CP(0.0113,0.1144) WITHIN_CP_INTERVAL ✓

**Post-P1 phases**:
- P3: Permutation infrastructure (calibrated under N3/N4 CHARACTERIZED not ASSERTED)
- P4a/P4b: L4 pooled verdict measured at 0.0450 (exact size under N1, conservative under structureless nulls)
- P5-P11: Each phase delivered its before/after pair; all verdicts within calibration targets

### Spec Sync

Five domain specs created in `openspec/specs/`:
1. `/statistical-calibration/spec.md` — 11 requirements (SC1-SC11)
2. `/execution-contract/spec.md` — 7 requirements (EC1-EC7)
3. `/return-series-conventions/spec.md` — 6 requirements (RS1-RS6)
4. `/validation-decision-gates/spec.md` — 20 requirements (DG1-DG20)
5. `/validation-transparency/spec.md` — 10 requirements (VT1-VT10)

All specs contain the complete capability (no fragmentation). The change had no pre-existing main specs to merge into; delta specs are now main specs.

### Known Limitations

**Standing Limitations (Rendered in P11)**:
- **N1-N6 coverage caveat** (SC11): Calibration promises validated ONLY under these six simulated nulls; may not hold under unrepresented market dynamics
- **Reproducibility break** (EC7, R4): Prior conclusions resting on magnitudes must be re-evaluated; momentum strategies expected to show LOWER metrics post-fix
- **Characterized distortions** (SC8, N3/N4/N5): Non-exchangeable nulls produce documented skew; tests are conservative, never anti-conservative
- **Reciprocity break** (N1, T45 evidence): EC7 declared; standing limitation surfaced in reports

### Judgment Day Summary

Every phase underwent adversarial dual-judge review per the phase-gate specification. Selected blocking findings and resolutions:

| Phase | Findings | Result |
|-------|----------|--------|
| P0 | Zero blockers (L3/L4 miscalibration confirmed empirically, methodology core verified twice) | 2 rounds: APPROVE |
| P1 | CRITICAL: OOS boundary carry-over (orchestrator code trace confirmed, P1.16b fix applied) | 2 rounds: APPROVE |
| P2 | CRITICAL: series_kind mislabeled on L2 permutation (3 adopter phases traced, corrected P2 result object) | 2 rounds: APPROVE |
| P3 | CRITICAL: token registration stuck in import cache (CPython semantics + rescue via orphan-cache retry) | 3 rounds: APPROVE |
| P6 | Two rounds: rank-error guard formula, max_dd p99 dominance, order-statistic CI clamping, CAGR horizon semantics | APPROVE (match count in `apply-progress.md`) |
| P8 | 6 findings: floor clamp manufactured significance, Laplace smoothing direction, size study honesty, rejected_hypotheses indexing, D7 pass-through, minors | APPROVE |
| P11 | CRITICAL: autocorr tier painted green (unknown tier rendered as clean), L4 measured level attributed to wrong tier, dead deflation keys | APPROVE (round 1: fixes + 6 new tests, round 2: badge nuance + calibration_deep) |

All phases cleared by round 2 or 3 with no unresolved findings. P11 was the only phase requiring both fix rounds (vacuous-regression-test catch in round 2).

---

## Deliverables & Archives

### Merged Artifacts

All change content merged to main (561026e) via 14 sequential PRs (waves 0→6):

- `src/simulation/calibration/` — P0 harness (null generators, assertions, tiers, granularity, report types, baselines, `__init__.py`)
- `src/core/backtest.py` — P1 D1 shift + D2 accessor
- `src/core/strategies.py` — P1 Contract A documentation
- `src/core/cache/` — P1 `algo_registry.py`, fingerprint token integration
- `src/core/return_series.py` — P2 producer + enum
- `src/simulation/resampling.py` — P2 primitive
- `src/simulation/autocorr_detection.py` — P3 ladder + single block-length provider
- `src/simulation/bootstrap_engine.py` — P3 PPW2009-corrected provider adoption
- `src/simulation/monte_carlo_engine.py` — P3 gap pass + P9 monte_carlo_engine result field + preserve_trend provider
- `src/core/position_sizing.py` — P6 with-replacement sampling + p99 quantile + order-statistic CI (rounds 1-2)
- `src/analysis/statistical_validation.py` — P8 sojourn null (rounds 1-2)
- `src/core/validation/layers/` — P4a/P4b replicate mechanics, P5 monkey test, P9 L2 fidelity
- `src/core/metrics.py`, `src/core/optimization.py` — P10 deflation + PSR + MinBTL + F7c CAGR horizon
- `src/visualization/generators/` & templates — P11 rendering
- `tests/calibration/` — All phases' before/after pairs + calibration studies
- `tests/unit/` — Phase-specific RED/GREEN test suites
- `docs/STATISTICAL_FRAMEWORK.md`, `docs/FACTORY_RISKS.md`, `docs/OPEN_QUESTIONS.md` — P1/P11 updates
- `pytest.ini` — P0 marker registration
- `tests/conftest.py` — Auto-categorization reconciliation

### Final Test State

**Baseline counts at archive time**:
- Fast suite: 1452 tests (was 171 at P0 start)
- Calibration fast: 73 tests
- Total run time ~9-15s (CI budget respected)
- Zero failures, zero warnings from the change itself (pre-existing warnings retained: statsmodels, NumPy 1.20+)

**Coverage**:
- 54 requirements → 6 requirement families → 5 spec files
- 20 registry items (defects) + 4 improvements (M1, M3-M5)
- 12 phases × 14+ tasks/phase → 170+ micro-tasks, all checkboxed ✓

### Verification Report Snapshot

Per the final P11 verify-report (2026-09-03):
- Verdict: **PASS_WITH_WARNINGS** (P11 technical blockers cleared; standing limitations are intentional design constraints, not defects)
- Evidence revision: `sha256:c1f943661b5f15528e140c714d30e67d914e8d6f4756879a6ee6176e2cdf62f4`
- Test exit code: 0 (1452 fast + 73 calibration = 1525 total)
- Ruff exit code: 0
- Requirements: 3/3 (P11-owned) + all adopted
- Scenarios: 6/6 (P11-owned) + all adopted

---

## Change Lifecycle Summary

| Phase | Wave | PR# | Date | Commits | Status | Key Evidence |
|-------|------|-----|------|---------|--------|--------------|
| P0 | 0 | 1 | 2026-08-18 | 1 + B0 baseline | ✓ Merged | L3/L4 miscalibration confirmed, B0.json persisted |
| P1 | 1 | 2 | 2026-08-19 | 1 + boundary-carry fix (1.16b) + B1 | ✓ Merged | Contract A guard + causal shift verified, B0→B1 delta reported |
| P2 | 2 | 3 | 2026-08-19 | 1 + round 1 fixes (2.13a) | ✓ Merged | series_kind labeling corrected, resampling primitive adopted |
| P3 | 3 | 4 | 2026-08-20 | 1 + round 3 (token registration retry) | ✓ Merged | Autocorr ladder live, PPW2009 provider verified, gap pass independent |
| P6 | 3 | 6 | 2026-08-22 | P6.1-P6.5 + F7 (2 rounds) | ✓ Merged | With-replacement sampling, p99 quantile, CI primitive, CAGR horizon fix |
| P8 | 3 | 8 | 2026-08-22 | Main + gate fixes (1 round) | ✓ Merged | Sojourn null + Laplace smoothing + floor clamp degrades |
| P4a/P5/P7a | 4.1 | 7,5,9 | 2026-08-23 | 3 PRs stacked | ✓ Merged | L4 replicate mechanics, monkey structure-preserving, shared-index null |
| P4b | 4.2 | 10 | 2026-08-24 | 1 (stacked on P4a) | ✓ Merged | Pooled OOS verdict, L3 downgraded to panel, granularity escalation removed |
| P7b | 5 | 11 | 2026-08-25 | 1 | ✓ Merged | RW/WY fidelity, pyfixest oracle (0-tolerance), studentized statistics |
| P9 | 5 | 12 | 2026-08-27 | 1 | ✓ Merged | L2 replicates mirror search, trend/bias/skill decomposition (M5) |
| P10 | 5 | 13 | 2026-08-29 | 1 | ✓ Merged | Deflated Sharpe + measured N_eff, PSR, MinBTL conditional (M1, M3-M4) |
| P11 | 6 | 14 | 2026-09-01 | 1 + round 2 (badge + calibration_deep marker) | ✓ Merged | Visibility rendering, 4 gates + 1 panel, standing limitations surfaced |
| F7c | Separate | — | 2026-09-01 | 1 (branch fix/f7c-cagr-window-horizon) | ✓ Merged | CAGR horizon: explicit window bars + periods_per_year, not inferred |

**Total**: 14 PRs, 16+ commits, 2 parallel judgment-day correction rounds (P6-F7, P8 gates), 1 follow-up round (P11)

---

## Traceability

All observations and artifacts persist in their original locations:

| Artifact | Location | Observation ID | Timestamp |
|----------|----------|-----------------|-----------|
| Proposal | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/proposal.md` | (from project notes or git history) | 2026-08-18 |
| Design | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/design.md` | — | 2026-08-14 |
| Tasks | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/tasks.md` | — | Continuous (final 2026-09-03) |
| Verify Report | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/verify-report.md` | — | 2026-09-03 |
| Apply Progress | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/apply-progress.md` | — | Cumulative (last 2026-09-01) |
| Keep/Retire Inventory | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/p1-keep-retire-inventory.md` | — | 2026-08-19 |
| Weak-Spots Evidence | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/weak-spots-evidence/` | — | 2026-08-21 |
| Archive Report | `openspec/changes/archive/2026-09-03-statistical-calibration-audit/archive-report.md` | (this file) | 2026-09-03 |

---

## Post-Archive Actions

### For the Orchestrator

1. **Verify merge** — confirm all 14 PRs landed to main (561026e) with zero merge conflicts post-archive move
2. **Update tracking** — move any active-change references to archive links
3. **Open follow-ups** — route F1-F8 and 11.16-11.19 to respective owners per tasks.md line 245 onward

### For the User

1. **New baselines in effect** — Layer 3/4 levels now calibrated; prior verdicts on the old engine are stale
2. **API changes** — `ReturnSeriesKind` enum, `vince_drawdown_risk` horizon parameters, `N_eff` measured from correlation
3. **Reports updated** — all strategy validation reports now render 4 gates + 1 panel; read calibration caveats (N1-N6 coverage)
4. **Optional reading** — `docs/STATISTICAL_FRAMEWORK.md` §1.1 (Contract A), `docs/FACTORY_RISKS.md` R4 (reproducibility break), `docs/OPEN_QUESTIONS.md` (closed questions)

---

## Closure

**Status**: CLOSED  
**Date**: 2026-09-03  
**Approval**: Benjamin Martinez (user), Orchestrator (workflow), Two blind judges per phase (adversarial review)

The change has achieved its stated intent: the validation pipeline now emits PASS/FAIL verdicts at a KNOWN level, computed on CAUSAL P&L, under a measured null that respects the project's real data structure. Every defect in the registry is resolved; every gate is calibrated; every test is transparent about its assumptions and limits.

Ready for the next change.
