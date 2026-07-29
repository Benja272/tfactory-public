# Proposal: Statistical calibration harness + repair of broken-telephone defects

## Intent

Every layer in the pipeline makes a mathematical promise (empirical size ≈ α, uniform p-values under H0, honest power). Nothing in the repo verifies those promises, and code review has confirmed 8 defects where the promise is broken. Today the pipeline emits PASS/FAIL verdicts at an **unknown level**. We build a simulation-based calibration harness first, measure the current behavior, then fix each defect and prove the fix with a before/after calibration.

Measure → fix → re-measure. No fix ships without harness evidence.

## Scope

### In Scope

- **Calibration harness**: null generators N1–N6 (IID gaussian, Student-t df=4, GARCH(1,1)-t, AR(1), block-resampled real, equicorrelated M-strategy at ρ∈{0,0.5,0.9}); Clopper-Pearson interval assertions at level 0.001; Anderson-Darling uniformity; Phipson-Smyth-exact B∈{99,199,999}; MC-error-aware tolerances; n-vs-4n stability check for estimators suspected non-convergent.
- **Two tiers**: `calibration_fast` (CI, B=99 exactly level 0.05, n_sim≈200, detects ~2× size inflation) and `calibration_deep` (on demand, n_sim≥1420, detects ~1.3×).
- **8 defect fixes**, each phase-gated by harness evidence (table below).
- **Cheap SOTA**: skew/kurtosis in `metrics.py`, then PSR + Deflated Sharpe (Layer 1 has no deflation for N trials today); MinBTL pre-flight warning.

### Out of Scope

- Portfolio/scanner validation — separate change `portfolio-scanner-validation`, which **depends on this one** (it needs the shared-index null generator from Phase 2; same bug class).
- **StepSPA** full adoption — deferred. It is a new method needing its own calibration study; mixing "prove what we have" with "add what we lack" blows the review budget. Interim: Romano-Wolf becomes the working FWER gate (it needs no subset pivotality).
- **PBO/CSCV** — deferred. Cheap to compute (the T×N matrix already exists at `backtest.py:200`) but it is a new decision gate with its own semantics, not a defect repair.
- Re-litigating accepted decisions (B5, B7, C1 — C1 is already fixed).

## Capabilities

### New Capabilities
- `statistical-calibration`: null generators, size/power protocol, assertion primitives, tiering, typed calibration reports.
- `validation-decision-gates`: corrected level and semantics of the Layer 3/4/5 gates and the multiple-testing procedures.

### Modified Capabilities
- None — `openspec/specs/` is currently empty; layer behavior changes are captured as requirements inside `validation-decision-gates`.

## Approach

Defects ordered by **whether they produce wrong decisions today**. T1 is wired into the live 5-layer path; T2 is `StrategyValidator` machinery that is not yet wired to the orchestrator but becomes load-bearing the moment `portfolio-scanner-validation` lands.

| # | Defect (verified) | Promise broken | Harness proof |
|---|---|---|---|
| **T1 — live path, wrong decisions today** ||||
| b | `bootstrap_engine.py:592` `p = mean(\|t*\|≥\|t_obs\|)`, no +1 | p can be exactly 0; Phipson-Smyth: invalid test, size > α | N1/N2: p-value uniformity (AD) + size at α inside CP interval |
| g | `wf_permutation_layer.py:397` gate `significance_rate>0.5 AND mean_p<α` | Composite gate with **no known level** | N1/N4: measure empirical size of the gate as-is; replace with a levelled aggregation |
| f | `walk_forward_layer.py` `ttest_1samp` on 5–10 nested/overlapping OOS means | Normality + independence both false → anti-conservative | N3/N4: size under serial dependence; block-bootstrap replacement re-measured |
| e | `position_sizing.py:427` permutes trades **without** replacement; `max_dd = max over paths` (`:445`) | Identical terminal equity every path → ruin risk understated, optimal-f too aggressive; max-over-paths grows with `n_sims` | n-vs-4n stability; coverage of the ruin-risk quantile against a known DGP |
| **T2 — multiple testing, wrong the moment it is wired** ||||
| a | `hypothesis_families.py:399,420,435` resample each column independently | Destroys cross-strategy dependence RW exists to exploit → null max too wide → RW collapses to Bonferroni | N6 at ρ∈{0,0.5,0.9}: empirical FWER **and** power, before/after shared row indices |
| c | `romano_wolf.py` no studentization; `_estimate_power:211` measures rejection under the **null** | Reports size as power; loses scale-invariance; no adjusted p-values | N6 with injected alternatives (Clarke-Romano-Wolf §4.1 design) |
| d | `westfall_young.py:185` fabricates ρ=0.1 off-diagonal, gaussian copula on p-values | Not a maxT procedure at all — FWER unguaranteed | Replace with true maxT over the fixed shared-index null; re-run N6 |
| **T3 — quality** ||||
| h | Stationary bootstrap block length flat `max(3, 0.1n)` (mean block 200 at n=2000) | Too few effective blocks → noisy null | Wire the existing Politis-White rule; compare size under N3/N4 |

**Honest-null rule**: under N3 (GARCH) exchangeability genuinely fails for vol-sensitive statistics. The harness **characterizes and documents** the distortion there; it does not assert size = α. Assert only where the null justifies it (N1, N2, N6).

**Placement**: reusable generators + assertion primitives + typed report objects live in `src/simulation/calibration/` (library assets `portfolio-scanner-validation` will reuse); the per-method calibration studies live in `tests/calibration/`.

**Phasing** — one PR per phase, each under the 400-line budget:

| Phase | Content | Gate |
|---|---|---|
| P0 | Harness core + **baseline calibration of unmodified code** | Produces the "before" picture |
| P1 | T1 fixes (b, g, f, e) | Before/after per defect |
| P2 | T2 fixes (a, c, d) | FWER + power at 3 ρ levels |
| P3 | T3 (h) | Size under N3/N4 |
| P4 | skew/kurtosis → PSR/DSR; MinBTL warning | Analytical fixtures |

## Affected Areas

| Area | Impact | Description |
|------|--------|-------------|
| `src/simulation/calibration/` | New | Null generators, CP/AD assertions, MC-error sizing, typed reports |
| `tests/calibration/` | New | Per-method size/power studies, two markers |
| `src/simulation/hypothesis_families.py` | Modified | Shared row indices across columns (3 methods) |
| `src/simulation/romano_wolf.py` | Modified | Studentization, adjusted p-values + monotonicity, real power |
| `src/simulation/westfall_young.py` | Modified | Copula → true maxT over the shared-index null |
| `src/simulation/bootstrap_engine.py` | Modified | Phipson-Smyth +1; wire Politis-White block length |
| `src/core/validation/layers/walk_forward_layer.py` | Modified | t-test → dependence-tolerant aggregation |
| `src/core/validation/layers/wf_permutation_layer.py` | Modified | Levelled gate replacing the composite heuristic |
| `src/core/position_sizing.py` | Modified | With-replacement resampling; convergent DD estimator |
| `src/core/metrics.py` | Modified | Skewness/kurtosis → PSR/DSR |
| `src/core/cache/fingerprint.py` | Modified | Algorithm token bump per phase (stale entries must miss) |
| `docs/STATISTICAL_FRAMEWORK.md`, `docs/OPEN_QUESTIONS.md` | Modified | Record measured levels; close B8, part of B2 |

## Risks

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| Verdicts flip — strategies that passed now fail | **High (intended)** | Corrected level. Document as a reproducibility break; bump cache token per phase |
| Flaky CI from stochastic assertions | Med | Assert at level 0.001, fixed seeds, CP intervals not point tolerances; ~30 assertions ⇒ ~3% suite false-failure |
| Harness itself is wrong (calibrating with a broken ruler) | Med | N1 has analytically known behavior; validate primitives against closed-form binomial before use |
| Deep tier too slow to ever run | Med | Tier split; B=99 is *exactly* level 0.05, so the cheap tier is valid, not approximate |
| Existing `test_romano_wolf_fwer_control.py` (n_sim=100, tol α+0.05) gives false assurance | High | Superseded by the harness; ~50% power to catch a doubling of size today |
| Scope creep into portfolio/StepSPA/PBO | Med | Explicitly deferred above; phases are independently shippable |

## Rollback Plan

Per-phase PRs, each independently revertable. P0 adds only new files (`src/simulation/calibration/`, `tests/calibration/`) — zero production behavior change, so rollback is deletion. P1–P4 each touch a disjoint module set; `git revert <merge-sha>` restores prior semantics. Persistent cache self-heals via the per-phase `config_hash` token.

## Dependencies

- No new runtime packages (scipy supplies Anderson-Darling and Clopper-Pearson; `arch` NOT required).
- Blocks: `portfolio-scanner-validation` depends on Phase 2 (shared-index null generator).
- Strict TDD is active: every fix starts from a RED harness assertion against analytical ground truth, never against the embedded implementation.

## Success Criteria

- [ ] Baseline (P0) report records measured size for each method **before** any fix — the "before" picture exists and is persisted.
- [ ] Each of the 8 defects has a paired before/after calibration showing the promise restored (or a documented, justified residual distortion for non-exchangeable nulls).
- [ ] Under N1/N2, empirical size of every permutation/bootstrap test contains α inside its Clopper-Pearson interval at n_sim≥1420.
- [ ] Under N6, Romano-Wolf empirical FWER ≤ α at ρ∈{0,0.5,0.9} **and** power strictly exceeds Bonferroni at ρ≥0.5 (proves defect `a` actually cost power).
- [ ] `_estimate_power` reports power against an injected alternative, not size.
- [ ] No estimator in Layer 5 changes materially between n and 4n simulations.
- [ ] `calibration_fast` tier runs in CI under 60s; `calibration_deep` documented and reproducible by seed.
- [ ] `docs/STATISTICAL_FRAMEWORK.md` §5 states the *measured* level of every gate, replacing assumed levels.
