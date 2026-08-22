# Weak-Spots Deep-Dive Session — Plan

**Created**: 2026-08-20. **Status**: COMPLETE (2026-08-21) — all five topics decided; see Outcomes. **Trigger phrase**: "retomemos el plan de weak spots" (or any reference to this file).

## Purpose

A dedicated session, in the project's established decision method, over the statistical
implementations where we genuinely can get the math wrong — the weak set identified by
`research/reference-implementations-survey.md`. For each topic the session must, IN ORDER:

1. **Context brief** — explain the algorithm, where it sits in the pipeline, and why it is exposed,
   assuming Benjamin has not paged this in for weeks.
2. **Claim validation** — independently verify every survey claim the topic relies on BEFORE posing
   any question. The survey is one agent's work and one of its claims has already been refuted
   (the AD-discrete claim did not apply to our shipped code — measured 0.0450 vs its 0.2545 naive
   benchmark). Validation means: primary sources read directly, and empirical two-venv oracle checks
   where a reference implementation exists (the method codified in the survey's "Oracle Harness
   Pattern" section).
3. **Decision** — present the fork with options and tradeoffs; record Benjamin's verdict; route the
   outcome into the affected phase's briefing (P7b, P10) or a follow-up task.

Hard scope rule: ONLY implementations with real error potential. Explicitly EXCLUDED as already
controlled: AD-vs-discrete-uniform (shipped implementation empirically verified calibrated,
resolution annotated in the survey §5), PPW block length (frozen arch-equivalence fixtures),
geometric sojourn (dual hand-verification + independent chain simulation), MinBTL access (resolved —
but its formula re-verification IS in scope, see topic 1).

## Topics, ranked by exposure

### 1. PSR / DSR / MinBTL (feeds P10) — polluted reference landscape
- Context: L1 deflation reporting; the survey claims THREE popular packages implement PSR/DSR wrong,
  recommends `ml4t-diagnostic` 0.1.2 (MIT) as oracle; and found the MinBTL formula recorded in
  `docs/STATISTICAL_AUDIT_REVIEW.md:35` dimensionally wrong (denominator must be squared; recorded
  expression is only the loose upper bound).
- Claims to validate: (a) WHICH three packages are wrong and HOW (reproduce the discrepancy
  numerically against the Bailey-López de Prado closed forms — this also teaches us the failure
  modes); (b) `ml4t-diagnostic` correctness on the paper's own examples; (c) re-derive the MinBTL
  correction directly from the preprint (https://www.davidhbailey.com/dhbpapers/backtest-pseudo.pdf,
  Prop 2.1 Eq 2.4, Thm 3.1 Eq 3.2) and re-verify the survey's 5-example table; (d) the claim that
  E_N ≡ DSR's SR₀ (one primitive, two consumers).
- Decisions to reach: oracle strategy for P10 (which oracle(s), which frozen fixtures); the corrected
  MinBTL formula ratified for the audit-doc fix; SR_target parameterization; whether the E_N shared
  primitive shapes P10's task list.

### 2. Westfall-Young oracle strategy (feeds P7b) — weakest oracle situation
- Context: P7b replaces the Gaussian-copula WY with true maxT over P7a's shared-index null. The only
  faithful reference is R Bioconductor `multtest::mt.maxT` (LGPL, `count/B` convention with identity
  permutation inside B, float32 storage ≈1e-7 noise). Survey proposes validating maxT via the
  Romano-Wolf oracle instead (`pyfixest._get_rwolf_pval`, MIT, convention-exact, cross-validated vs
  R `wildrwolf` at 0 tolerance).
- Claims to validate: (a) pyfixest's convention-exactness (reproduce its own validation: seeded
  (t_stats, boot_t_stats) matrices, compare against a from-the-paper hand implementation of Algorithm
  4.2, including a tied-statistics case and B=99); (b) multtest's convention mismatch actually
  behaves as described (optional one-off R run); (c) that the RW-oracle-covers-maxT argument is
  mathematically sound (same successive-maximum machinery).
- Decisions to reach: P7b's oracle plan (upgrade the RED from "monotone" to "matches frozen pyfixest
  reference"); whether the minP branch is ever in scope (if not, record that WY minP has no viable
  oracle and is out); fixture set to freeze at the P7a→P7b interface.
- NOTE: overlaps heavily with the open didactic gate **D.1** (registry items 5, 6, 7, 15.1-15.4:
  shared-index nulls, studentization, maxT vs copula, power vs size), which BLOCKS P7a. Proposal:
  merge D.1 into this session — one sitting closes the didactic gate AND the oracle decisions.

### 3. Vince position sizing refinement (P6 shipped — retro-validation)
- Context: P6 shipped with dual-judge hand-verification on small cases only. Open flags: the CAR
  n_sims sizing formula omits the local-density term of the asymptotic order-statistic variance
  (judge suggestion, "domain-expert sanity check" = Benjamin); the only external oracle is R `LSPM`
  0.1-3 (GPL, ancient, but Vince co-authored).
- Claims to validate: (a) the survey's LSPM characterization; (b) whether the density-term omission
  materially under-sizes n_sims in realistic tail regimes (empirical: compare the binomial-CI sizing
  against a brute-force quantile-precision study on heavy-tailed trade distributions).
- Decisions to reach: keep or refine the CAR sizing formula; whether a one-off LSPM oracle run is
  worth it (GPL is fine for a throwaway fixture generation, never for code reuse); document the
  chosen precision semantics on the typed fields.

### 4. N_eff participation ratio (feeds P10) — no oracle exists
- Context: D5's `(Σλ)²/Σλ²` on the grid correlation matrix, capped at min(N,T). No reference
  implementation anywhere; validation will rest entirely on closed-form fixtures.
- Claims to validate: the survey's "none named" conclusion (quick second look: RMT/portfolio
  packages — effective rank appears in signal-processing literature as "erank"; check sklearn/
  scipy adjacency before accepting "hand-roll only").
- Decisions to reach: the fixture battery for P10 (banded grids with known effective rank, duplicated
  columns ⇒ N_eff=N/k, identity ⇒ N, all-ones ⇒ 1, plus a noise-perturbed stability case) and the
  acceptance tolerance.

### 5. Phipson-Smyth exact correction (P2 shipped — document the limit)
- Context: our primitive uses (b+1)/(m+1); the survey says that is the LEADING TERM of Phipson-Smyth's
  exact p-value (exact version only in R `statmod::permp`, GPL). At our B (≥99, usually ≥999) the
  difference is negligible; at small valid-replicate counts (heavy failure attrition) it may not be.
- Claims to validate: quantify the gap between leading-term and exact at the small-m regimes our
  NOT_VALIDATABLE guard permits (m as low as ~15 after attrition) — one-off statmod oracle run or
  implement the exact integral in the scratchpad for comparison only.
- Decisions to reach: either "leading term is within X of exact for every m the pipeline can emit —
  documented, closed" or a refinement task for the primitive.

## Session mechanics

- Orchestrator preparation happens BEFORE involving Benjamin: run the validation protocols (scratch
  venvs, oracle scripts, preprint reads) and bring evidence, not homework. Only then pose each fork.
- Same decision hygiene as the registry closure: every verdict recorded with rationale in this file's
  outcome section + project notes; outcomes route into P7b/P10 pre-phase briefings.
- Budget note: topics 1-2 are the meaty ones; 3-5 are bounded. If the session must split, cut after
  topic 2 (which also closes D.1 if merged).

## Outcomes (to be filled by the session)

- [x] Topic 1 verdicts (2026-08-21):
  - (a) CONFIRMED: quantstats, quantstats-lumi, vectorbt all feed EXCESS kurtosis into a formula that needs
    RAW kurtosis; reproduced digit-for-digit by injecting the same error into the hand implementation.
    Bias ~1e-4 daily (survey said 1e-7 — understated), 1e-3 monthly, 1e-2 quarterly, NaN at per-period
    SR ≥ 2. None is a usable oracle.
  - (b) PARTIAL: `ml4t-diagnostic` 0.1.2 `probabilistic_sharpe_ratio` and `compute_expected_max_sharpe`
    are 2014-exact (2.2e-16 on 200 seeded cases); BUT its `deflated_sharpe_ratio*` implements the 2025
    López de Prado–Lipton–Zoonekynd variant (paper example 0.9992 vs 0.9004) and has a clamp
    (`vc ≤ 0 → 0.01`) that fabricates results. Usable ONLY via the PSR entry point with explicit moments.
  - (c) CONFIRMED: `MinBTL ≈ (E_N/SR_target)² < 2·ln N / SR_target²` (preprint Thm 3.1 Eq 3.2).
    `docs/STATISTICAL_AUDIT_REVIEW.md:35` has the denominator unsquared (gives 0.4–0.7× the estimate —
    not even a bound). 5-example table re-verified exactly + independent MC. → audit-doc fix task.
  - (d) CONFIRMED: `SR0 = √V[SR̂]·E_N`; E_N is SR0 at V=1. One primitive `expected_max_std_normal(N)`,
    two consumers (DSR, MinBTL). Guard N ≤ 1. Both consume N_eff.
  - Paper worked example reproduced exactly by hand (SR0 0.1132; DSR 0.9004 / 0.9505 / 0.9505).
  - **Estimator verdict (Benjamin): stay on Bailey–López de Prado 2014 as M1 specifies; track the 2025
    working paper ("How to Use the Sharpe Ratio", SSRN 5520741, code zoonek/2025-sharpe-ratio) as a
    future upgrade.** Context given: the PSR variance (Mertens/Lo/Opdyke delta method) and E[max]
    (Gumbel EVT) are textbook; the contested part is the 2014 ASSEMBLY — it compares the max of N SRs
    against E[max] while using a single-SR variance evaluated at SR̂. 2025 makes it consistent (variance at
    SR0, /T, × Var(max of K) ≈0.18 at K=100 via Gauss-Hermite, AR(1) ρ term, power/FDR) and is LESS
    conservative. Design the primitive so the variance term is pluggable.
  - **Oracle verdict: O2** — closed-form fixtures (paper example + MinBTL table) PLUS seeded fixtures
    generated one-off from `ml4t-diagnostic` 0.1.2 PSR-level functions in a scratch venv (explicit moments,
    SR0 as benchmark, away from the clamp); never its `deflated_sharpe_ratio*`; not a repo dependency.
  - Ratified with the verdict: `SR_target` explicit MinBTL parameter (default 1.0); V[SR̂] per-period units.
  - FLAG for P10 (not reopened): the 2025 paper estimates effective trials with Roy–Vetterli Shannon
    effective rank / clustering, not the participation ratio chosen in D5 (T4 verdict).
  - Evidence: `weak-spots-evidence/T1_EVIDENCE.md`.
- [x] Topic 2 verdicts + D.1 CLOSED (2026-08-21):
  - (a) CONFIRMED: `pyfixest._get_rwolf_pval` 0.60.0 is convention-exact RW(2016) stepdown — 0.0 max dev vs an
    independent transcription of Algorithm 4.1 on 12 designed + 500 randomized cases (ties, discrete stats,
    negatives). Survey overstatements corrected: upstream R cross-check is `rtol=1e-7`, one case, skipped
    without R; no tie case upstream. pyfixest is |t| two-sided ONLY.
  - (b) multtest source read: identity permutation inside B CONFIRMED; **float32 claim REFUTED** (`-DUSEDOUBLE`
    on every branch, EPSILON ≈ 2.7e-14, tolerance ~1e-13 not 1e-7); the "convention mismatch" is bookkeeping —
    `count/B_mt` with identity ≡ `(c+1)/(B+1)` with B_mt = B+1 (verified identical arrays).
  - (c) RW oracle covers WY maxT for the KERNEL only (order → successive max → `>=` count → +1/(B+1) → cummax
    → unsort: same function). It cannot see null generation, centering, studentization, subset pivotality,
    NaN discipline, one-sided variants, or minP. The statistical risk lives in the null (P7a seam).
  - **Oracle verdict (Benjamin): A** — P7b kernel RED = exact (0-tolerance) match to frozen pyfixest 0.60.0
    triplets `(t, t_boot, p_adj)` (S∈{5,10}, B∈{99,999}, ties, negatives, correlated null; seed set in
    `weak-spots/t2/rw_compare_results.json`); null validated by N6 calibration (FWER ≤ α AND power >
    Bonferroni at ρ=0.9) + a unit test that the SAME row index is applied to every column. No multtest run.
  - Bundled: minP OUT of scope (no native-Python oracle; studentized maxT suffices; record that R
    `multtest::mt.minP` is the only faithful reference); one-sided alternatives validated against the hand
    transcription (signed max), not pyfixest; fixtures = permanent kernel triplets + P7a null matrix for a
    seeded N6 panel marked regenerable.
  - Survey/plan text corrections to carry: multtest is double precision; mismatch is a relabeling; the
    0-tolerance evidence is ours, not upstream's.
  - **D.1 didactic gate CLOSED**: the four items walked through with numbers (`d1_examples.py`) and confirmed
    by Benjamin — (5/15.1) shared-row-index null: per-column resampling fabricates independence (cutoff 2.86
    ≈ Bonferroni vs 2.44 joint; FWER 0.017 vs 0.051 at ρ=0.9); (6) studentization: raw-statistic max is owned
    by the noisiest strategy (effect t=3.37 missed raw, caught studentized), Eq-5 centering at the original
    estimate removes subset pivotality; power measured against injected alternatives; (7) Gaussian copula
    with fabricated ρ=0.1 collapses to Bonferroni (FWER 0.017 vs maxT 0.042 under t(3) factor) — damage today
    is lost power, anti-conservative only if assumed ρ > truth; (15.2-15.4) stepdown gains power at no size
    cost (0.853→0.870, FWER 0.034→0.052), cummax enforces monotone adjusted p, +1 floors p at 1/(B+1),
    untested critical_values are NaN never 0.0. Decisions confirmed: shared-row-index null, studentized
    statistics with Eq-5 centering, true maxT replacing the copula, dual path removed.
  - Evidence: `weak-spots-evidence/T2_EVIDENCE.md`.
- [x] Topic 3 verdicts (2026-08-21):
  - Framing correction: P6 is NOT on main — it is PR #6 (`feat/p6-position-sizing`, open). Studied that code.
  - Density-term concern CONFIRMED in theory and by brute force (40 cells, 5 heavy-tail regimes, 2e6-path
    reference, 400 reps): the binomial sizing `n=(z/err)²·p(1−p)` controls RANK precision exactly (matches
    to 3 decimals); VALUE precision = err/f(q), realized half-width 0.16×–2.44× of the nominal ±0.01.
    As shipped (n=9603, ruin term dominates) CAR p95 is NOT under-sized anywhere; max_dd p99 borderline in
    t3 small-nT (needs ~12k). The CAR-only target (1824) IS under-sized in heavy tails (coverage 0.59–0.81)
    — it does not govern today but `n_sims_target_car` records a misleading number.
  - **Verdict (Benjamin): A+C.** Keep the sizing formula; document the typed fields as RANK (probability)
    precision, add the guard `err < (1−p)/2`; ADD exact distribution-free order-statistic confidence
    intervals as typed fields for CAR p95 and max_dd p99 (verified coverage 0.935–0.98). Rationale: tail
    imprecision is information the sizing must surface, not hide behind a KDE-driven n top-up (B rejected:
    data-dependent n, new knob, 2–4× cost, cache-key churn).
  - Smells to fix alongside: `confidence` conflates quantile level and CI level; max_dd p99 is unsized.
  - LSPM oracle: NOT worth it — LSPM never computes a quantile (exact enumeration of P(maxDD≥D|h) for
    NR^h ≤ 2.25e6, else weighted sampling; h>10 is DEoptim extrapolation). Same enumeration is ~30 lines
    of numpy if an independent-authorship check of the drawdown definition is ever wanted.
  - Routes to: PR #6 follow-up tasks. Evidence: `weak-spots-evidence/T3_EVIDENCE.md`.
- [x] Topic 4 verdicts (2026-08-21):
  - Survey's "no implementation exists" REFUTED: `scikit-dimension` (BSD-3) `skdim.id.lPCA(ver="participation_ratio")`
    is formula-identical. Roy-Vetterli "effective rank" is the Shannon form — a different quantity; design D5
    prose and tasks 10.2/10.10 mislabel PR as "effective rank" → rename to "participation ratio".
  - **Oracle verdict (Benjamin): B** — closed-form fixture battery (identity ⇒ N, all-ones ⇒ 1, k-fold
    duplicates ⇒ m, equicorrelation closed form, AR(1) Toeplitz with exact ‖R‖_F², noise-perturbed
    continuity, N>T singular, random) PLUS a one-off frozen cross-check against skdim in a scratch venv.
    skdim is NOT a repo dependency. Tolerances: 1e-9 abs vs closed forms; 1e-12 rel eigen-vs-Frobenius.
  - Implementation notes ratified with the verdict: compute `N_eff = N²/‖R‖_F²` (Frobenius form, no
    eigendecomposition; agrees with eigvalsh to 1e-15 rel); build duplicate-column fixtures from a
    QR-orthogonalised base (raw data duplicates undershoot m by O(1/√T)); the `min(N,T)` cap can never
    bind (Cauchy-Schwarz: N_eff ≤ rank(R) ≤ T−1) → replace clamp with an invariant assert `N_eff ≤ T−1`.
  - Evidence: `weak-spots-evidence/T45_EVIDENCE.md`.
- [x] Topic 5 verdicts (2026-08-21):
  - Phipson-Smyth gap is bounded by `1/(m_t+1)`, INDEPENDENT of m (valid replicate count). Exact port
    reproduces the paper's Table 1 to 4.7e-10 and matches `statmod::permp`. For bar/block permutations
    and bootstrap (m_t ~ T!) the leading term `(b+1)/(m+1)` IS exact in float64 for every m the pipeline
    can emit. Plan's "m as low as ~15" premise was wrong: with `MAX_INVALID_PERMUTATION_FRACTION=0.5`
    and B=1000 the floor is ~500. CLOSED — document, no primitive change.
  - Only small-m_t path was D4's circular rotation null (m_t+1 = T). RESOLVED by D4 verdict below:
    block re-placement as the primary null (m_t astronomically large) dissolves the gap.
  - **D4 verdict (Benjamin, 2026-08-21)**: monkey null = **block re-placement** of the real position
    series (keeps n_trades and the full duration distribution; randomizes order and placement), NOT
    rotation as default. Rationale: the test answers "is there edge in general"; entry/exit attribution
    belongs to M6. Rotation stays as an optional variant. Keep it simple now; escalate later if wanted
    to "smart" event-distribution nulls (clustering / burstiness) — recorded as a future escalation, not
    in scope. Davey's recipe (book pp.109-113, Appendix A) verified: matches only mean duration via
    uniform[0, 2*holdbars] with hand-tuned entry odds — rejected for the knob/confounder reasons.
  - Side finding (DG1 violation): `wf_permutation_layer.py:618` computes `(n_above+1)/(B+1)` inline
    with attempted B instead of calling the resampling primitive. Follow-up fix task.
  - Evidence: `weak-spots-evidence/T45_EVIDENCE.md` (session 6cbc744b).

## Follow-up tasks routed from the session (2026-08-21)

Evidence in `weak-spots-evidence/` — RECONSTRUCTED from the orchestrator's context after an external `/tmp` cleanup deleted the scratchpad (2026-08-21). T1/T2 are near-verbatim; T3/T45 are from the agents' final reports. All scripts and the pyfixest fixture seed JSON were lost and must be regenerated (F3/F4).

| # | Task | Routes to |
|---|---|---|
| F1 | Fix `docs/STATISTICAL_AUDIT_REVIEW.md:35`: `MinBTL ≈ (E_N/SR_target)² < 2·ln N / SR_target²` | docs, before P10 |
| F2 | Rename "effective rank" → "participation ratio" in design D5 prose, tasks 10.2/10.10 | design/tasks, before P10 |
| F3 | P10 briefing: shared `expected_max_std_normal(N)` primitive; pluggable variance term (2014 now, 2025 tracked); `SR_target` param; V[SR̂] per-period; oracle O2 fixtures; N_eff Frobenius form + closed-form battery + one-off skdim cross-check; assert `N_eff ≤ T−1` instead of clamp; FLAG 2025 uses Shannon effective rank | P10 pre-phase briefing |
| F4 | P7b briefing: kernel RED = frozen pyfixest 0.60.0 triplets at 0 tolerance (regenerate from the case design in T2_EVIDENCE.md §A — the seed json was lost); N6 calibration + same-row-index unit test for the null; minP out; one-sided via hand transcription; NaN critical_values; route counts through `resampling_p_value` | P7b pre-phase briefing (P7a unblocked by D.1) |
| F5 | D4 implementation: block re-placement null as primary, rotation optional; scoring through `run_backtest`; m_t astronomically large → leading-term p-value exact | D4 task |
| F6 | DG1 violation: `wf_permutation_layer.py:618` inline `(n_above+1)/(B+1)` with attempted B → call `resampling_p_value` | fix task |
| F7 | PR #6 follow-ups: document `n_sims` fields as RANK precision + guard `err < (1−p)/2`; add exact order-statistic CI fields for CAR p95 / max_dd p99; split `confidence` into quantile level vs CI level | PR #6 |
| F8 | Survey corrections: multtest is double precision (tol ~1e-13); "convention mismatch" is a relabeling; pyfixest 0-tolerance evidence is ours; skdim implements the participation ratio; 3-package PSR bias is ~1e-4 daily not 1e-7; ml4t DSR entry point is the 2025 variant | `research/reference-implementations-survey.md` |
