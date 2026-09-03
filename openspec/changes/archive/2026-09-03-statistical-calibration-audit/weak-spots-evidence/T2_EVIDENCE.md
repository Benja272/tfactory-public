# T2 — Westfall-Young / Romano-Wolf oracle strategy: independent validation evidence

> **Reconstruction note.** The original file and artifacts (`rw_oracle_compare.py`, `rw_compare_results.json`
> — the 12 frozen designed cases, `d1_examples.py`, `d1_example3b.py`, fetched multtest sources, paper
> texts) lived in the session scratchpad, which was deleted by an external `/tmp` cleanup on 2026-08-21
> before they were copied. Rewritten from the orchestrator's verbatim read of the original; numbers are as
> reported there. **The pyfixest 0.60.0 kernel fixture triplets must be regenerated** (P7b task F4) using
> the case design in §A; the hand transcription of RW Algorithm 4.1 is specified in §C.

Date: 2026-08-20. Scope: Topic 2 of the weak-spots plan + didactic prep for gate D.1 (registry items 5, 6, 7,
15.1-15.4 in `docs/STATISTICAL_AUDIT_REVIEW.md`). Scratch venv: pyfixest 0.60.0, Python 3.12. No repo file
modified.

## Verdict table

| # | Claim (survey / plan) | Verdict | One-line evidence |
|---|---|---|---|
| a1 | `pyfixest._get_rwolf_pval` is convention-exact RW(2016) stepdown | **CONFIRMED** | 0.0 max-abs-dev vs an independent transcription of Algorithm 4.1 (UZH WP219) on 12 designed cases (S=5,10; B=99,999; ties; negative t) + 500 randomized cases incl. ties/discrete stats |
| a2 | "cross-validated vs R `wildrwolf` at 0 tolerance" | **PARTIAL** | upstream `test_stepwise_function` uses `assert_allclose` with default `rtol=1e-7`, one case (S=5, B=1000, seed 33), `skipif` R/wildrwolf missing — does not run in default CI |
| a3 | "includes a tied-statistics case" upstream | **REFUTED** (minor) | no tie case upstream; ties verified HERE (exact ties in observed stats, discrete boot stats, 3! relabeling invariance = 0.0) |
| b1 | multtest `mt.maxT`: `count/B` with identity permutation inside B | **CONFIRMED** | `sampling.c` `create_sampling`: `set_permu(&l_pa,0,L)` then `for(i=1;i<B;i++)` random; `mt.c` `adj_by_T`: `Adj_P[i]=count1[i]/total1[i]`, no `+1`; cummax after |
| b2 | multtest stores statistics as C `float32`, ≈1e-7 noise | **REFUTED** | `src/Makevars` = `PKG_CFLAGS=-DUSEDOUBLE` on devel, RELEASE_3_22, 3_21, 3_10 → `mt.h` `#define float double`, `EPSILON (120*DBL_EPSILON)` ≈ 2.7e-14. Fixture tolerance from multtest ~1e-13, not 1e-7 |
| b3 | "convention MISMATCH that must be budgeted for" | **PARTIAL → reframed** | with identity inside, `(#random ≥ +1)/B_mt` ≡ RW's `(count+1)/(B_rand+1)` with `B_rand = B_mt − 1`. Verified identical arrays at B_mt=1000 vs B_rand=999. Bookkeeping, not a different estimator |
| c | RW oracle "covers" WY maxT (same successive-max machinery) | **PARTIAL** | TRUE for the stepdown kernel; FALSE for everything upstream (null generation, centering, studentization, subset pivotality, identity-row convention). §C |
| c' | WY minP has a viable oracle | **PARTIAL** | no native-Python faithful oracle (pyfixest, mne, statsmodels, scipy checked). R `multtest::mt.minP` (LGPL, run-only, double) viable as one-off; `pyfixest._get_wyoung_pval` is shape-only (`/B`, no +1, takes boot p-values; returns multiples of 1/B — verified 28/1000, 353/1000, 494/1000) |
| d | repo state | §D | copula WY + per-column nulls + dual path still present; P7a/P7b tasks `[ ]`; shared-row-index primitive exists only in `calibration/null_generators.py` |

## A. pyfixest `_get_rwolf_pval` — what it does, exactly

Source `pyfixest/estimation/post_estimation/multcomp.py` (0.60.0):
1. `t = |t|`, `t_boot = |t_boot|` unconditionally → **two-sided only**. A signed one-sided transcription
   diverges by up to 0.993 on an all-negative vector. For `Alternative.GREATER`, pyfixest cannot be the oracle.
2. `stepdown_index = argsort(t)[::-1]`. Ties: order among tied hypotheses does not change the output because
   cummax equalizes them (exhaustive relabeling, max dev 0.0). Observed statistic is **not** included in the
   null rows; the `+1` plays that role.
3. `p_init = min(1, (#{max over remaining cols ≥ t_s} + 1)/(B+1))`, with `>=` (ties in the null count
   against the hypothesis — the conservative, RW-literal choice).
4. Monotonicity: running max in stepdown order, unpermuted via `argsort(argsort)`.
5. Code smell: `pinit = corr_padj = pval = np.zeros(S)` aliases ONE array; cummax done in place. Correct today,
   fragile under refactor — freeze numbers rather than import the symbol.

Paper numbering: Algorithm **4.1** in UZH WP219; CRW 2020 and the registry cite "Algorithm 4.2 of Romano and
Wolf (2016)" (published SPL numbering). Same steps.

**Designed cases (to regenerate the fixture set):** gaussian S∈{5,10}×B∈{99,999}; correlated null +
injected H1 (same grid); tied observed `(2, 2, 2, 0.5, −2)` with discrete boot stats at B=99 and 999;
all-negative observed at B=999. All 12 gave `exact=True`, max dev 0.0. Randomized sweep: 500 cases,
S∈[2,11], B∈[20,599], 30% with ties, 50% discrete → worst dev 0.0.

## B. multtest `mt.maxT` — what the source actually does

- Sampling (`sampling.c:create_sampling`): random mode stores permutation 0 = the ORIGINAL labels, then B−1
  random draws (`fixed.seed.sampling="y"` default). Complete enumeration also starts at the identity.
- Kernel (`mt.c:adj_by_T`): sorts by observed stat (`cmp_abs`), then per resample walks from the LEAST
  significant upward keeping the successive max `qT`; `count1[i]++` if `qT >= |T[i]| − EPSILON`;
  `Adj_P = count1/total1`; then `Adj_P[i] = max(Adj_P[i], Adj_P[i-1])`. Sample 0 is the identity →
  `count1 ≥ 1` always → floor `1/B`.
- Precision: `-DUSEDOUBLE` on every branch checked, so all `float` are `double`; the real tolerance driver
  is the EPSILON slack on `>=` (near-exact ties only). **Survey §10 / Oracle pattern item 5 / Case Study 2
  are wrong on float32.**
- `side ∈ {abs, upper, lower}` supported (unlike pyfixest).
- Equivalence: multtest(B_mt) == pyfixest(B_mt − 1 random rows) exactly (verified S=6).

## C. Does an RW oracle "cover" WY maxT? Precise decomposition

Shared kernel K(t, t_boot): order by |t| desc → for step s, `q_s^(b) = max_{j ≥ s} |t*_{r_j, b}|` →
`p_init(s) = (#{b : q_s^(b) ≥ |t_{r_s}|} + 1)/(B+1)` → `p_adj = cummax(p_init)` → unsort.
WY 1993 step-down maxT (Alg 2.8; multtest `adj_by_T`) computes exactly K with the `+1` bookkept as the
identity row. RW 2016 Alg 4.1 computes exactly K.

| Part of a WY-maxT implementation | Validated by a frozen pyfixest `(t, t_boot) → p_adj` fixture? |
|---|---|
| ordering, successive max, `>=` count, `+1/(B+1)`, cummax, unsort | **YES, exactly** (0-tolerance) |
| `critical_values` NaN discipline for untested hypotheses (15.2) | NO — own unit test |
| single-step maxT (max over ALL columns for every s) | NO — hand-derive; not RW |
| one-sided variants | NO (pyfixest is |·| only) |
| null generation: shared row index across columns (item 5) | NO — the oracle consumes the matrix |
| Eq-5 centering `(θ̂*−θ̂)/σ̂*` and studentization (item 6) | NO — outside the function |
| subset pivotality | NO — property of DGP+null, not of K |
| identity-row convention / p floor | NO by the oracle; YES by the §B equivalence |
| minP branch | NO — different kernel (successive MIN of per-column p-values) |

Bottom line: "validate maxT via the RW oracle" is sound for the *kernel* and silent for the *null*. P7a's
shared-index + centering is where the statistical risk lives; it must be validated by calibration (N6 FWER +
power), not by a kernel fixture.

## D. Repo state at 2026-08-20 (file:line)

- `src/simulation/westfall_young.py`: Gaussian copula — `_generate_correlated_resamples:188` MVN → `norm.cdf`;
  `_rank_correlation_estimate:180` hardcodes `0.1`; step-down minP without `+1`/cummax (`:240`), early `break`
  leaves trailing `0.0` (`:226`). No test references it.
- `src/simulation/romano_wolf.py`: unstudentized (`stepdown_procedure:86`), no adjusted p-values
  (`RomanoWolfResult:24`), `critical_values = zeros` + break (`:144,:173`), `_estimate_power:192` measures
  null rejections, `_test_statistics_to_pvalues:452` plain `mean(null >= stat)` (p=0 reachable).
- `src/simulation/multiple_testing.py:145` dual path (`n_strategies*n_bootstrap > 5000`);
  `hypothesis_families.py` `_permute_returns:390`, `_residual_bootstrap:404`, `_block_bootstrap:425` per-column.
- Shared-index null: only in `src/simulation/calibration/null_generators.py` (`NullSample.shared_row_index:46`,
  `N6EquicorrelatedPanel:221`); production does not consume it. P7a (7a.1-7a.9), P7b (7b.1-7b.12) all `[ ]`.
- P7a→P7b interface per tasks.md: 7a.6 "Eq-5 null statistics as a typed output", consumed by 7b.5.
- P2 primitive: `src/simulation/resampling.py:63` `resampling_p_value(observed, null_stats, alternative,
  n_attempted)` → `(n_better+1)/(n_valid+1)`, drops non-finite. Routing K's count through it gives the pyfixest
  convention for free; `TWO_SIDED` compares `|null| >= |observed|` — same as pyfixest.
- Existing tests: `tests/integration/test_romano_wolf_fwer_control.py:573` asserts FWER ≤ α+0.05 on 100 runs
  (unfalsifiable); `tests/unit/test_advanced_methods.py` type/range only.

## E. D.1 didactic brief (registry items 5, 6, 7, 15.1-15.4)

**(1) Shared-index (joint) nulls vs per-hypothesis nulls — item 5 / 15.1.** Ten strategies, all true-null,
correlated at ρ=0.9, T=250. ONE bootstrap index vector applied to every column: 95% cutoff of max|t| =
**2.44**. Separate index per column: **2.86** — indistinguishable from Bonferroni (2.83) because per-column
resampling silently creates independence. Under the true ρ=0.9 world the joint cutoff gives FWER 0.051; the
per-column cutoff **0.017** — three times too conservative. A permutation test is exact iff the joint law is
invariant under the resampling group; for a panel the exchangeable unit is the ROW (Anderson 2001; White 2000
and Hansen 2005 reuse the same time indices across models). Item 15.1's dual path means the same portfolio
gets the 2.44 world or the 2.86 world depending on `n_strategies × n_bootstrap > 5000`.

**(2) Studentization — item 6.** Two true-null strategies; b has 10× the volatility of a. Raw-mean null
contributions: sd(a)=0.063, sd(b)=0.643 → the max of raw statistics is essentially always b; a's effective
cutoff is inflated ~6×. Inject a real effect in a (t=3.37): raw-statistic maxT does **not** reject (needs
|mean| > 1.27, has 0.22); studentized maxT does (cutoff 2.16 in t-units). CRW Eq. 4 (studentize) and Eq. 5
(center the bootstrap at the ORIGINAL estimate) make the null a null for every hypothesis at once without
subset pivotality. Power must be measured against INJECTED alternatives, never against null draws.

**(3) maxT vs Gaussian copula — item 7.** The copula maps p-values to z-scores and simulates an MVN; ours
fabricates ρ=0.1. Heavy-tailed t(3) common factor (true ρ≈0.8, tail-dependent), S=8: copula(ρ=0.1) FWER
**0.017**, true maxT **0.042**. The copula collapses to Bonferroni — the "correlation-aware" promise is
fiction. Fairness: with the *estimated* Pearson ρ at T=300 the copula tracks maxT within MC error even under
t(3) (FWER 0.044 vs 0.039; power 0.853 vs 0.836). Honest statement: the copula fails by construction (no FWER
guarantee, ignores non-Gaussian margins and tail dependence, ρ invented); visible damage in typical regimes
is **lost power**; anti-conservative only when assumed dependence exceeds the truth.

**(4) Power vs size — items 15.2-15.4.** FWER control is a SIZE statement. Stepdown buys power at no size
cost: S=6 with two true effects, B=499: single-step FWER 0.034 / power 0.853; stepdown FWER 0.052 / power
0.870 (same null matrix). Once the strongest hypothesis is rejected, its column leaves the max, so the next
cutoff drops. cummax on adjusted p-values (15.3) prevents a LATER hypothesis reporting as more significant
(RW Remark 4.1). The `+1` (15.4) keeps p ≥ 1/(B+1). `critical_values` for untested hypotheses (15.2) are
NaN, never 0.0.

## F. Decision fork — P7b oracle plan (as presented)

- Fork 1 (kernel RED): (i) monotone + range only — weak; (ii) exact match to frozen pyfixest 0.60.0
  reference, 0 tolerance — recommended for the kernel only; (iii) (ii) + multtest one-off at B_mt = B+1 —
  marginal given §B.
- Fork 2 (null validation, P7a seam): N6 calibration (FWER ≤ α AND power > Bonferroni at ρ=0.9) + unit test
  that the SAME row index hits every column.
- Fork 3 (fixtures): (A) `(t_stats, boot_t_stats, p_adj)` triplets from pyfixest — permanent; (B) also the
  P7a null matrix for a seeded N6 panel — regenerable; (C) both.
- Fork 4 (minP): out of scope, record "no native-Python oracle; R multtest::mt.minP is the only faithful
  reference"; studentized maxT suffices.
- Fork 5 (one-sided): hand transcription (signed max), not pyfixest.

Survey/plan corrections to carry: multtest is double precision (tol ~1e-13); `count/B` with identity inside
IS `(c+1)/(B+1)` with B_mt = B+1; pyfixest's upstream R check is `rtol=1e-7`, one case, skipped without R —
the 0-tolerance evidence was this comparison.

**Verdicts (Benjamin, 2026-08-21): Fork 1 (ii) + Fork 2 + Fork 3 (C) + Fork 4 out + Fork 5 hand; D.1 CLOSED.**
See plan Outcomes, Topic 2.
