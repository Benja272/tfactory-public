# T4/T5 Evidence — N_eff participation ratio; Phipson-Smyth exact p-value (weak-spots plan, Topics 4-5)

> **Reconstruction note.** The original evidence file and scripts were lost with the session scratchpad
> (external `/tmp` cleanup, 2026-08-21). Rewritten from the validation agent's final report. Numbers are as
> reported. The fixture battery and the exact Phipson-Smyth port must be regenerated (P10 / documentation
> tasks) — the closed forms and the exact expression below are sufficient to do so.

Date: 2026-08-20. Ran on the repo `venv/bin/python` with nothing installed (root disk was full; no scratch
venv). No repo file touched.

---

## Topic 4 — N_eff participation ratio `(Σλ)²/Σλ²` (design D5, feeds P10)

**(a) "No reference implementation exists" — REFUTED.** `scikit-dimension` 0.3.7 (BSD-3, released
2026-08-03) ships `skdim.id.lPCA(ver="participation_ratio")` = `sum(ev)²/sum(ev²)`, formula-identical. It
works on covariance/PCA eigenvalues; pass `fit_explained_variance=True` with correlation eigenvalues to match
D5. Heavy deps (numba, sklearn, matplotlib). Roy–Vetterli "effective rank" is the Shannon-entropy form — a
different quantity (survey §13 is right on that); design D5 prose and tasks 10.2/10.10 call the participation
ratio "effective rank" — mislabel, rename.

**(b) Closed-form fixture battery (computed; both `eigvalsh` and `tr(R)²/‖R‖_F²` hit closed forms to
≤ 1.1e-13; eig vs Frobenius agree to ≤ 1e-15 rel):**

| Fixture | Closed form | Note |
|---|---|---|
| identity N×N | N_eff = N | |
| all-ones (rank 1) | 1 | |
| k-fold duplicated columns, N = k·m orthogonal blocks | m | build from a **QR-orthogonalised** base; raw data duplicates undershoot m by O(1/√T) (m=25, k=8, T=400 → 23.54; orthogonalised → exact 0.0) |
| equicorrelation ρ | `N² / ((1+(N−1)ρ)² + (N−1)(1−ρ)²)` | λ₁ = 1+(N−1)ρ, rest 1−ρ |
| AR(1) Toeplitz, R_ij = ρ^|i−j| | `N_eff = N² / ‖R‖_F²` with exact `‖R‖_F² = N + 2·Σ_{k=1}^{N−1} (N−k)·ρ^{2k}` | identity check Σλ = N |
| noise-perturbed rank-m | continuity as noise → 0 | |
| N > T singular | finite, ≤ T−1 | |
| 300 random correlation matrices | eig vs Frobenius | ≤ 1e-15 rel |

Key identity: `Σλ² = ‖R‖_F²` and `Σλ = tr(R) = N` ⇒ `N_eff = N² / ‖R‖_F²` — **no eigendecomposition
needed** (O(N²), no convergence concerns). Numerically preferable implementation.

Second gotcha: by Cauchy–Schwarz `N_eff ≤ rank(R) ≤ T−1`, so the `min(N, T)` cap can **never bind**
(verified on 300 cases) → replace the clamp with an invariant assert `N_eff ≤ T−1`.

Proposed tolerances: abs 1e-9 vs closed forms; rel 1e-12 eig-vs-Frobenius.

**(c) Repo:** no N_eff code yet; conventions only in design/tasks/spec.

**Verdict (Benjamin, 2026-08-21): option B** — closed-form battery + one-off skdim cross-check in a scratch
venv (never a repo dependency); Frobenius form; rename to "participation ratio"; assert instead of cap.
FLAG (from T1): the 2025 López de Prado et al. paper uses Roy–Vetterli Shannon effective rank / clustering
for effective trials — not reopened.

---

## Topic 5 — Phipson & Smyth (2010) exact permutation p-value vs `(b+1)/(m+1)`

**Paper (Stat. Appl. Genet. Mol. Biol. 9(1) Art. 39; arXiv 1603.05766).** With m permutations drawn WITH
replacement from m_t possible permutations and b of them ≥ observed:
- Eq. (1) exact: `p_e = mean over b_t = 0..m_t of F(b; m, (b_t+1)/(m_t+1))` (F = binomial CDF);
- Eq. (2) integral form: `p_e = p_u − ∫₀^{0.5/(m_t+1)} F(b; m, p) dp`, with `p_u = (b+1)/(m+1)`.
`statmod::permp` (R source read) matches exactly (`total.nperm = m_t+1`; 128-node Gauss–Legendre when
> 10000). The Python port reproduced the paper's Table 1 to **4.7e-10** and the statmod example gap
**0.5/462**. (A closed-form incomplete-beta integral was used, cross-checked against Gauss–Legendre.)

**Our primitive:** `src/simulation/resampling.py:106` `p_u = (n_better+1)/(n_valid+1)`. Guard:
`MAX_INVALID_PERMUTATION_FRACTION = 0.5` over attempted; default B = 1000 → smallest n_valid with defaults
≈ **500**, not ~15 (15 would need a caller B ≈ 30). Plan premise corrected.

**Gap:** `0 ≤ p_u − p_e ≤ 1/(m_t+1)` (integral term ≤ 0.5/(m_t+1)) — **independent of m**. Small m after
attrition does not matter; only m_t does. For bar/block permutations m_t ~ T! → gap exactly 0 in float64 for
every m the pipeline can emit. **Leading term = exact. Closed.** Verdict flips at α = 0.05 happen only when
p_u == α exactly (m+1 divisible by 20, e.g. n_valid = 99, 999) — a `<` boundary artifact, none with m_t ≈ ∞.

**Only small-m_t path:** D4's circular-rotation null (m_t+1 = T rotations, drawn with replacement): gap ≤
0.5/T (2e-3 at T=250), up to 4% relative at α-scale, p_min overstated 12× at b=0. No sign-flip tests exist
in `src/`. **Resolved by the D4 verdict** (block re-placement as the primary null → m_t astronomically
large); drawing rotations WITHOUT replacement would also make p_u exact (paper §5).

**Side finding (DG1 violation):** `wf_permutation_layer.py:618` computes `(n_above+1)/(B+1)` inline with
attempted B, bypassing the primitive → plan follow-up F6.

**Verdict (Benjamin, 2026-08-21):** document-and-close for permutation/bootstrap layers; D4 null = block
re-placement (rotation optional); fix wf:618.
