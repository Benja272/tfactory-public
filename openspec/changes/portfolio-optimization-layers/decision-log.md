# Decision log — portfolio-optimization-layers and the multi-asset validation goal

Every material decision taken autonomously under the 2026-09-29 goal directive, for review at
the end. Format: chosen option first, alternatives, reason. Each entry is mirrored to project notes.

## D-001 — Ledger resets are pre-authorized for the remaining slices (2026-09-29)

- **Chosen**: the orchestrator runs `gentle-ai sdd-attempt reset` itself before each remaining
  slice (C, D, E, F), recording the reason and actor on the ledger and here.
- **Alternatives**: ask the maintainer before each reset (the 2026-09-27 request).
- **Reason**: the goal directive explicitly pre-authorizes resets so the work runs without
  per-slice interruption. The ledger holds one objective per change, so a reset is the only
  way to open the next work unit after a `passed` settle. Nothing is discarded by a reset.
- **Record**: `pol-c-reset-1` (generation 3 reopened, revision `sha256:43fb6eaf…`).

## D-002 — Worker model routed by task difficulty (2026-09-29)

- **Chosen**: the orchestrator never writes code. Statistical or architectural slices (C panel
  L2, D per-window re-optimization and causality guard, E kernel and Besag-Clifford, strategy
  signal redesign) go to `opus` workers; mechanical work (docs, CLI plumbing, grid edits,
  report fields) goes to `sonnet`; copy-style work goes to `haiku`. Verification runs use
  bounded `sonnet` workers.
- **Alternatives**: the default SDD table (`sonnet` for every apply phase); a single model.
- **Reason**: the user asked to optimize token spend by difficulty. The permutation null,
  the causality guard and the GPU kernel are where a cheaper model is most likely to produce
  a subtly wrong statistic; the rest is plumbing.

## D-003 — Scope additions ship as a stacked follow-up PR, not inside the SDD change (2026-09-29)

- **Chosen**: the three goal additions that are outside the archived tasks.md scope (panel
  CLI entry, RSI Range panel adaptation and trade-count redesign, statistical-validity
  visibility in panel reports) are implemented on a branch stacked on
  `feat/portfolio-optimization-layers` and opened as a second PR targeting the first.
- **Alternatives**: fold everything into the single `size:exception` PR.
- **Reason**: the size exception was granted for the SDD change as specified. Adding a CLI, a
  strategy redesign and report work to the same PR would make the adversarial review of the
  panel L2/L3 statistics harder, which is the part that must be reviewed carefully. The goal's
  "ONE PR" wording applies to the change; the additions are a distinct work unit.

## D-004 — Universe and design/validation split for the RSI Range redesign (2026-10-01)

- **Chosen**: US energy large caps on daily bars, last 3650 days (2016-10-03 to 2026-09-30,
  2512 aligned bars each). Twelve names, split into two DISJOINT sets fixed before any
  signal-design change is evaluated:
  - **Development set (4)**: XOM, COP, SLB, KMI. Used only to redesign the signal and grid so
    that trade frequency rises across the grid, not just at its loosest corner.
  - **Held-out validation set (8)**: CVX, EOG, OXY, DVN, HAL, PSX, VLO, WMB. Never used during
    design; the final L1→L5 panel run and all reported verdicts come from this set only.
  - Excluded: MPC (duplicates VLO and PSX at 0.83-0.86 correlation), XLE (holds the other
    names), HES (delisted 2025-07), BKR (listed 2017-07).
- **Alternatives**: two sets of 6 (rejected: the goal requires at least 8 symbols in the
  validated universe, and design iteration only needs to measure trade frequency, which works
  on any N); a time split on the same symbols (rejected: the pipeline already splits in time
  inside each run, and a symbol split is the only one that is independent of the per-window
  machinery); a cross-sector universe (rejected for now: a range strategy's regime assumptions
  are sector-specific and a mixed panel would hide that).
- **Reason / evidence** (probe on the CURRENT strategy, 320-combo grid, pooled threshold 100
  trades over the full period and 60 over the 60% in-sample prefix, independent of N):
  per asset the median combo trades 0.4-0.6 times per year and the best 3.2-4.6; the best combo
  (RSI period 10, openness 2, lookback 60, min/max frequency 2/10) pools about 250 trades on
  any 6 names and 325 on 8, but only 10-26 of 320 combos clear 2x the threshold at N=6-8 and
  the median combo pools 29-71 trades. Mean pairwise correlation of daily log returns is 0.69
  (min 0.50, max 0.86), so effective N is well below nominal N. The redesign target is
  therefore a grid whose median combo clears the pooled gate on the held-out 8, with the
  selected combo at ≥ 2x, without relaxing the gate.

## D-005 — Slice C accepted with two documented deviations and a global cache token (2026-09-30)

- **Chosen**: accept the worker's reading of C.5 (a replicate is invalid only when the
  portfolio-wide min-trades gate leaves zero admissible grid columns, matching design §4) and
  the C.12 correction (per-asset price total return is telescoping-invariant under the joint
  permutation; the buy-and-hold strategy statistic is not, because Contract A never scores the
  first movement, so the test pins the true fact). Accept `panel_l2_replicate_search` as a
  global algo token even though it changes single-asset config hashes once.
- **Alternatives**: invalidate a replicate whenever any single column is gated (rejected: at
  P=36 most replicates would be invalid and Layer 2 would always be NOT_VALIDATABLE, and the
  null would search differently from Layer 1); scope the token to the panel path (deferred to
  Slice F docs, design §9 must list the token).
- **Reason**: the fresh-context gate returned 9 PASS and 1 CONCERN (the token). A one-time
  cache miss is harmless; a mis-sized test is not.
- **Evidence**: C.15 interim size study, 200 histories, 99 replicates, alpha inside the
  Clopper-Pearson interval at rho 0.0 (11/200), 0.5 (9/200), 0.9 (8/200). Ledger
  `pol-c-settle-1` passed.

## D-006 — Slice D accepted; pre-existing panel Layer 4 stitching bug fixed in passing (2026-10-01)

- **Chosen**: accept Slice D (34/34) including commit 60724df, which fixes a bug that was
  already on the panel path: Layer 4 null replicates were converted to price space and stitched
  onto log-space observed bars, leaving a level jump of about one log unit, so panel Layer 4
  could never reject on log-space universes. The fix stitches in the observed markets' space;
  the single-asset path is byte-identical (9bd3af0). A detector test fails on the old code.
- **Alternatives**: leave the bug for its own ticket (rejected: every D.30 size number would
  have been computed on a Layer 4 that cannot reject, making the evidence meaningless).
- **Carried concerns**: INCREMENTAL prefix reuse relies on the causal audit at the first
  boundary only, exactly as design §6 specifies; FIXED windows run cold. Any earlier panel
  Layer 4 verdict computed on a log-space universe before this change is suspect.
  `apply-progress.md`'s token table omits `signals_batch_contract` v1 and the
  `portfolio_return_series` v1→v2 bump; Slice F must list all six tokens in design §9.
- **Evidence**: full L1→L4 per-window size study (200 histories, B=99, P=36, 5 assets × 240
  bars, 3 windows, Clopper-Pearson 0.001): L2 10/3/5 and L4 12/10/15 of 200 at rho 0/0.5/0.9,
  all inside; power on a common-factor AR(1) panel: L2 47/200, L4 48/200. Fresh gate 10 PASS
  with 1 CONCERN. Ledger `pol-d-settle-1` passed.

## D-007 — Slice E accepted after one post-gate fix; Besag-Clifford and GPU additions ratified (2026-10-01)

- **Chosen**: accept Slice E (19/19) plus fix 6736c85: on an early-stopped Besag-Clifford
  prefix the zero-variance null guard is skipped (a stop at h exceedances already proves the
  null is not collapsed); the invalid-fraction guard still applies over the first L attempted
  replicates. Without the fix, `sequential_stop_h=1` with an exceedance on replicate 1 returned
  NOT_VALIDATABLE with p=NaN instead of FAIL with p̂=1. Also ratified, both beyond tasks.md:
  (a) near-tie CPU re-scoring of any device replicate within 1e-12 of the observed statistic,
  so a GPU host reports exactly the CPU p-value; (b) panel scoring refuses positions outside
  {-1, 0, 1} (int8 transport) instead of scoring fractional or NaN positions silently.
- **Alternatives**: require a minimum L before applying the std guard (rejected: arbitrary
  threshold; the exceedance argument is exact); drop near-tie re-scoring and accept device-
  dependent p-values at ties (rejected: verdicts must not depend on the host).
- **Carried to Slice F**: document the re-score guarantee's reliance on the measured 1e-12
  parity bound (observed max 1.9e-15, kernel at design scale); reconcile the tasks.md "Known
  spec/design conflict" note with apply-progress's statement that GP1 already reads corrected;
  list the six cache tokens in design §9 (five added or bumped by this change,
  `portfolio_permutation_joint` pre-existed); note that parity tests skip on CPU-only CI.
- **Evidence**: parity 1.9e-15 (26 assets × 1500 bars × 100 combos) and ≤4.2e-17 across three
  Layer 2 runs with identical p-values; Besag-Clifford size 0.0494 at α=0.05 over 20,000 null
  trials with 95% early stops (≈19 of 99 replicates); fast gate 1863; no new cache token
  (CPU path pinned bit-identical; panel persistent cache disabled). Fresh gate 10 PASS.
  Ledger `pol-e-settle-1` passed.

## D-008 — Warm-up requirement narrowed to one uniform length (2026-10-01)

- **Chosen**: the panel walk-forward spec states what was built and what tasks.md D.3 specified:
  one uniform warm-up length, `min(oos_start, warmup_bars)`, applied to every asset before
  `oos_start`.
- **Alternatives**: true per-asset warm-up lengths, each at least that asset's own lookback
  (rejected).
- **Reason**: D.3 was written as a uniform-warm-up regression, the panel evaluator needs
  calendar-aligned bars across assets, the per-asset lookback API is out of scope in the
  proposal, and no test or design section ever required per-asset lengths. The earlier spec
  wording was stronger than any task or test.

## D-009 — Judgment Day on PR #36 approved after two bounded fix rounds (2026-10-01)

- **Chosen**: run the project's dual blind review with receipt-driven review disabled
  (`disabled/unmanaged`, ledger in `judgment-day.md`), take round-one correction without asking
  (goal pre-authorization), and apply the deterministic cheap WARNINGs in the same bounded delta.
  JD-01 (exact oracle cross-check) was verified empirically before any fix: refuted as a present
  defect, hardened as a layout invariant. JD-06's round-1 fix introduced a reachable crash on a
  zero-variance OOS stream (judges contradicted; verified empirically) and was replaced in round 2
  by a typed `BootstrapStatus` skip.
- **Alternatives**: fix only confirmed-severe findings (none) and leave every WARNING (rejected:
  two of them violated the project's no-swallowing rule and three were one-line defects); a third
  fix round (not allowed by the protocol; not needed).
- **Open follow-ups**: JD-03/JD-04 GPU and host memory budgets; JD-05 typed domain refusal in
  `backtest.py` so the Layer 4 replicate loop can stop catching `ValueError`; JD-11 document that
  `selected_indices` may differ across devices within tolerance.
- **Evidence**: nine fix commits, final gates 1878 fast / ruff clean / 8 integration; both judges
  clean on round 2. `JUDGMENT: APPROVED`.

## D-010 — RSI Range panel redesign accepted: midline exit plus pruned grid (2026-10-01)

- **Chosen**: a long closes on the first bar after entry where RSI ≥ 50 (fixed at the
  oscillator midline, not a grid parameter; shorts mirror it when enabled); entry and the
  range filter are unchanged, so the strategy stays mean-reverting. One shared state machine
  serves the single, holding and batch paths (batch == single pinned bit for bit). The inert
  `max_frequency` parameter is removed. Grid pruned to the trade-producing region:
  rsi_period {8,10,12,14} × openness {1,3,5} × frequency_lookback {40,60} × min_frequency
  {1,2,3} = 72 combos, chosen by trade frequency and sanity only.
- **Alternatives**: a time stop (not needed to reach the target; left out to keep one exit
  rule); exposing the exit level in the grid (rejected: it would add a tuned degree of freedom
  with no range-strategy rationale); keeping the 320-combo grid (rejected: the midline exit
  alone moved the pooled median only from 20 to 30 trades; the dead regions were the problem).
- **Evidence (development set XOM, COP, SLB, KMI only; held-out never fetched; no return or
  Sharpe figures looked at)**: per-asset median trades/year 0.4-0.5 → 3.75-4.6; pooled
  against the unchanged threshold of 100 (full) and 60 (in-sample): median 20 → 169 (1.69×),
  best 164 → 332 (3.32×), combos clearing 2× 0 → 28 of 72; in-sample median 93 (1.55×), best
  193 (3.22×). Linear extrapolation to the held-out 8: median ≈ 338 (3.4×), best ≈ 664.
  Full tables in `strategies/cvx_rsi_range/PANEL_REDESIGN.md`. Commits 7d06cbb, 0a0786f,
  d6ab77b (rebased onto 29655f9 as part of the stacked branch).
- **Caveat**: `strategy_config.json` still names CVX (a held-out symbol) as the single-symbol
  default; panel runs pass `--symbols` explicitly, and no single-symbol run was made on it.

## D-011 — Held-out panel run recorded as an honest FAIL with sufficient trades (2026-10-02)

- **Chosen**: the final RSI Range verdict is the held-out run exactly as produced (CVX, EOG,
  OXY, DVN, HAL, PSX, VLO, WMB; design symbols XOM, COP, SLB, KMI declared and checked disjoint):
  L1 best combo 12/5/40/2 with 142 pooled trades against the in-sample threshold of 60 (2.37×),
  70 of 72 combos admissible; L2 FAIL at p = 0.886 with 1000/1000 valid replicates and a
  non-degenerate null; L3 29/29 windows admitted, 18 positive, pooled OOS −14.9% over 2318
  bars; L4 FAIL at p = 0.380, 1000/1000 valid; L5 diagnostic computed (block length 3,
  n_eff ≈ 773). No parameter, grid, gate or replicate count was touched after seeing the
  numbers. The generated `panel_validation_report.html` and `panel_summary.json` (44 KB) are
  committed as evidence, following the repository's practice of tracking `test_outputs/`
  reports.
- **Alternatives**: iterate the design on the held-out set (rejected: that would be the
  forking-paths contamination D-004 exists to prevent; any further design work must return
  to the development set and, ideally, a fresh held-out set); report only the markdown
  summary without the generated files (rejected: the files are the evidence).
- **Reading**: the redesign solved trade starvation; it did not produce a demonstrated edge.
  Roughly 89% of joint-permuted panels found a combo at least as good in-sample, and the
  pooled OOS statistic is negative. The goal's item (3) is met as written: a real verdict on
  L1, L2 and L3 with statistically sufficient trades.

## D-012 — Amendment to D-011: the held-out set stays in use under a look budget (2026-10-04)

- **Chosen** (maintainer decision): the eight held-out symbols (CVX, EOG, OXY, DVN, HAL, PSX,
  VLO, WMB) remain the validation set for further RSI Range iterations, under a fixed budget of
  **10 design looks** in total, the 2026-10-02 run being look 1 of 10. Each look is judged at
  the Bonferroni-corrected level **α = 0.05 / 10 = 0.005** on every gating layer (Layer 2 and
  Layer 4). Design decisions keep being made on the development set (XOM, COP, SLB, KMI) only;
  the held-out run returns a verdict, and its per-window or per-asset detail must not motivate
  a design change. This supersedes D-011's sentence that further work should move to a fresh
  held-out set.
- **Alternatives**: three looks at α = 0.0167 (rejected by the maintainer: the work is still
  exploratory and needs more attempts); folding the eight into the development set and taking
  a fresh held-out from another sector (kept as the fallback once the budget is spent);
  unlimited looks at α = 0.05 (rejected: Layer 2 corrects for the search inside the grid, not
  for the search across designs, so the reported level would be wrong).
- **Why 10 and not more**: with 1000 replicates the smallest attainable p-value is 1/1001 ≈
  0.001. At α = 0.005 a layer passes with at most 4 exceedances in 1000, which is still
  resolvable; at 20 looks (α = 0.0025) it would pass with at most 1, too coarse to mean
  anything. Raising the budget beyond 10 requires raising the replicate count first (at least
  5000 for 20 looks). Bonferroni is conservative when the designs are correlated; that is the
  accepted price of a simple, pre-declared rule.
- **Look log** (append one row per held-out run, never edit a past row):

  | Look | Date | Design | L2 p | L4 p | Verdict at α = 0.005 |
  |---|---|---|---|---|---|
  | 1 | 2026-10-02 | midline exit, 72-combo grid (D-010) | 0.886 | 0.380 | FAIL |

- **Open item**: the panel CLI runs with the default α = 0.05; until an `--alpha` flag exists,
  the report's own verdict line is read against 0.005 by hand and the look log is the record.

## Maintainer validation record (2026-10-02 to 2026-10-04)

Reviewed one by one with the maintainer after the autonomous run.

| Decision | Outcome |
|---|---|
| D-001 ledger resets, D-002 model routing | authorized by the goal text itself; not re-asked |
| D-003 stacked PR for the scope additions | validated; the two PRs stay stacked (#36 first, then #37) |
| D-004 universe and design/validation split | validated; a cross-sector universe stays an option for a later round |
| D-005 invalid-replicate rule | validated; no per-asset gate, concentration is made visible instead |
| D-006 panel Layer 4 stitching fix | validated; no further audit of the scanner change requested |
| D-007 GPU re-score, int8 refusal, Besag-Clifford estimator | validated |
| D-008 uniform warm-up | validated |
| D-009 Judgment Day corrections without asking | validated under a pre-authorizing goal |
| D-010 midline exit and 72-combo grid | validated; a time stop and the exit level as a parameter are future work |
| D-011 held-out run recorded as an honest FAIL | validated, amended by D-012 (ten-look budget) |

## D-013 — RSI computed locally; the undeclared vectorbt dependency is removed (2026-10-04)

- **Chosen**: `RSIRangeStrategy` computes its RSI with a module-level `rolling_mean_rsi` that
  reproduces `vbt.RSI.run(prices, window=period).rsi` exactly (vectorbt's defaults: simple
  rolling mean of gains and losses through a running cumulative sum; first `window` bars NaN;
  zero-loss window → 100; no gains and no losses → NaN). `import vectorbt` is gone. A guard
  test compares every top-level import under `src/` and `strategies/` with `requirements.txt`.
- **Why now**: CI (`pip install -r requirements.txt`, then `pytest tests/unit/`) failed at
  collection on both PRs with `ModuleNotFoundError: vectorbt`. The package was installed in the
  local venv only, so every local gate passed. The regression came from Slice A adding unit
  tests that import the strategy; `main` was green before.
- **Alternatives**: add `vectorbt` to `requirements.txt` (rejected: it pulls numba and pins that
  can conflict with numpy 2.2 on Python 3.12, for one RSI call); a Wilder-smoothed RSI (rejected:
  different values, which would make the recorded held-out verdict belong to another strategy).
- **Evidence that the strategy is unchanged**: `np.array_equal(..., equal_nan=True)` against
  vectorbt on lengths 50/500/2500, periods 8/10/12/14, random-walk, flat and monotone series
  (max abs diff 0); sha256 of the int8 positions matrix over the full 72-combo grid identical
  before and after on a synthetic series and on XOM, COP, SLB, KMI. Look 1 of the D-012 budget
  therefore still describes this strategy; no new look was spent. Commits 74be6cd, 81eae80.
- **Process lesson**: local gates run in a venv that has packages CI does not. The end-of-change
  gate must include a CI run, or a collection run with undeclared packages blocked.

## D-014 — CI split into a fast job and a calibration job; float digests pinned by value (2026-10-04)

- **Chosen** (maintainer decision): `.github/workflows/python-tests.yml` runs two jobs. `test`
  runs every unit test except those marked `slow` on each pull request and push (1970 tests,
  about 5 minutes). `calibration` runs the `slow` studies (24 tests) on pushes to `main`,
  weekly, and on demand, with a 240-minute timeout. The two selections partition the suite
  (1970 + 24 = 1994). Separately, the two panel Layer 2 null pins and the single-asset pooled
  OOS pin compare values with `atol=1e-12` instead of a sha256 of float bytes.
- **Why**: the seven calibration studies added by this change took the hosted run from about
  5 minutes to 1h47m (they use every core; the runner has four). And two sha256 pins computed on
  the development machine failed on the runner with one consistent different digest. A clean
  environment with the CI package set reproduces the local digest bit for bit, thread count and
  CPU-feature masks do not change it, and a simulated 1-ulp difference moves 3 of 40 values by
  at most 6.9e-18 with an identical p-value; the runner's hardware or libm path is the
  remaining explanation. That is inferred, not proven: the runner's array was never captured.
  The value pin is the test of it — a material difference would fail `assert_allclose` and
  print its size.
- **Alternatives**: keep every study blocking each pull request (rejected by the maintainer:
  almost two hours per push); a narrower marker for only the new studies (rejected: two
  policies for the same kind of test); keep the sha256 pins and regenerate them on the runner
  (rejected: a digest of floats is not portable by construction).
- **Accepted cost**: a pull request can merge with a broken calibration study and the failure
  shows on `main` or in the weekly run. Integer and string digests (int8 positions, cache
  fingerprints) stay as exact pins.
