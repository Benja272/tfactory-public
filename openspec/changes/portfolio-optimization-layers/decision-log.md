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

## D-015 — Phase-1 diagnosis of RSI Range on the development set (2026-10-04)

- **Chosen**: the held-out FAIL of look 1 (D-011, D-012) is read as a property of the entry
  signal, not of the exit or the grid. The diagnosis report file was lost when `/tmp` was
  cleaned (D-018). The figures below are the ones the diagnosis worker reported on 2026-10-04,
  preserved in the session record (project notes observation 2216); part of them is restated in
  `fork_a/proposal.md`. Development set XOM, COP, SLB, KMI only, 2512 bars, scored with
  `PanelGridEvaluator` (trade counts and totals matched the kernel to 1e-12 on all 72 combos),
  cost 0.002 per position change. Log returns, pooled over the four assets.
  1. **The entry has no gross edge.** The raw RSI(10) up-cross of 29, without the filter
     (about 358 events), shows an excess forward return of +0.29% at 5 bars (t 0.73) and +0.81%
     at 20 bars (t 0.86), with t-statistics corrected for overlap and same-day correlation. The
     median combo makes +0.02% gross per trade. Filtered entries of the median-count combo
     keep falling for three bars (-0.74%, p 0.033).
  2. **Costs exceed the edge.** 38 of 72 combos have a positive mean gross return per trade and
     9 of 72 a positive net one. The default combo (10/3/60/2): 221 trades, 55.7% winners
     against 58.8% needed to break even, gross +0.379, costs -0.882, net -0.503.
  3. **It buys dips in downtrends, and the range filter lets them through.** Over the trades of
     all 72 combos, entries below the 200-bar SMA sum to -51.0 (n 6903) and entries above it to
     +16.0 (n 5140). 54% of the default combo's entries satisfy the range filter with oversold
     crosses alone. The five worst default trades sum to -1.221, 2.4 times the net loss (KMI
     2020-03-02 at -33.9%, XOM 2020-03-04 at -30.4%); none was ever in profit. The lowest
     realized-volatility tercile is the worst, -30.1.
  - Calendar instability: 5 of 72 combos are net positive on the first 60% of the window and 72
    of 72 on the last 40%; Spearman correlation between the two periods across combos -0.45.
  - No bug and no look-ahead: 720 truncation checks with 0 mismatches; every closed trade nets
    `ln(C_exit / C_signal) - 0.004`; RSI is NaN only on the first `rsi_period` bars.
  - Structure: simple-mean RSI >= 50 is exactly `Close_t >= Close_{t-n}`, so a trade still open
    after n bars is losing by construction.
- **Rejected future work** (listed as future work in D-010 and in the maintainer record):
  - *Time stop.* Default-combo trades held more than 10 bars (23% of trades) lose -3.21 gross
    against a +0.38 gross total, and -2.26 of that is already lost by bar 5. A time stop records
    the loss; it does not avoid it.
  - *Exit level as a grid parameter.* Winners keep their gains (maximum run-up 3.16% on average
    against 2.92% realized, median give-back 0); losers never work (maximum run-up 0.44%,
    maximum drawdown -9.0%), so no exit level rescues them. Plus the argument of D-010: an extra
    tuned degree of freedom with no range-strategy rationale.
- **Alternatives**: a trend guard `Close > SMA200` taken from the phase-1 split (rejected as a
  conclusion: a forking-path result that is itself regime-dependent; the only defensible form is
  one fixed, literature-based filter, pre-declared and not gridded, which fork B then tested,
  D-016).
- **Reason / evidence**: the diagnosis as reported, with the limitation that its report file and
  scripts no longer exist; the surviving restatement is `fork_a/proposal.md` section 2.2.

## D-016 — Fork A closed and fork B falsified on the development set; panel CLI `--alpha` (2026-10-08)

- **Chosen**: no held-out look is spent on either fork.
  - *Fork A (sloped regression channel; candidates C1 OLS channel, C2 OU s-score, C3 pivot
    Theil-Sen)*: closed on a necessary condition. The forward 10-bar return slope on the channel
    z-score is +30 bp per unit z at L = 60, against -27 bp needed to clear the 0.40% round trip
    at k = 1.5: continuation, not reversion. The rolling trend-ADF rejects at 5.1% on real data
    against 5.0% on shuffled data (L = 60). C3 misses the frequency target (median 96 full / 48
    in-sample against 100 / 60).
  - *Fork B (trend-gated RSI(2-5) reversal, branch `feat/trend-rsi-reversal`, commit `4726ddc`)*:
    all four pre-declared falsifiers FAIL. Gross per trade at the median-count combo 0.001147
    against 0.004; the L1 pick nets +0.014181 / -0.019964 on the first 60% / last 40%; 2 of 4
    assets net positive against 3 needed; dev panel Layer 2 p = 0.4505 (Layer 4 p = 0.3147).
    Trade frequency was ample (median 316 full, 164 in-sample), so the failure is the edge.
  - The panel CLI `--alpha` flag was implemented on the same branch (commit `212d9ed`); it closes
    the open item of D-012. Not merged.
- **Alternatives**: spend look 2 on fork B or on C1 (rejected: D-012 reserves looks for
  candidates that pass every dev falsifier, and fork A's own estimate was a near-certain FAIL);
  gate fork B with the phase-1 SMA200 split (rejected in D-015).
- **Reason / evidence**: `fork_a/proposal.md`, `fork_b/report.md`. Nothing was changed after the
  numbers. The held-out look log is unchanged: look 1 of 10.

## D-017 — The RSI range filter is not a range detector; the maintainer's pivot-line channel is adopted (2026-10-09)

- **Chosen**: replace the RSI range filter with the maintainer's definition: two lines through
  swing highs and swing lows (any angle, not necessarily parallel), buy near the lower line and
  sell near the upper line, the failure mode being the break.
  - *Evidence against the old filter* (`range_viz/results.md`, 200 whole-bar shuffles per
    asset): `in_range` is on for 97.8% of bars on real prices and 98.7% on shuffled data; extreme
    crosses per 60-bar window 4.68 real against 4.84 shuffled; 24 episodes pooled, median length
    324 bars. The in-range versus out-of-range path differences fall at the 18th and 82nd
    percentiles of the null. The C1 lower-zone entries are not more range-like than random-walk
    entries either (pooled ER_20 at the 11th percentile).
  - *Detector P1* (`pivot_channels/research.md`, `results.md`): ATR zigzag pivots, all pivot-pair
    lines with an anchor gap of at least 10 bars, validity by touches, alternation, swing ratio,
    width and age. Detection was late and short-lived: median age at detection 58 bars against 54
    on the null, median channel life 4 bars against 4.
  - *Detector v2 (P1b)* (`pivot_channels/v2/design.md`): a 4-point early channel (two pivots per
    side, containment since the first anchor, width 3 to 8 ATR, frozen lines until death), with a
    trainable long entry (confirm_bars n, relative-volume ratio v, zigzag k). Median age at
    declaration 45 bars at k = 2 against 58-62 for P1; life after declaration 9-10 bars against
    8.8 +- 0.6 for the null. Only 3 of 18 combos clear the trade gate.
- **Alternatives**: sloped regression channels (fork A, D-016); Perceptually Important Points,
  kernel extrema and Hough/RANSAC (rejected in the survey: not causal, heavy, or no
  support-and-resistance evidence); a literal 2+2-point reading without rule C7 (rejected: a
  channel is live on 70% of bars and the median age at declaration is 90 bars; kept in the design
  file so the maintainer can overrule).
- **Reason / evidence**: C7 and the youngest-first selection key were chosen after seeing
  detection tables, never an outcome statistic; this is disclosed in `v2/design.md`. Dates: the
  range-detector study ran 2026-10-08 and the pivot work 2026-10-09 (seeds 20261008, 20261009).

## D-018 — Process decisions of the research campaign (2026-10-08 to 2026-10-10)

- **Chosen**:
  - *Pre-registration and a two-stage protocol.* Every test is written before its outcome is
    looked at: hypothesis, reason, exact rule, grid, falsifiers F0 to F4. Stage A measures trade
    counts only and freezes the grid on them; stage B measures outcomes once. A held-out look is
    spent only on a candidate that passed every pre-declared dev falsifier.
  - *Scratch strategies through the repo machinery.* Strategies are `Strategy` subclasses in
    scratch modules under `.work/`, scored by `PanelGridEvaluator` and `run_panel_validation`; the
    repository is not modified. Data load through the CLI path (`fork_a/lib.py::load_dev`)
    because reading the parquet directly moved 10 of 72 combos by 1-2 trades.
  - *Durable work directory.* Scratch, evidence and backups live under `<repo>/.work/`
    (git-excluded), never `/tmp`: a `/tmp` clean-up lost the phase-1 diagnosis and its loaders.
  - *Second development set dev-B (OKE, LNG, FANG, TRGP), 2026-10-10.* Rule fixed before any of
    their prices was seen: the largest US energy names by market capitalisation in neither set,
    full 10-year history, not MLPs, not excluded by D-004. Reason: T2 stage A stopped one trade
    short of the in-sample gate on four names (110 full / 59 in-sample against 100 / 60), and the
    gate does not depend on N while the held-out panel has eight names. dev-8 = dev-A + dev-B for
    tracks whose outcomes were not yet seen; dev-B alone is a free replication.
- **Alternatives**: lower the gate for N = 4 (forbidden); extrapolate counts to N = 8 without
  running (rejected: the pipeline gates in-sample, so Layer 2 could not run); a cross-sector dev
  set (rejected: the held-out set is energy; D-004 keeps cross-sector for a later round).
- **Not changed**: the gate, `MIN_TRADES_PER_YEAR`, the cost model (0.002 per position change),
  the held-out eight, the look budget of D-012.
- **Reason / evidence**: `RESEARCH_LOG.md` ("Standing rules", "Decision 2026-10-10: second
  development set"); `pivot_channels/v2/build_devB.log` (all four pass: 2512 bars aligned, no NaN
  or zero volume, no split-like steps).

## D-019 — Energy results: bounce, breakout, Donchian, volume runs, long-short, adjusted prices (2026-10-10)

All on development sets. Falsifiers: F1 gross log return per trade above 0.004; F2 L1 pick net
positive on the first 60% and the last 40%; F3 net positive on 3 of 4 (dev-A) or 6 of 8 (dev-8)
assets; F4 dev panel Layer 2 p below 0.10.

| Track | Universe | F1 | F2 | F3 | F4 (L2 p) | L4 p | Verdict |
|---|---|---|---|---|---|---|---|
| T1 pivot-channel bounce | dev-A | FAIL +0.001581 | FAIL -0.1190 / +0.0835 | FAIL 2/4 | FAIL 0.7013 | 0.4705 | falsified |
| T2 pivot-channel breakout | dev-8 | PASS +0.008989 | PASS +0.1579 / +0.0697 | FAIL 4/8 | FAIL 0.3427 | 0.7892 | falsified |
| T3 Donchian | dev-A | FAIL +0.000675 | FAIL +0.2575 / -0.0777 | FAIL 2/4 | FAIL 0.2098 | 0.7183 | falsified |
| T1 with volume | dev-A | FAIL | FAIL -0.1190 / +0.0835 | FAIL 2/4 | FAIL 0.7672 | 0.4705 | falsified |
| T2 with volume | dev-8 | PASS +0.011830 | PASS +0.1579 / +0.0697 | FAIL 4/8 | FAIL 0.3716 | 0.7822 | falsified |
| T4-D long-short Donchian | dev-8 | FAIL -0.0072 | FAIL +0.2364 / -0.8410 | FAIL 2/8 | FAIL 0.1738 | 0.8132 | closed |
| T4-P long-short pivot channel | dev-8 | FAIL -0.005484 | FAIL -0.0397 / -0.3699 | FAIL 2/8 | FAIL 0.1758 | 0.8152 | closed |

- **Chosen**: no energy held-out look is spent; 9 of 10 remain (D-012). Supporting facts:
  - T1: the bounce rate is below the gambler's-ruin baseline (0.316 against 0.337 at n = 1;
    0.223 against 0.259 at n = 0). T2: positive out-of-sample totals with Layer 4 p near 0.8 are
    drift exposure, not timing; its five best trades sum to +2.006 against a total net +1.123.
  - The volume runs (one per track, on the fixed engine of D-022 (a)) changed no verdict. T3
    volume was dropped before stage B because volume did not travel with the permuted bar.
  - T4 (shorts scored on the exact return, D-022 (b)): the short leg loses on all 8 assets
    (T4-D short leg -0.947 against a long leg of +0.057 mean per-asset net).
  - *Adjusted-price sensitivity run* (D-022 (c)): T2 on dev-8 passes F1, F2, F3 and fails F4
    (L2 p 0.3347, L4 p 0.8072); T3 on dev-A fails F2 and F4 (L2 p 0.1319, L4 p 0.8342). Verdicts
    unchanged.
- **Alternatives**: judge T2 on F1 and F2 alone, or lower the F3 bar (rejected: pre-declared
  falsifiers are not renegotiated after the outcome); spend a look on T2 (rejected: F3 and F4
  fail).
- **Reason / evidence**: Test register of `RESEARCH_LOG.md`; `pivot_channels/v2/`, `t3_donchian/`,
  `crypto/t4_d/`, `pivot_channels/v2/t4_p/`.

## D-020 — Crypto round (universe C): two held-out looks, both FAIL (2026-10-10)

- **Chosen**: transfer the same breakout rules (C-T3 Donchian, C-T2 pivot-channel breakout) to
  crypto. Hypothesis, stated before any price was loaded: time-series momentum at one-to-four-week
  horizons (Liu and Tsyvinski 2021) in a less efficient market than US large caps.
  - *Universe and split.* The 12 largest non-stablecoin, non-wrapped, non-staked assets with a
    complete 2555-bar daily history (CoinGecko ranking 2026-10-10T17:41:52Z, Binance spot against
    USDT, 2019-10-12 to 2026-10-09). dev-C = eligible ranks 3, 6, 9, 12 = BNB, ZEC, ADA, HBAR;
    held-out-C = BTC, ETH, XRP, TRX, DOGE, LINK, XLM, LTC, never loaded for design.
  - *Provisional budget, pending maintainer validation*: 5 looks, each at alpha 0.01 on Layer 2
    and Layer 4, separate from the energy budget.
  - *Dev-C passes.* C-T3: F1 +0.0707, F2 +2.884 / +1.357, F3 4/4, L2 p 0.0110 (L4 0.1588).
    C-T2: F1 +0.0883, F2 +2.009 / +1.153, F3 4/4, L2 p 0.0160 (L4 0.1059).
  - *T4 on crypto closed.* T4-D passes F1-F3 on exact short scoring only through its long leg
    (+3.26 against a short leg of -2.81), which is C-T3 and had already failed look 1; T4-P
    likewise (long +2.598, short -0.725 re-scored, negative on all 4 assets). Closed without a
    look.
- **Alternatives**: more energy designs (rejected: the family was exhausted on evidence); a
  single "primary" design (rejected: none was declared before the dev results); re-cutting to 2
  looks at alpha 0.025 after seeing the dev p-values (rejected: moving the bar after the
  numbers); a broad multi-sector panel (rejected: same efficiency prior as energy).
- **Caveat recorded up front**: selection by current market cap is survivorship selection. It
  inflates buy-and-hold and any long-only total return, not Layer 2 or Layer 4, whose null keeps
  each asset's drift. The two designs are long breakouts on the same coins and strongly dependent:
  two passes would not have been two confirmations.
- **Look log, held-out-C** (budget 5, alpha 0.01; append one row per run, never edit a past row):

  | Look | Date | Design | L2 p | L4 p | Verdict at α = 0.01 |
  |---|---|---|---|---|---|
  | 1 | 2026-10-10 | C-T3 Donchian, N {10,20,40} x r {0.25,0.5} | 0.1708 | 0.3467 | FAIL |
  | 2 | 2026-10-10 | C-T2 pivot-channel breakout, k = 2 x n {0,1} | 0.1808 | 0.1508 | FAIL |

  Both designs scored below buy-and-hold; the dev-C Layer 2 results did not replicate. 3 of 5
  looks remain. Nothing was changed after the numbers.
- **Open item**: the 5-look budget at alpha 0.01 awaits maintainer validation.

## D-021 — Index round (universe I): T5 fails on the development set, no look spent (2026-10-10)

- **Chosen**: test the best-supported hypothesis of the campaign. Since about 2000 the daily
  returns of major equity indexes show negative serial dependence attributed to index products
  (Baltussen, van Bekkum and Da 2019, JFE, 20 indexes); fork B tested the rule on single stocks,
  where that mechanism does not apply. T5 applies the same frozen rule (trend-gated RSI reversal,
  `TrendRSIReversalStrategy`, grid p {2,3,4,5} x L {10,15,20,25}) to US-listed index ETFs.
  - *Universe and split.* 16 ETFs with a full history (DIA, EEM, EFA, EWA, EWC, EWG, EWJ, EWT,
    EWU, EWW, EWY, EWZ, FXI, IWM, QQQ, SPY); alphabetical positions 1, 4, 7, 10, 13, 16 form dev-I
    = DIA, EWA, EWJ, EWW, FXI, SPY; held-out-I = the other ten. Yahoo adjusted prices.
  - *Result on dev-I.* F1 FAIL -0.000026 (no combo of 16 reaches half the floor); F2 FAIL
    -0.0293 / -0.0621 (every combo net negative on both parts); F3 FAIL 0 of 6; F4 FAIL, L2 p
    0.3886 (L4 p 0.5195). Gross +0.00187 per trade at the best combo against a 0.004 round trip:
    the cost is the point of failure, as the pre-registration expected.
  - No look is spent; 5 of 5 remain on the provisional held-out-I budget (alpha 0.01 on Layer 2
    and Layer 4, pending maintainer validation).
- **Alternatives**: redesign the rule for the index case after seeing the dev result (rejected:
  the frozen rule is the test). Six dev names instead of four, because the four-name crypto dev
  panel produced passes that did not replicate; regional funds in one set hold countries of the
  other, so the sets are not independent.
- **Family-wise caveat**: this is the third universe after energy and crypto. The per-universe
  budgets do not control the error across universes; a pass on any held-out set would need that
  multiplicity accounted for before it counted as evidence.
- **Reason / evidence**: `index_reversal/PREREG_T5.md` and the T5 rows of the Test register. T5
  ran on Yahoo adjusted prices, which does not match the energy panel (D-022 (c)).

## D-022 — Framework findings for the maintainer (2026-10-10)

Items (b) to (e) are open decisions; none was patched. Locations are as recorded in the research
log at the time.

| | Finding | Location as recorded | Effect | Status |
|---|---|---|---|---|
| a | The permutation null left non-OHLC columns in calendar order: a permuted bar received the volume of the calendar position it landed on (volume/range rank correlation 0.55-0.81 observed, about 0 in a replicate) | `monte_carlo_engine.py:607-608` | A volume-conditioned rule was tested against the wrong null (65 entries in the null against 42 observed on the dev set). No strategy in the repo reads a non-OHLC column; no recorded verdict changes | Fixed on branch `fix/permutation-null-carries-volume` (3 commits on `acf171b`; 1998 tests pass, 28 of them new); not merged |
| b | The kernel books a short bar as -r (log), a long of the inverse price; a real short earns ln(1 - R) | `panel_kernel.py:77` | Overstates every short bar by about R^2: energy 0.0003-0.0010, crypto 0.0020-0.0042 per bar (0.20-0.37 log per 100 short bars on dev-C, 0.03-0.10 on dev-8) against an F1 floor of 0.004 per trade. Longs are exact; no existing strategy shorts | Not patched; maintainer decision. Borrow fees and perpetual funding are also absent from the cost model |
| c | The default equity fetch falls back to Tiingo raw closes, with no dividend or split adjustment | `data_fetcher.py:49` (priority), `:610-646` (fallback), `:178-188` (raw close); Yahoo adjusts at `:205` | Every energy run, held-out look 1 included (XOM 87.05 raw against 56.51 adjusted on 2016-10-03; KMI 23.01 against 13.81) | Not patched; see the sensitivity run below |
| d | The cache fails for symbols containing a slash (`BNB/USDT`): the file name contains the slash, `to_parquet` fails on a missing directory, and the fetcher only logs a warning | `data_fetcher.py:475-478, 504-512` | Pair-form symbols are not cached; the id form `BNBUSDT` works | Not patched |
| e | The panel CLI window ends at `date.today()`, which on 24/7 data includes the still-forming daily bar | `strategy_validation_analysis.py:796-800` | A crypto CLI run would score an incomplete bar | Not patched; the crypto round passed the end date explicitly |
| f | One existing test is flaky under xdist: `test_report_visibility_fields.py::TestMonkeyTestReportGenerator::test_generate_phase_report_writes_html_file` fails with `UnicodeDecodeError: 'ascii' codec` on `returned.read_text()` (no encoding given) | the test itself | Failed in 5 of 14 parallel runs, including 1 of 6 runs without the new tests; passes alone | Cause not investigated; unrelated to the null fix |

- **(a) open maintainer items** (`null_volume_fix/PR_DRAFT.md`): (1) the CLI cannot add a
  precomputed feature column before the pipeline (a `Strategy` classmethod or a per-strategy
  data-preparation entry are the options); (2) the rule "do not recompute a multi-bar statistic
  of a carried column" is documented, not enforced; (3) confirm that every column is a bar
  attribute, or ask for a declared-columns design; (4) the new section 1.2 of
  `STATISTICAL_FRAMEWORK.md` is in English while the rest of that document is in Spanish; (5)
  `skill-sync` was not run; (6) integration tests and `tests/calibration/` were not run. Design
  chosen: extra columns follow the intrabar index, and a strategy reads a feature computed once
  on the observed frame. Rejected: an explicit bar-attribute column list, failing on raw `Volume`
  reads, carrying under the gap index.
- **(c) sensitivity run** (pre-declared; T2 on dev-8 and T3 on dev-A, Yahoo adjusted prices, grids
  not re-frozen): no verdict changes. T2: F1 PASS +0.013810 (raw +0.008989), F2 PASS, F3 turns
  from FAIL 4/8 to PASS 6/8, F4 FAIL (L2 p 0.3347, L4 p 0.8072). T3: F1 turns from FAIL +0.000675
  to PASS +0.004371, F3 turns from FAIL 2/4 to PASS 4/4, F2 FAIL, F4 FAIL (L2 p 0.1319, L4 p
  0.8342). The falsifiers that move are F1 and F3; F2 and F4 do not. The maintainer decides which
  price series is canonical.
- **Alternatives**: patch (b) or (c) inside the campaign (rejected: both change what a recorded
  number means, which is a maintainer decision, so the campaign only flags them); re-run every
  energy track on adjusted prices (rejected as disproportionate; the two tracks that came closest
  were re-run).

## D-023 — Overall conclusion of the research campaign (2026-10-10)

- **Chosen**: record that, on the evidence of D-015 to D-022, no design showed timing skill that
  survives costs and held-out validation. Families tested: RSI range reversion (L1, held-out look
  1 FAIL); sloped regression-channel reversion (A); trend-gated RSI reversal on energy stocks (B)
  and on index ETFs (T5); pivot-channel bounce (T1) and breakout (T2); Donchian breakout (T3);
  long-short Donchian and pivot channel (T4-D, T4-P). Universes: energy dev-A, dev-8 and the
  held-out set (one look), crypto dev-C and held-out-C (two looks), index ETFs dev-I. The only
  dev passes, on dev-C, did not replicate on held-out-C. Positive out-of-sample totals with Layer
  4 p near 0.8 are drift exposure, not timing.
- **Look budgets**: energy 9 of 10 remain; crypto 3 of 5; index 5 of 5 (the last two are
  provisional).
- **Open decisions for the maintainer**:
  - the realism of the cost model (0.002 per position change, fill at the signal-bar close, no
    borrow or funding);
  - the objective (total return against a risk-adjusted one);
  - which price series is canonical (raw or adjusted, D-022 (c));
  - short scoring (D-022 (b));
  - validation of the provisional crypto and index budgets, including the family-wise handling
    of three universes (D-021).
- **Alternatives**: further variants of the same families (rejected: they would be scanning, not
  testing); changing the cost model or the objective to obtain a pass (rejected: forbidden for
  the campaign and the maintainer's decision).
- **Reason / evidence**: `RESEARCH_LOG.md` and its Test register; folder
  `evidence/channel-breakout-research/`.
