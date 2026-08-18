# Proposal: Portfolio-level validation for scanner strategies

> **Revision 2026-08-18** — absorbs the closed decisions of `docs/STATISTICAL_AUDIT_REVIEW.md`
> (100% agreed 2026-08-14): item 9 (permutation scheme, formal closure), items 2+3 (L3/L4
> re-posing — the walk-forward base this change extends now looks different), item 17 (independent
> per-window draws), items 11+19 (warm-up and boundary bar), item 20 (named return series), plus the
> cross-cutting visibility requirement and implementation conditions of §8.
> Reorganization: resolved open questions moved to **Decisions of record**; a binding
> **Cross-cutting requirements** section added; Affected Areas and Approach re-stated against the
> re-posed L3/L4 instead of the old per-period-FDR layer.

## Intent

Strategies whose per-asset trade frequency is structurally low (channel scanner: ~5 triggers/yr/asset,
~135/yr across 26 assets — an earlier note) cannot be validated per asset: the min-trades gate
(`optimization.py:34`) rejects them and every layer runs on ~50 trades over 10y (`FACTORY_RISKS.md`
R5). The evidence exists only in the **aggregate** stream. The pipeline has no portfolio path
(R10): `Strategy.generate_signals` (`strategies.py:62`) takes one `OHLCData`, `MultiMarketOHLC`
(`preprocessing.py:258`) is dead code, and `generate_permutation_batch`
(`monte_carlo_engine.py:119`) permutes a single series.

**Correction of record**: an earlier note claimed independent per-asset permutation stays valid for
scanners. Obs #864 proved it WRONG and audit item 9 closed it. A permutation test is exact only if
the data law is invariant under the applied group; independent per-asset time-permutations require
cross-sectional independence (false for equities). Correct group = **row permutation** of the T×N
panel. Scanner triggers cluster in time via common factors; independent permutation de-clusters them
into a fantasy diversified null → understated aggregate variance and synchronized drawdown. The bias
is anti-conservative for scale-dependent statistics (total return, drawdown), so "conservative
therefore safe" does not apply. Sharpe is first-order robust to decorrelation — a naive empirical
check on Sharpe would validate the wrong scheme, which is why the decision is by theory.

## Scope

### In Scope

- **`PermutationScheme`** enum (item 9, closed): `TIME_ALIGNED_JOINT` — **default for every
  aggregate statistic** (one time draw applied to all N assets; cross-asset covariance preserved
  exactly); `INDEPENDENT_PER_ASSET` — only behind explicit documented opt-in ("valid only under
  cross-asset independence"); `CROSS_SECTIONAL_LABELS` — reserved for future ranking strategies,
  raises `NotImplementedError`. `MultiMarketOHLC` overload of `generate_permutation_batch`: indices
  drawn **once** and applied to all markets (mcpt reference design); `preserve_trend` with the
  **same** blocks across assets.
- **Scanner execution seam**: `Strategy` universe hook (per-asset signals over `MultiMarketOHLC`),
  `Backtester.run_portfolio_backtest` sibling to `run_backtest` (`backtest.py:89`), orchestrator
  threading. Single-asset path untouched.
- **Aggregation and series typing** (item 20): per-asset trade streams → one portfolio log-return
  stream via `compute_portfolio_lsm_metrics` (`metrics.py:405`). The aggregate stream and every
  per-asset stream **declare** their series type — `ALL_BARS` (equity curve, drawdown,
  time-under-water), `IN_MARKET_BARS` (means, ACF, all resampling and method selection), `PER_TRADE`
  (win rate, expectancy, position sizing). The min-trades gate is evaluated on **`PER_TRADE`
  observations counted portfolio-wide**, not per asset, and not on bar counts.
- **Panel walk-forward inheriting the re-posed design** (items 2+3): calendar-aligned date-indexed
  windows (positional today), fixed per-window params, real warm-up per asset before the OOS slice
  (item 11), permutation base at each asset's **last training bar** with the training→OOS transition
  scored symmetrically in observed and null (item 19), purge = max per-asset warm-up lookback +
  embargo, OOS aggregation by **concatenation** into one stream (preserves the compounding path).
- **Layer 4 = the single formal OOS verdict, generalized to the panel**: one pooled permutation test
  — permute **within** each OOS window, rows shared across assets, windows stitched, statistic
  computed on the concatenated portfolio stream, `p=(b+1)/(m+1)`. No per-window p-values, no
  composite gate, no FDR-across-periods. Draws are **independent per window** (item 17: seed from
  `(random_state, period_idx, perm_idx)`) and **shared across assets within a window** (item 9) —
  that pairing is the whole portfolio generalization.
- **Layer 3 = operational dry-run + descriptive consistency panel (Eje B)**: no formal verdict;
  fraction of positive windows, worst window, dispersion, per-asset attribution.
- **Layer 5**: resample date cohorts / time blocks of the portfolio stream, not individual trades —
  independent trade shuffling destroys concurrency → understates max DD → optimal-f too aggressive.
- Typed result objects, log-return internals, strict TDD per `CLAUDE.md`.

### Out of Scope

- **Channel-scanner strategy** — deferred to a third change (argued below).
- Selection-aware validation (re-running asset selection inside every replicate). v1 = fixed ex-ante
  universe as ONE aggregate hypothesis: no selection, maximum power.
- `shrunk` partial pooling (James-Stein / empirical Bayes) — shrinkage would have to be re-estimated
  inside every replicate.
- `CROSS_SECTIONAL_LABELS` implementation (a different null, for a different strategy class).
- The `hypothesis_families.py:390-447` shared-row fix (audit item 5) — same bug class, owned by
  `statistical-calibration-audit`.
- Point-in-time universe construction (data-layer problem — R2; caveat, not fix).

### Why the channel scanner is a separate change

1. **Confounding**: an unverified harness plus a new strategy means a negative verdict cannot be
   attributed. The harness must pass calibration first.
2. The infra is strategy-agnostic and reusable; the detector needs its own graduation
   (`scratchpad/channel_detection.py` → `src/analysis/channel_detection.py`) with its own tests.
3. Review budget: either alone approaches 400 lines.

This change ships a **synthetic test-only scanner fixture** (known-edge and known-no-edge) so the
pipeline is exercised end-to-end without a research claim riding on it.

## Decisions of record (previously open, now closed)

| Question | Decision | Source |
|---|---|---|
| Ragged universes (non-identical calendars) | **REJECT** — require an aligned index, fail explicitly. No intersection, no forward-fill | Item 9 (Benjamin, 2026-07-29) |
| `per_asset` parameter scope | **FORBIDDEN in v1** — global parameters only, plus asset-specific quantities *derived* by fixed global rules (ATR multiples, percentiles, vol-scaled lookbacks) = zero extra DoF. No trade-density floor is needed because the scope does not exist | Item 9 |
| Permutation group for aggregates | `TIME_ALIGNED_JOINT` default; `INDEPENDENT_PER_ASSET` opt-in only | Item 9 |
| Draw independence across windows | Independent per window, shared across assets within a window | Items 17 + 9 |
| Zero-bar convention | Three named series, single producer; each test declares its consumer type | Item 20 |

## Capabilities

### New Capabilities

- `portfolio-permutation`: permutation group semantics over a T×N panel; scheme selection, shared
  index generation, shared blocks, per-window draw independence.
- `parameter-scope-declaration`: global scope plus derived-by-fixed-rule asset quantities; explicit
  rejection of `per_asset` in v1.
- `scanner-strategy-execution`: universe execution interface and portfolio backtest.
- `portfolio-validation-pipeline`: L1–L5 orchestration over the aggregate — portfolio-wide
  `PER_TRADE` min-trades gate, panel walk-forward with warm-up and boundary handling, OOS
  concatenation, single pooled L4 verdict, descriptive L3 panel.

### Modified Capabilities

- None. `openspec/specs/` is empty; no existing spec requirements change.

## Approach

Additive seams, no rewrite of the single-asset path. `MultiMarketOHLC` becomes the carrier (it
already enforces index alignment via `validate_alignment`, which the shared-draw design requires).
The permutation scheme is an explicit config field, never inferred — a wrong default is a silent
statistical error, so it must be a recorded decision.

This change does **not** re-pose L3/L4; it **inherits** the re-posing landing in
`statistical-calibration-audit` and generalizes it from one series to a panel. Concretely, the only
portfolio-specific additions on top of the re-posed layer are: shared time indices across assets
inside each window's draw, per-asset warm-up feeding a max-lookback purge, and a concatenated
*portfolio* stream instead of a single-asset one. Every new scheme's **size** is verified against the
calibration harness before any strategy runs through it: a permutation scheme nobody measured the
Type-I rate of is an untested claim.

Reference behavior exists: `neurotrader888/mcpt` `bar_permute.get_permutation` already takes a
`List[DataFrame]` with a shared permutation index; `bashtage/arch` uses a common bootstrap across
models; White's Reality Check and Hansen's SPA reuse resampled time indices across models. tfactory
diverged from its own lineage.

**Rough phasing** (three review-sized slices):

1. Permutation core — scheme enum, `MultiMarketOHLC` batch generation, shared blocks, calibration
   size verification.
2. Execution seam — universe hook, `run_portfolio_backtest`, aggregation, series typing, parameter
   scoping.
3. Pipeline — panel walk-forward (warm-up, boundary, purge), portfolio L4/L5 semantics,
   orchestrator, reports.

## Cross-cutting requirements (binding)

- **Visibility** (audit §8): every report must explain in plain language which permutation scheme ran
  and why, the fixed ex-ante universe declaration with its as-of date, the composite-null caveat
  (rejection = "there is edge OR bars are not exchangeable within the window"), which return series
  each statistic consumed (scale-sensitive metrics labelled, e.g. "in-market Sharpe"), the
  transaction-cost sensitivity of the verdict (Bajgrowicz-Scaillet 2012: low costs erased in-sample
  performance of 7,846 rules), and the **mandatory survivorship caveat** (R2 — `DataFetcher` returns
  today's tickers; the bias is upward and unfixable here).
- **Implementation conditions** (audit §8): (1) conflict-free partition — task ownership is exclusive
  per module/file and ordered in waves by file dependency; two agents never edit the same file in the
  same wave; (2) adversarial review (dual blind judges) on every phase PR before merge, plus the
  before/after calibration evidence; (3) maximum TDD — each unit starts from a RED assertion against
  analytical ground truth, never against the embedded implementation.

## Affected Areas

| Area | Impact | Description |
|------|--------|-------------|
| `src/simulation/monte_carlo_engine.py:119` | Modified | `MultiMarketOHLC` overload, shared indices, shared blocks |
| `src/simulation/calibration/` | Modified | Harness extension: correlated multi-asset panel generator (N6-style) for row-permutation size |
| `src/core/validation/base/config_classes.py` | Modified | `PermutationScheme`, universe + param-scope config, series-type declarations |
| `src/core/strategies.py:62` | Modified | Universe execution hook (additive) |
| `src/core/backtest.py:89` | Modified | `run_portfolio_backtest` sibling |
| `src/core/validation/layers/{walk_forward,wf_permutation,position_sizing}_layer.py` | Modified | Panel generalization of the re-posed L3/L4 (date-indexed windows, per-asset warm-up, shared-row draws); L5 cohort resampling |
| `src/core/validation/layers/permutation_layer.py` | Modified | Portfolio L2 under the scheme enum |
| `src/core/validation/orchestrator.py` | Modified | Panel threading |
| `src/core/optimization.py:34` | Modified | Min-trades gate on aggregate `PER_TRADE` count |
| `src/preprocessing.py:258` | Modified | `MultiMarketOHLC` promoted from dead code |
| `src/visualization/generators/` | Modified | Portfolio verdict, scheme explanation, series labels, costs, per-asset attribution, survivorship caveat |
| `docs/STATISTICAL_FRAMEWORK.md` | Modified | Portfolio null section + supersession of an earlier note |
| `docs/FACTORY_RISKS.md` | Modified | R2/R5/R10 status update once the path exists |
| `tests/` | New | Calibration tests, synthetic scanner fixture |

## Risks

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| New scheme is itself miscalibrated | Med | Size verification on synthetic no-edge correlated panels before any strategy runs; blocking gate |
| Base moves under us — the re-posed L3/L4 lands after this is specced | **High** | Hard dependency ordering: the panel walk-forward slice starts only after the re-posing merges; specs reference the re-posed contract, not today's code |
| Survivorship bias (R2) — `DataFetcher` returns today's tickers | High | Not fixable here. Record universe + as-of date in the result; mandatory caveat in the verdict |
| Null granularity within short OOS windows (Masters' small-fold warning) | Med | Mitigated by design — independent per-window draws make the joint space the product of per-window factorials (item 17); the harness measures actual null granularity |
| Row permutation destroys lagged cross-correlation | Low | Intended for per-asset-signal scanners; documented as invalidating lead-lag strategies |
| Aggregate trade count masks an edge concentrated in 2–3 assets | Med | Per-asset attribution in the report; concentration is a stated robustness criterion, not a v1 gate |
| Bar permutation exact only under iid/exchangeability, not "uncorrelated" (Romano/Tirlea/Wolf 2022) | Med | Declared composite null; `preserve_trend` shared blocks as partial mitigation |
| Scope creep into selection-aware inference | Med | Fixed ex-ante universe is a hard v1 boundary |

## Rollback Plan

Every change is additive behind new methods, config fields, and enum values; the single-asset path is
untouched, so a revert cannot regress existing validations. Three chained PRs → `git revert` per
slice, newest first. No persistent-cache migration: portfolio runs use new fingerprint inputs
(universe + scheme + series type) and therefore new cache keys; existing entries are never read by
the new path.

## Dependencies

- **`statistical-calibration-audit` — P2 shared-index null generator** (blocking): the row-index-once
  principle and its harness proof. Same bug class at strategy scope (audit item 5).
- **`statistical-calibration-audit` — L3/L4 re-posing phase** (blocking, audit items 2+3, with 11,
  17, 19 at the same boundary): this change generalizes that contract to a panel. Specs must be
  written against the re-posed layer.
- **Harness extension this change brings**: a correlated multi-asset synthetic panel (N6-style, with
  a common factor) so the calibration harness can measure the **size of the row-permutation null**,
  and demonstrate that `INDEPENDENT_PER_ASSET` fails there.
- `MultiMarketOHLC.validate_alignment` — shared draws require an identical index across assets;
  ragged calendars are rejected upstream.

## Open Questions (still unresolved — do NOT decide silently)

1. **Eje-B aggregator for the L3 consistency panel**: under the re-posing, L3 no longer emits a
   verdict, so the choice is now about the descriptive/robustness indicator (sign test vs
   block-bootstrap of the mean) and whether it may ever be promoted to a simulation-calibrated gate.
2. **Layer 5 date-cohort width**: cohort/block-length rule for portfolio-stream resampling;
   concurrency structure is what should define it, and no principled value exists yet.
3. **Per-asset attribution thresholds**: concentration is reported, not gated, in v1 — whether any
   concentration level should ever block a verdict is unanswered.

## Success Criteria

- [ ] `TIME_ALIGNED_JOINT` holds nominal size on synthetic no-edge panels with realistic cross-asset
      correlation; `INDEPENDENT_PER_ASSET` measurably fails there (bias demonstrated, not asserted).
- [ ] Synthetic known-edge scanner is detected; known-no-edge scanner is rejected.
- [ ] A single-asset validation run reproduces the post-re-posing `main` results exactly (no
      regression introduced by the panel path).
- [ ] Portfolio L4 emits exactly ONE p-value over the concatenated OOS stream; no per-window p-value
      or composite gate exists in the portfolio path.
- [ ] Within a window, all assets share one draw; across windows, draws differ (both verified by
      test on the generated index arrays).
- [ ] Walk-forward windows are calendar-aligned, warm-up is real per asset, the training→OOS
      transition bar is scored in both observed and null, and purge ≥ max per-asset lookback +
      embargo; verified by test.
- [ ] Every statistic in the portfolio path declares its return-series type; the min-trades gate
      counts portfolio-wide `PER_TRADE` observations.
- [ ] Report shows aggregate verdict, permutation scheme and its assumptions, per-asset attribution,
      transaction-cost sensitivity, series labels, and the survivorship caveat.
- [ ] Each slice under 400 changed lines, each with adversarial review and calibration evidence.


## Ratification (2026-08-18)

The four assumptions used by the proposal-update round were reviewed and RATIFIED by Benjamin as
decisions of record:
1. Concentrated edge (2-3 of N assets) → **PASS with prominent per-asset attribution**; no
   concentration gate in v1 (promotable in v2 with its own calibration).
2. Universe = **explicitly declared symbol list with as-of date**, recorded in the report; derived
   screens are selection and break the single-hypothesis framing.
3. Survivorship caveat (R2) = **mandatory report text**, verdict label unchanged.
4. Synthetic scanner fixture = **realistic trigger density** (~5/yr/asset) so the aggregate
   min-trades gate path is genuinely exercised.
