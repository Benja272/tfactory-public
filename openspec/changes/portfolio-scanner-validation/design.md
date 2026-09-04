# Design: Portfolio-level validation for scanner strategies

Designed against MERGED code (2026-09-03), not against the proposal's line references. Where the
merged code contradicts a proposal assumption, the contradiction is recorded in
**Contradictions found** and resolved here.

## 1. Architecture — the additive seams

| Seam | Shape | Placement |
|---|---|---|
| Scheme enum | `PermutationScheme{TIME_ALIGNED_JOINT, INDEPENDENT_PER_ASSET, CROSS_SECTIONAL_LABELS}` | NEW leaf module `src/simulation/permutation_scheme.py` — imported by both `monte_carlo_engine.py` and `validation/base/config_classes.py`. It must NOT live in `config_classes.py`: simulation importing validation would extend the cache↔validation circular-import danger zone. |
| Universe hook | `Strategy.resolve_universe_positions(universe: MultiMarketOHLC, allow_long, allow_short) -> PanelPositions` with a CONCRETE base implementation that loops `resolve_positions` per market | `src/core/strategies.py`. Non-abstract, so every existing strategy gains the hook with zero edits and no subclass breaks. A scanner overrides it only if it needs cross-sectional state (v1: it does not). |
| Portfolio backtest | `Backtester.run_portfolio_backtest(panel_positions, panel_log_returns, ...) -> PortfolioBacktestResult` | `src/core/backtest.py`. Internally N calls to the EXISTING `_matrix_backtest_core`, one per asset, each on its own `Backtester` clone so each keeps its own `_matrix_cache` (required: `ReturnSeriesProducer` reads that cache). No new P&L math. |
| Panel carrier | `MultiMarketOHLC` gains `index`, `n_markets`, `slice_by_index`, `require_aligned_universe()` | `src/preprocessing.py`. `validate_alignment` stays the gate. |
| Orchestrator | `LayerExecutionContext.universe: Optional[MultiMarketOHLC] = None` + `portfolio_config` | `validation/base/execution_context.py`, threaded by `orchestrator.py`. |

**Non-regression mechanism (Success Criterion 3), three independent locks:**

1. **Dispatch lock** — every layer's panel branch is entered only when `context.universe is not None`.
   That field defaults to `None`, and no existing constructor sets it. The single-asset call path is
   byte-identical: no existing signature loses a default, no existing method changes body.
2. **Cache lock** — `fingerprint.extract_data_metadata` gains a universe branch that emits
   `symbol = "UNIVERSE:<sha1 of sorted symbols>@<as_of_date>"`, and `generate_config_hash` takes the
   scheme + universe token as new inputs. Portfolio runs therefore produce structurally different
   fingerprint strings; an old single-asset key can never be read by the panel path and vice versa.
   No cache migration, no `algo_token` bump needed for existing entries.
3. **Guard test** — a fixed-seed full 5-layer single-asset run whose typed results are compared
   field-by-field against the pre-change values, asserted in `tests/integration/`.

## 2. Permutation core

New engine entry point, sibling to `generate_permutation_batch` (which is untouched):

```python
def generate_portfolio_permutation_batch(
    universe: MultiMarketOHLC, n_permutations: int, scheme: PermutationScheme,
    preserve_trend: bool = False, block_size: Optional[int] = None,
    start_index: int = 0, seed: Optional[int] = None,
    autocorr_decision: Optional[AutocorrLadderDecision] = None,
) -> List[MultiMarketOHLC]
```

Index generation is first EXTRACTED from `generate_permutation_batch` into pure helpers that take an
explicit `np.random.Generator` and return index arrays. The existing single-asset method keeps its
current global-`np.random.seed` behavior; the panel path uses a LOCAL `default_rng(seed)`, because a
shared draw whose reproducibility depends on global call order is not a shared draw.

- **`TIME_ALIGNED_JOINT`**: draw ONE `intrabar_indices` array and ONE `gap_indices` array per
  replicate and apply BOTH to all N assets. "One draw" means one pair shared across assets — it does
  NOT mean reusing one array for both passes: the two Fisher-Yates passes stay independent
  (DG10 / registry item 18). Equal `n_movements` across assets is guaranteed by `validate_alignment`.
- **`INDEPENDENT_PER_ASSET`**: one pair per asset. Requires
  `PortfolioValidationConfig.independent_per_asset_justification: str` to be non-empty or the engine
  raises; the string is copied onto the typed result and rendered verbatim in the report next to
  "valid only under cross-asset independence".
- **`CROSS_SECTIONAL_LABELS`**: `raise NotImplementedError` with the reason (different null, ranking
  strategies).
- **Shared blocks (`preserve_trend`)**: one block ORDER shared across assets requires one block SIZE
  shared across assets. `AutocorrelationDetector.optimal_block_length` is per series, so the panel
  takes `max` over the per-asset close-movement lengths — the conservative choice, since a block
  shorter than the longest dependence destroys it in that asset. The chosen size and its per-asset
  inputs are recorded on the result.
- **Per-window seeding**: unchanged and inherited. L4 already calls
  `derive_permutation_seed(random_state, period_idx, perm_idx)` for ONE seed per (window, replicate).
  Feeding that single seed to one panel-level draw makes "shared across assets within a window,
  independent across windows" fall out by construction — no second seeding scheme is introduced.
- **Evidence object**: `PortfolioPermutationEvidence(scheme, opt_in_justification, block_size,
  shared_index_digest, n_assets)` on the layer result, so "all assets shared one draw" is testable
  from the emitted artifact and not only from the code.

## 3. Panel walk-forward

- **Calendar windows.** New `PanelWindowPlanner` (`src/core/validation/panel_windows.py`) emits
  `DateWindow(train_start_ts, train_end_ts, oos_start_ts, oos_end_ts)` from the panel's shared
  `DatetimeIndex`, then resolves each to positional offsets via `index.get_indexer` ONCE per asset.
  Because alignment is enforced, those offsets are identical across assets today; the calendar origin
  is what makes the arithmetic still correct if a future change relaxes alignment. The single-asset
  L3 loop is NOT migrated — same arithmetic, different origin, separate code path (dispatch lock).
- **Warm-up.** Per asset, `warmup_bars_i = min(oos_start, config.warmup_bars)` as today; the PANEL
  purge is `max_i(lookback_i) + embargo`, taken over the strategy's declared max lookback under that
  window's params. `PanelOOSWindowArtifact` holds the shared `DateWindow` plus one
  `OOSWindowArtifact` per asset (the existing type, reused unchanged).
- **Boundary bar.** `has_boundary_carry` is computed per asset and ASSERTED uniform across the panel
  (a shared index makes non-uniformity a bug, not data). The transition bar is scored symmetrically
  in observed (L3) and null (L4) exactly as the merged single-asset path does.
- **OOS assembly order — load-bearing.** Aggregate ACROSS ASSETS within a bar first, then CONCATENATE
  ACROSS WINDOWS. The reverse order does not produce a portfolio path at all.

## 4. Aggregation & series typing

New single producer `PortfolioReturnSeriesProducer.from_panel(backtesters, weights, kind)` in
`src/core/portfolio_return_series.py`. It never builds a series inline (RS2): it composes per-asset
series obtained from the merged `ReturnSeriesProducer`.

- **`ALL_BARS`** — log returns are NOT additive across assets at the same bar. Aggregation is
  `r_portfolio,t = log(1 + Σ_i w_i · (exp(r_i,t) − 1))`, equal weights `w_i = 1/N` in v1
  (equal notional per universe slot). Consumers: equity curve, drawdown, time-under-water, and the
  L4 pooled `TOTAL_RETURN` statistic.
- **`IN_MARKET_BARS`** — bars where ANY asset holds a non-zero position (union mask); portfolio
  `time_in_market` recorded separately from per-asset values. Consumers: means, ACF, block-length
  selection, all resampling.
- **`PER_TRADE`** — the multiset UNION of every asset's closed trades ordered by exit date. Consumers:
  win rate, expectancy, position sizing, and the min-trades gate.
- **`compute_portfolio_lsm_metrics` adoption.** It is a Vince multi-system optimal-f routine over an
  ALIGNED `T×N` per-trade matrix with an `f_vector` — NOT a stream aggregator (see Contradiction C1).
  It is adopted ONLY by L5, and only once the date-cohort rule (Open Question B) defines the row
  alignment that makes a `T×N` matrix meaningful. L3/L4 never call it. Adoption includes the archived
  **WS.F7c-f2** fix: `vince_rrr = vince_result.rrr` (`metrics.py:855`) gains the
  `np.isnan → -inf` guard used at `metrics.py:1038` and `optimization.py:431`.
- **Min-trades gate.** `optimization.py`'s `min_trades_for_metric` check lives INSIDE the vectorized
  per-parameter-set loop over one asset (lines 424 and 455). The panel gate cannot live there. New
  `PanelObjective` wrapper evaluates a parameter set across all N assets, sums the per-asset
  `n_trades`, and applies `max(2, min_trades_for_metric)` ONCE on that portfolio-wide `PER_TRADE`
  count. Per-asset calls are made with `min_trades_for_metric=0` so the inner gate cannot fire twice.
  The threshold itself still comes from `compute_adaptive_min_trades`, evaluated on the panel's
  calendar span (same years, same formula).

## 5. Calibration plan

- **Generator.** N6 already draws one shared row index across M columns. Add
  `N6PanelOHLCAdapter` (`src/simulation/calibration/panel_adapter.py`): turns an N6 return panel into
  a `MultiMarketOHLC` of synthetic OHLC paths (`exp(cumsum)` plus a fixed intrabar envelope), so size
  is measured through the REAL permutation machinery rather than on bare return matrices.
- **Size gate — `TIME_ALIGNED_JOINT`.** Measure empirical size of the pooled L4 verdict on no-edge
  correlated panels at `rho ∈ {0, 0.5, 0.9}`. N6 is an honest null (exchangeable by construction), so
  this is ASSERTED: nominal alpha inside the Clopper-Pearson interval at level 0.001. Blocking gate —
  no strategy runs through a scheme whose size was never measured.
- **Failure demonstration — `INDEPENDENT_PER_ASSET`.** The statistic MUST be scale-dependent:
  (i) portfolio max drawdown on `ALL_BARS`, (ii) pooled total return. **Sharpe is excluded, and the
  exclusion is asserted in the test's own docstring**, because Sharpe is first-order robust to
  decorrelation and would validate the wrong scheme. Expected and asserted at `rho = 0.9`: the
  independent null's drawdown distribution is too shallow, alpha falls OUTSIDE the Clopper-Pearson
  interval on the high side. The evidence is a measured number, not an assertion of principle.
- **Tier budgets.** `calibration_fast` (B=99, n_sim=200, <60 s CI): `rho = 0.5`, `N = 5`, short
  windows only — enough to detect ~2× inflation. `calibration_deep` (B=999, n_sim=1420, on demand):
  `rho ∈ {0, 0.5, 0.9}` × `N ∈ {5, 26}`, reproducible from recorded seeds. Reports reuse the merged
  typed `CalibrationReport`, extended with `scheme`, `n_assets`, `rho`.

## 6. Open questions — decision menus — **RATIFIED by Benjamin 2026-09-04: A3, B3-with-B2-floor, C2-headline-C1-beneath** (all three recommendations accepted at the design gate; rationale record in project notes `sdd/portfolio-scanner-validation/design-ratification`)

### A. Eje-B aggregator for the L3 descriptive panel

| Option | What it gives | What it costs |
|---|---|---|
| A1 Sign test over per-window portfolio returns | One familiar number; distribution-free | With 5–10 windows it cannot separate luck from skill: 8 straight positive windows is the ONLY outcome below 0.05. Near-zero resolution. |
| A2 Block bootstrap of the mean of the pooled OOS stream | Uses every bar; produces a confidence interval; reuses the already-merged block-bootstrap aggregator and Politis-White provider | An interval on the same stream L4 formally tests invites readers to treat it as a second verdict |
| A3 Both, rendered descriptively with no p-value shown | Reader sees "6 of 8 windows positive", the worst window, and a CI on the mean | Slightly more report surface |

**Recommendation: A3.** Show the sign test as a COUNT ("6 of 8 windows positive"), never as a
p-value, and the bootstrap as a RANGE. Plain reason: with eight windows a sign test cannot tell luck
from skill, so printing its p-value creates a number nobody is allowed to act on; a range is honest
about the same evidence. Promotion path: this panel may become a gate only after its own size study
under N6 panels, never by someone adding a threshold to it.

### B. Layer 5 date-cohort width

| Option | Rule | Tradeoff |
|---|---|---|
| B1 Fixed calendar width (e.g. 21 bars = 1 month) | Simple, explainable | Arbitrary; wrong whenever holding periods change |
| B2 Concurrency-driven: p90 of observed holding period | Directly targets the reason cohorts exist (keeping overlapping positions in one unit) | Ignores serial dependence of the aggregated stream |
| B3 Politis-White length on the portfolio `IN_MARKET_BARS` stream | Reuses the single merged block-length provider; principled for serial dependence | Measures dependence, not overlap — can be shorter than a typical trade |

**Recommendation: B3 with B2 as a floor** — `width = max(politis_white, p90_holding_period)`. Plain
reason: cohorts exist so that positions held at the same time stay together; Politis-White alone can
return a block shorter than a single trade, which would break exactly the concurrency it was chosen
to preserve. Record the width AND both inputs on the L5 result so the choice is auditable.

### C. Per-asset attribution — concentration metric (report-only in v1, confirmed)

| Option | Displayed as | Tradeoff |
|---|---|---|
| C1 Top-1 / top-3 share of total portfolio log return | "Top 3 assets = 71% of the edge" | Intuitive, but arbitrary cutoff at 3 |
| C2 Herfindahl over abs per-asset contribution shares, shown as effective count `1/HHI` | "Effective number of assets carrying the edge: 3.4 of 26" | One number, no cutoff; needs a one-line explanation |
| C3 Fraction of assets with positive contribution + bar chart | Very readable | Says nothing about magnitude concentration |

**Recommendation: C2 as the headline, C1 underneath.** Plain reason: "3.4 of 26" is immediately
comparable to the universe size, so a reader sees concentration without being handed a threshold —
which matters because ratification decision 1 forbids a concentration gate in v1.

## 7. Slice plan — exclusive file ownership, strictly sequential

Each slice is <400 authored production lines, ships dual-judge adversarial review plus before/after
calibration evidence (binding condition), and no file appears in two slices.

**Slice 1 — Permutation core** (~330 lines). Depends on nothing beyond merged main.
`src/simulation/permutation_scheme.py` (new) · `src/simulation/monte_carlo_engine.py` ·
`src/preprocessing.py` · `src/simulation/calibration/panel_adapter.py` (new) ·
`src/simulation/calibration/null_generators.py` · `tests/unit/test_portfolio_permutation.py` (new) ·
`tests/unit/test_panel_calibration_size.py` (new).
Exit: shared-index and shared-block tests pass; `TIME_ALIGNED_JOINT` size asserted at fast tier;
`INDEPENDENT_PER_ASSET` failure measured on drawdown.

**Slice 2 — Execution seam** (~380 lines). Depends on Slice 1 (imports the enum).
`src/core/strategies.py` · `src/core/backtest.py` · `src/core/portfolio_return_series.py` (new) ·
`src/core/metrics.py` (WS.F7c-f2 guard only) · `src/core/portfolio_objective.py` (new) ·
`src/core/optimization.py` · `src/core/cache/fingerprint.py` ·
`tests/fixtures/synthetic_scanner.py` (new, ~5 triggers/yr/asset) · `tests/unit/test_portfolio_backtest.py` (new).
Exit: known-edge fixture detected, known-no-edge rejected end-to-end through `run_portfolio_backtest`;
single-asset regression test green.

**Slice 3 — Pipeline** (~390 lines). Depends on Slices 1 and 2, AND on the re-posed L3/L4 having
merged (it has: `wf_permutation_layer.py` pooled verdict is in main).
`src/core/validation/base/config_classes.py` · `src/core/validation/base/execution_context.py` ·
`src/core/validation/panel_windows.py` (new) · `src/core/validation/layers/walk_forward_layer.py` ·
`src/core/validation/layers/wf_permutation_layer.py` ·
`src/core/validation/layers/position_sizing_layer.py` · `src/core/validation/orchestrator.py` ·
`src/visualization/generators/` · `docs/STATISTICAL_FRAMEWORK.md` · `docs/FACTORY_RISKS.md`.
Exit: exactly one pooled portfolio p-value; scheme, universe + as-of date, series labels, cost
sensitivity, per-asset attribution and the survivorship caveat all rendered.

`permutation_layer.py` (portfolio L2) is DEFERRED out of v1: L4 is the single formal OOS verdict, and
adding a portfolio L2 would push Slice 3 over budget without changing the verdict.

## Contradictions found in merged code

- **C1** `compute_portfolio_lsm_metrics` (`metrics.py:751`, not `:405`) is Vince multi-system
  optimal-f over an aligned `T×N` per-trade matrix + `f_vector`. It cannot serve as the proposal's
  "per-asset trade streams → one portfolio log-return stream" aggregator. Resolved in §4.
- **C2** Cross-sectional log-return additivity does not hold. Any implementation that sums per-asset
  log returns at the same bar is wrong. Resolved by the simple-space aggregation formula in §4.
- **C3** L4's pooled statistic is fixed at `TOTAL_RETURN` over `ALL_BARS`; `PER_TRADE` never reaches
  it. The portfolio-wide `PER_TRADE` min-trades gate therefore governs L1/L3 ADMISSION, not the L4
  verdict.
- **C4** `MultiMarketOHLC.__post_init__` requires exact index equality. A real 26-equity universe
  will not satisfy it (holidays, halts). Decisions of record REJECT ragged calendars, so
  `require_aligned_universe()` must raise a message naming the offending symbols and the first
  divergent timestamp — otherwise every real run dies inside a dataclass with "indexes are not
  aligned".
- **C5** `generate_permutation_batch` seeds through global `np.random.seed`. Resolved in §2 with a
  local `Generator` on the panel path only.

## Threat Matrix

N/A — no routing, shell, subprocess, VCS/PR automation, executable-file classification, or
process-integration boundary. All changes are in-process numerical and validation code.

## Migration / Rollout

No data migration. Three chained PRs (Slice 1 → 2 → 3), `git revert` newest-first. Persistent-cache
entries are never migrated: the panel path produces structurally different fingerprints (§1 lock 2).
