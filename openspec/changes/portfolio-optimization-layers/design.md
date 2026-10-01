# Design: Panel optimization layers (L1/L2), per-window re-optimization, GPU batching

Designed against merged code (`src/` identical to `origin/main`, 2026-09-22), from the proposal, the
exploration and its binding orchestrator gate note, and project notes #2041/#2012. Where the merged code
contradicts a proposal assumption, the contradiction is listed in **Contradictions found** and
resolved here.

## 1. Architecture — the additive seams

| Seam | Shape | Placement |
|---|---|---|
| Batched positions | `Strategy.resolve_positions_batch(data, combos, allow_long, allow_short) -> pd.DataFrame` (T,P), CONCRETE: column p equals `strategy_class(combos[p]).resolve_positions(...)` | `src/core/strategies.py`, beside `resolve_positions` (:140-175) |
| Grid evaluator | `PanelParameterGrid`, `PanelGridEvaluator`, `PanelGridEvaluation` | NEW `src/core/panel_grid_evaluator.py` (sibling of `portfolio_objective.py`; imports no validation module, so the cache/validation cycle is not touched) |
| One aggregation formula | pure `aggregate_cross_sectional(per_asset_log_returns, weights) -> (T,P)` | `src/core/portfolio_return_series.py`; `_all_bars` (:95-117) delegates to it |
| Engine accessors | `Backtester.net_bar_returns_matrix()` (all columns, D2) and `Backtester.trade_counts()` | `src/core/backtest.py`, next to `net_bar_returns` (:333-356) |
| Panel dispatch | `context.universe is not None` branch in `optimization_layer.py` and `permutation_layer.py` | Same dispatch lock as L3/L4/L5; single-asset bodies untouched |

## 2. Batched panel evaluator

**Algorithm (per universe, per date slice):** for each asset i, in symbol order:
`positions_i = resolve_positions_batch(market_i, grid, ALLOW_LONG, ALLOW_SHORT)`, then ONE
`_matrix_backtest_core(positions_i, market_i.compute_log_returns(), signals_are_events=False,
allow_long=True, allow_short=True)` call, which is the exact call shape of `run_portfolio_backtest`
(backtest.py:206-215). Read `net_bar_returns_matrix()` (T,P) and `trade_counts()` (P,) before the
next asset. N core calls in total, never P×N. Because results are read immediately, ONE
`Backtester` is reused sequentially. The single-run `_matrix_cache` (backtest.py:303-310) only
forces clones when caches must outlive the next call.

Then `R_port = aggregate_cross_sectional([R_1..R_N], w)`, computed as `log1p(Σ_i w_i·expm1(R_i))`
with an ordered accumulation over assets. It is the same formula as portfolio_return_series.py:105-108,
and now there is one function for both callers. `from_panel` cannot be reused as-is: it hard-codes
column 0 (:50, :57).

**Exact equality with `PanelObjective.evaluate(θ_p)`**. It follows from three facts:
(i) column p of `resolve_positions_batch` is defined as `resolve_positions` for θ_p. For
`SIGNALS_ARE_EVENTS=True` that is `generate_signals_batch` plus a column-wise `events_to_positions`
on the full series. For `False` it is `generate_holding_signals` per combo, because
`resolve_positions` (:171-175) uses holding signals, not `generate_signals`.
(ii) The core call is the same.
(iii) The aggregation is elementwise per column with the same asset order.

`_all_bars` switches from `@` to the ordered accumulation, so panel outputs may move by ≤1 ULP once.
The token is bumped (§9).

**Trade counts:** `trade_counts()` = `sum((H != prev(H)) & (H != 0), axis=0)` over the held matrix.
This is `extract_trades`' own definition (:407-455), including the trade that is still open at the
end. A property test pins it to `extract_trades(...).num_trades`. DG22 is applied once per column
on `Σ_i count_i` against `max(2, compute_portfolio_min_trades(slice))` (optimization.py:73-85).
Failing columns get objective `-inf` and are counted as `n_gated_out`.

**PS1:** `reject_per_asset_scope` (portfolio_objective.py:44-57) becomes public. It runs on every
combo when `PanelParameterGrid.from_param_grid` is built. The same constructor validates each combo
through `strategy_class(combo)` and raises one `ParameterCombinationError` that lists every invalid
combo before any compute. Grid order is `itertools.product` over the dict insertion order, as in
optimization.py:248-252.

## 3. Panel L1

- `PortfolioValidationConfig` (config_classes.py:171-187): `fixed_params` is **removed**. It gains
  `param_grid: Dict[str, List[Any]]` and `objective: MetricType = MetricType.TOTAL_RETURN`. There is
  one objective for L1, the L2 replicates and the L3 windows, because DG17 requires the null to
  search with the same procedure as the observed run. A fixed run is a single-value grid.
  v1 accepts only `TOTAL_RETURN` over `ALL_BARS` and raises on anything else (see Open question 3).
- `LayerExecutionContext.get_insample_universe()`: `universe.slice_by_index(insample_start,
  insample_end)`. It raises if `len(universe.index) != data_boundaries["total_rows"]`, because the
  boundaries are computed on the representative `data` (orchestrator.py:190).
- Dispatch lock at the top of `OptimizationLayer._execute_layer` (optimization_layer.py:45).
- Tie rule: `np.argmax` over grid order, so ties go to the lowest grid index. The layer checks
  `np.isfinite(values).any()` first (argmax of all `-inf` returns 0). If no combo is admissible,
  it raises `PanelAdmissionRefusedError`.
- Runtime oracle: the selected θ is re-evaluated through `PanelObjective.evaluate`. Any mismatch in
  total return or trade count raises. This keeps `PanelObjective` as a live reference path.
- `PanelOptimizationLayerResult` (result_types/optimization_results.py) holds `best_params`,
  `best_objective` (log), the grid, `n_admissible`, `n_gated_out`, `min_trades_threshold`, and
  `PanelSelectionDiagnostics`. The diagnostics carry `dsr` (per-bar, non-annualized, on the best
  column's portfolio ALL_BARS, with `n_trials = n_admissible`), `n_eff` (participation ratio of the
  corrcoef of the admissible non-constant `R_port` columns, metrics.py:622, with the T-1 assert
  from optimization.py:636), and `mbl_years` (metrics.py:581). Each has a unit label. DSR and N_eff
  now share one basis (bar returns), which removes the mixed-units defect from #2041. The result has
  no verdict field. Panel L1 becomes descriptive through status resolution, not through `DESCRIPTIVE_PANEL_LAYERS` (which stays `(3,)`): `_resolved_gate_statuses` excludes a formal-gate layer that resolves DESCRIPTIVE on a panel run, and the summary builder recovers it as `descriptive_via_formal_gate` (`orchestrator.py:994-1001`).
- Orchestrator (orchestrator.py:230-238): the panel dependencies become `{1:[], 2:[1], 3:[], 4:[3],
  5:[3]}`. **L1 output is read only by L2 and reporting**, never by L3, L4 or L5.

## 4. Panel L2

This ports the structure of permutation_layer.py:346-500. For each replicate r:
`generate_portfolio_permutation_batch(insample_universe, n_permutations=1, scheme, preserve_trend,
seed=derive_panel_l2_seed(root, r))` (monte_carlo_engine.py:350-411, `TIME_ALIGNED_JOINT`, local
rng :393). Then `evaluator.evaluate(replicate)` runs over the FULL grid (DG17), and the statistic is
`max` over the admissible θ.

- One seed per replicate: one shared index draw across assets, and across the grid by construction,
  since every θ is evaluated on the same replicate object. `derive_panel_l2_seed` is placed beside
  `derive_permutation_seed` (wf_permutation_layer.py:240-259). It uses
  `SeedSequence(root, spawn_key=(PANEL_L2_STREAM, r))`, with `PANEL_L2_STREAM = 2**32-1`, so it
  cannot collide with L4's `(window, r)` keys. Replicates are generated one at a time, so memory is
  O(N·T·P).
- The replicate threshold is the same `compute_portfolio_min_trades(insample)` as L1. The
  single-asset `phase1_best//2` heuristic (:322) is not ported. A replicate with no admissible θ
  becomes `NaN` (invalid), never 0 or `-inf`.
- `resampling_p_value(observed=L1.best_objective, null, GREATER, n_attempted=R)` (:435-437).
  `MAX_INVALID_PERMUTATION_FRACTION` (:33) is reused, as is the degenerate-null guard (:456), which
  forces NOT_VALIDATABLE with p=NaN.
- `PortfolioPermutationLayerResult` (validation/results/permutation_results.py) carries the
  `PortfolioPermutationEvidence` digests.

## 5. Panel L3 per-window re-optimization, L4/L5 readers, causality guard

- Window loop (replaces walk_forward_layer.py:264-292): for each window,
  `selection_w = argmax(evaluator.evaluate(universe.slice(train_start, train_end)))`, using the same
  tie rule and the same per-window DG22 threshold (computed on the TRAIN span). **DG22's new home is
  inside selection.** A window with no admissible θ becomes `PanelWindowSelection(admitted=False)`
  and is excluded, symmetrically, from the L3 pooled stream, the L4 observed and null sums, and L5.
  If zero windows are admitted, the layer raises `PanelAdmissionRefusedError`. The single up-front
  gate (:264-276) is deleted.
- Cache: `_panel_fixed_params` (:283) is replaced by `_panel_window_selections: Dict[int,
  PanelWindowSelection]`, the panel analogue of `_optimization_cache`. `_panel_allow_long/short`
  (:286-287) read `strategy_class.ALLOW_*` directly. A new `_panel_oos_decided_positions: Dict[int,
  Dict[str, pd.Series]]` holds the θ̂_w positions for `[oos_start, oos_end)`.
- L4 (wf_permutation_layer.py:318, :339): the strategy is instantiated **per window** from
  `selections[period_idx].params`, and non-admitted windows are skipped. There is still no
  re-selection inside replicates, so L4 stays conditional (#2041: θ̂_w is ancillary to O_w). "L4
  observed == L3 pooled" holds bit-for-bit because both read the same cache.
- L5 (position_sizing_layer.py:151, :164-174): instead of resolving one strategy, it concatenates
  `_panel_oos_decided_positions` in window order (flat for non-admitted windows) before its
  continuous backtest. The bootstrap stream stays L3's pooled cache. This is resolution 1.
- Causality guard: `PanelCausalityViolationError` (next to `PanelAdmissionRefusedError`, :173-180)
  is raised inside `_score_panel_window` (:428). When `oos_end < n` and
  `enable_causality_check`, the warm slice is re-resolved extended by one bar, and each asset's
  positions over `[oos_start, oos_end)` are compared. This ports :689-707. Cost: one extra
  `resolve_universe_positions` for θ̂_w per window (N resolves). The known limitation is 1-bar
  lookahead only (:168-169).
- Leak argument: `train_end == oos_start` (panel_windows.py:100-101), so θ̂_w = f(bars <
  oos_start). The warm-up bars `[oos_start−warmup, oos_start)` are a subset of the bars before
  `oos_start`. They feed indicator state only, are never scored, and θ̂_w is fixed before OOS
  scoring. No bar ≥ `oos_start` reaches selection. A perturbation test asserts it: altering bars ≥
  `oos_start` must leave every θ̂_w unchanged.

## 6. Compute reuse — prefix reuse, verified rather than assumed

TRAIN evaluation is defined as COLD, on the slice alone. That is the single-asset contract
(`optimize(train_ohlc)`, :574-575) and the equality anchor. Reuse is exact only where cold equals
"full history, then slice", which is when the prefix starts at bar 0:

- **INCREMENTAL windows** (train_start = 0 for every window): `resolve_positions_batch` runs once
  per asset over the full universe, and each window uses rows `[0, train_end)`. Signal generation
  drops from W× to 1×.
- **FIXED windows**: no reuse. Warm and cold positions differ (inherited open positions, recursive
  indicators such as the Wilder RSI).
- **Causal audit** (every `generate_signals*` in the repo):

| Strategy | Operations | Causal |
|---|---|---|
| MovingAverageCross (strategies.py:318-428) | rolling mean, `shift(+1)` | yes |
| Breakout (:501-595) | rolling max/min `.shift(1)`, `pct_change`, rolling std | yes |
| MeanReversion (:638-758) | rolling mean/std, forward state loop | yes |
| RSIRange (strategies/cvx_rsi_range) | vbt Wilder RSI (recursive), rolling sum `.shift(1)`, forward loop | yes |
| SimpleMA (strategies/simple_ma_crossover.py) | rolling mean, forward holding loop | yes |

No built-in uses a negative shift, a centered window, full-series normalization or `bfill`.
User strategies are not trusted: before reuse, the evaluator checks `full[0:b] == cold([0,b))` for
all assets and θ at the first window's `b` (the cost of one window). A mismatch raises
`PanelCausalityViolationError`, which refuses both the reuse and the run. L2 replicates are
separate histories, so nothing is reused across them.

## 7. GPU and sequential stopping

- **The 5 `use_gpu=False` sites stay unchanged** (Contradiction G1). The engine GPU paths draw
  randomness from cupy (monte_carlo_engine.py:219-228, :493-525; bootstrap_engine.py:511-516), so
  the same seed would give different nulls on different hardware. That breaks byte-identity on this
  RTX 4060 host and cross-machine reproducibility. The panel L4 site (:341) is a no-op anyway,
  because `generate_portfolio_permutation_batch` is CPU-only by contract (:369-370).
- **The new GPU path** covers only the deterministic arithmetic of L2 replicates. **All randomness
  stays host-side numpy.** The core arithmetic of `_matrix_backtest_core` (:268-297) is extracted
  into a pure `xp`-generic kernel (`xp ∈ {numpy, cupy}`) with an optional leading replicate axis.
  The same applies to `aggregate_cross_sectional` and the `TOTAL_RETURN` reducer. `_matrix_backtest_core`
  calls the kernel with `xp=numpy`, so there is one P&L formula and the CPU fallback is the same code.
  Positions live on the device as int8 and are cast to float64 at the multiply. Every accumulation
  runs in float64.
- Gating: `use_device = gpu_device_available()`, taken from `src/simulation/gpu_backend.py`, the
  only sanctioned probe.
- VRAM chunking: `bytes_per_replicate = N·T·P·(1 + 3·8)`, and
  `chunk = floor(0.5·free_mem / bytes_per_replicate)` with `free_mem` read from the device. At
  N=26, T=1500, P=100 that is about 97 MB per replicate, so about 40 replicates per 4 GB.
- Parity: the same host indices go through both paths. Per replicate, `|max_gpu − max_cpu| ≤
  1e-12·max(1,|x|)`, and the p-values are identical on the fixture. Reductions are not bitwise
  across devices. L1 and L3 selection (argmax identity) always run on CPU. Device maxima within
  1e-12 of the observed statistic are re-scored on the CPU, so verdicts do not depend on the host.
  That guarantee rests on the MEASURED parity bound: the 1e-12 contract holds with a large margin
  (max observed deviation 1.9e-15 at 26 assets × 1500 bars × 100 combos). The GPU parity tests skip
  on CPU-only hosts, so the bound is only re-verified where a device is present.
- Expected speedup is bounded by signal generation on the CPU (pandas). The slice measures and
  records the wall-clock gain.
- Besag-Clifford (opt-in `PermutationLayerConfig.sequential_stop_h: Optional[int]`): replicates run
  in seed order. The run stops at the first L with h valid exceedances and reports p = h/L_valid, where L_valid counts the valid replicates among the first L (invalid ones stay in the attempted count).
  Otherwise p = (g+1)/(R+1). This is valid because stateless seeds make the first L replicates
  independent of R. It is a new sibling primitive in `src/simulation/resampling.py`. Attrition is
  counted on replicates attempted. **Shrinking the grid on the null side is forbidden**: every
  replicate evaluates all P.

## 8. Prerequisites

- `ParameterCombinationError(ValueError)` (index, params, `from` cause) is added to strategies.py.
  The default `generate_signals_batch` (:269-271) raises it. The MA override (:403-404, :423-425),
  SimpleMA (:212-216, :230-235) and RSIRange (:301-304, :313-318, :369-372, :430-433) stop swallowing errors
  and stop substituting defaults. `StrategyOptimizer._generate_signals_batch` (optimization.py:289-291)
  already re-raises. The panel grid fails earlier, at construction (§2).
- position_sizing.py:228-231 dispatches on `gpu_device_available()`. `cp` is imported at module top
  from `gpu_backend`, and `except ImportError` (:856) is deleted. Today, a host with cupy but no
  device crashes with a CUDA error instead of an ImportError.

## 9. Cache

Tokens fold into every `config_hash` (algo_registry.py:9-12), so a bump only ever causes a miss.
Six tokens are involved (verified with `rg register_algo_token src/`):

| Token | Version | Meaning |
|---|---|---|
| `signals_batch_contract` | v1 | Batch signal generation raises `ParameterCombinationError` instead of swallowing (Slice A). |
| `panel_grid_evaluator` | v1 | Batched grid evaluator numerics (Slice B1). |
| `portfolio_permutation_joint` | v1 | `TIME_ALIGNED_JOINT` permutation engine semantics; pre-existing, not added by this change. |
| `panel_l2_replicate_search` | v1 | Panel L2 re-searches the full grid per replicate (Slice C). GLOBAL: single-asset config hashes change once (D-005). |
| `panel_window_selection` | v1 | Panel per-window re-selection on TRAIN bars (Slice D). |
| `portfolio_return_series` | v1→v2 | `_all_bars` uses the ordered accumulation of `aggregate_cross_sectional` (Slice B1, may move 1 ULP). |

Slice E registers no token: the kernel extraction and CPU dispatch change no number. `execution_contract` stays `contract_a_v1`, because the kernel
extraction does not change numbers (the regression test enforces it). **Out of scope:** the
unreachable universe branch of `fingerprint.py` and `orchestrator.py:117`. The panel persistent
cache stays disabled, and nothing here requires it.

## 10. Superseded assertions

| Anchor | Replacement |
|---|---|
| test_portfolio_pipeline.py:87-95 | Retired. Its assertion still holds (L3 has no L1 dependency) but its rationale flips. Replaced by `test_panel_oos_layers_never_read_layer_1`: L3/L4/L5 never invoke L1, and planting a fake `layer_1_optimization` leaves the L3 pooled stream unchanged. |
| config_classes.py:175-179 | New docstring: `param_grid` is the flat global grid searched by panel L1, every L2 replicate and every L3 TRAIN slice. PS1 applies. |
| walk_forward_layer.py:250-252 | New docstring: θ̂_w is re-selected per window on TRAIN, DG22 applies per window, the causality guard runs, and L1 is never read. |

## 11. Slice plan (production lines; tests excluded)

| Slice | Content | Lines | Depends on |
|---|---|---|---|
| A Prerequisites | §8 | 60-100 | main |
| B1 Evaluator | §1-2, `resolve_positions_batch`, accessors, aggregation | 220-300 | A |
| B2 Panel L1 | §3, context, orchestrator, report | 180-260 | B1 |
| C Panel L2 | §4, seed, result, report | 220-320 | B2 |
| D L3 re-opt + L4/L5 | §5-6, guard, caches, config removal | 230-330 | B1 (orchestrator/config shared with B2: sequence after B2) |
| E GPU + Besag-Clifford | §7 | 180-320 | C |

Total ≈1,090-1,630. The calibration (size at ρ∈{0,0.5,0.9}, P≥36, ≥200 histories,
Clopper-Pearson; power reported only) lives in `tests/calibration/`. Its exits are L2 size for C,
and L2+L4 size with per-window re-selection for D.

## Contradictions found

- **G1**: the proposal says to gate the 5 sites. Doing so changes the RNG stream (cupy vs numpy),
  so the sites are kept. Resolved in §7.
- **C1**: "never-trading combo raises" (proposal success criteria) contradicts DG22 and L2, where
  replicate combos that never trade are normal. Only crashes and invalid combos raise. Combos that
  never trade are gated to `-inf` and excluded from N_eff as constant columns.
- **C2**: `PortfolioReturnSeriesProducer` is column-0-only (:50, :57). Resolved by extracting the
  formula.
- **C3**: for `SIGNALS_ARE_EVENTS=False`, `resolve_positions` uses `generate_holding_signals`, not
  `generate_signals_batch`. Equality needs `resolve_positions_batch`.
- **C4**: RSIRange's batch substitutes default thresholds for invalid `openness` (:313-318). That
  is a mislabeled trial, fixed in A.

## Testing strategy

| Level | What |
|---|---|
| Unit | evaluator == `PanelObjective` for every θ (all 5 strategies); `trade_counts` == `extract_trades`; tie picks lowest index; PS1 and invalid-combo raise; seed shared (digest per replicate); prefix check raises on a non-causal fixture; CPU/GPU parity |
| Integration | θ̂_w invariant to OOS perturbation; L4 observed == L3 pooled bitwise; uneven min-trades invalidation trap; `test_single_asset_regression.py` byte-identical |
| Calibration | size and power as listed in §11 |

## Threat Matrix

N/A: there is no routing, shell, subprocess, VCS/PR automation, executable-file classification, or
process-integration boundary.

## Migration / Rollout

No data migration. `fixed_params` is removed with no alias, and callers move to single-value
`param_grid`. Revert per slice, newest first. The token bumps keep stale caches from being hit.

## Open Questions

- [x] **G1**: accept keeping the 5 engine sites on CPU (reproducibility), with the GPU used only
  in the new deterministic L2 kernel?
- [x] **C1**: confirm that combos which never trade are legitimate trials gated to `-inf` rather
  than errors.
- [x] Should the v1 panel objective be `TOTAL_RETURN` only (the equality anchor, consistent with
  L4), or should a realized ALL_BARS ROMAD be added now? Recommendation: `TOTAL_RETURN` only. A
  panel ROMAD would carry the same `MetricType` name as the single-asset permutation ROMAD but a
  different definition.

### Resolutions (2026-09-22)

- **G1 — accepted.** The 5 engine sites stay on CPU. Forced by the byte-identical single-asset
  regression requirement: the GPU paths draw from `cp.random`, so the same seed yields a different
  null on a GPU host. The GPU is used only in the new deterministic L2 kernel, with all randomness
  drawn on the CPU.
- **C1 — accepted.** A combo that never trades is a legitimate trial gated to `-inf` by the
  portfolio-wide min-trades gate; only a combo whose code raises is an error.
- **Objective — `TOTAL_RETURN` only in v1** (user decision). A panel realized ROMAD is a follow-up
  and, if added, gets its own `MetricType` name distinct from the single-asset Vince ROMAD.

### Spec corrections after design validation (2026-09-22)

The phase-contract validator found two contradictions; both were spec defects and the specs were
corrected to match this design: (1) panel DSR and N_eff share one basis, per-bar non-annualized
portfolio ALL_BARS (validation-transparency delta); (2) the carried-over purge MUST was removed from
the portfolio-validation-pipeline MODIFIED requirement — windows stay contiguous, purge/embargo
belong to the B7 opt-in mode.
