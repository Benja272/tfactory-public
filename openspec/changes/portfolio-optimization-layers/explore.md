# Exploration: portfolio-optimization-layers

Panel L1/L2 grid optimizer + permutation test, L3 per-window re-optimization + causality guard,
L4/L5 reader updates, GPU batching.

project notes mirror: `sdd/portfolio-optimization-layers/explore` (an earlier note). Ratified design: an earlier note.
Architecture map: an earlier note.

## Current State (verified against code)

Panel path today (`context.universe is not None` dispatch lock in every layer's `_execute_layer`):

- **L1**: does not exist on the panel path. `tests/integration/test_portfolio_pipeline.py:87`
  (`test_layer_1_is_never_invoked_on_the_panel_path`) asserts `"layer_1_optimization" not in memory_cache`
  after panel L3 runs. This test must be retired/replaced once panel L1 exists, not extended.
- **L3** (`walk_forward_layer.py::_execute_panel_layer`, ~244-397): runs a DG22 admission gate once via
  `PanelObjective(...).evaluate(pconfig.fixed_params)` (264-276), then instantiates
  `strategy = context.strategy_class(pconfig.fixed_params)` once outside the window loop (292) and reuses it
  for every window via `_score_panel_window` (428). The docstring (250-252) states "no per-window
  re-optimization on the panel path in v1" — a documented deviation (also in `PortfolioValidationConfig`,
  `config_classes.py:175-179`, and the archived scanner change's follow-up item 9). `_score_panel_window`
  has no causality guard: the single-asset `CausalityViolationError` 1-bar-extension check
  (`walk_forward_layer.py:156-170`, applied at 689-707) is not ported to the panel path.
- **L4** (`wf_permutation_layer.py::_execute_panel_layer`, 296+): reads `_panel_fixed_params` (318),
  instantiates one strategy (339), and for every window/replicate calls
  `engine.generate_portfolio_permutation_batch(...)` (376) + `backtester.run_portfolio_backtest(...)`.
  Conditional on selected params; stays that way.
- **L5** (`position_sizing_layer.py::_execute_panel_layer`, 135+): also reads `_panel_fixed_params` (151)
  and re-derives a full portfolio backtest over the pooled OOS range.
- Cache keys written by L3 and read by L4/L5: `_panel_windows`, `_panel_symbols`, `_panel_weights`,
  `_panel_fixed_params`, `_panel_scheme`, `_panel_justification`, `_panel_allow_long/_short`,
  `_panel_oos_bar_returns_cache`, `_panel_per_asset_bar_returns_cache`, `_panel_warmup_bars`,
  `_panel_transition_bar_excluded(_reason)`, `_panel_base_walk_forward_complete`. Redesigning
  `_panel_fixed_params` is a breaking change for two readers.

## Prerequisites (confirmed)

1. `src/core/strategies.py:227-273` default `Strategy.generate_signals_batch` wraps each per-param
   `generate_signals()` in `try/except Exception as e: print(...)` (269-271) and leaves an all-zero column:
   a silently corrupted trial that inflates n_trials / N_eff.
2. `src/core/position_sizing.py:710` `_gpu_matrix_optimized` does a raw `import cupy as cp` with no
   `gpu_device_available()` probe (`src/simulation/gpu_backend.py`).

## Panel L1 — batching mechanism

`PanelObjective.evaluate(params)` (`src/core/portfolio_objective.py`) evaluates ONE param set:
`resolve_universe_positions` → `Backtester.run_portfolio_backtest` (N per-asset `_matrix_backtest_core`
calls, one (T,1) column each) → `PortfolioReturnSeriesProducer.from_panel(..., ALL_BARS)` → sum. A naive grid
loop issues P×N single-column core calls.

Batched mechanism: per asset, call `generate_signals_batch(market, param_combinations)` once → (T,P)
signals; run ONE `_matrix_backtest_core` call per asset (as `optimization.py:313` does, forwarding
`signals_are_events=strategy_class.SIGNALS_ARE_EVENTS`) → (T,P) net-returns per asset. N calls total. Combine
the N (T,P) matrices into one portfolio (T,P) matrix with the SAME non-linear cross-sectional aggregation
`log(1 + Σ_i w_i·(exp(r_i) − 1))` — never a raw sum of log returns. Then reduce each column to the objective.

Constraint: `Backtester._matrix_cache` (backtest.py:303-310) is overwritten on every core call;
`run_portfolio_backtest` (165-224) already uses one `Backtester` clone per asset. Panel L1 needs the same
per-asset pattern with P columns each. `PanelObjective._reject_per_asset_scope` (PS1,
portfolio_objective.py:44-57) must be reused for the batched path.

DSR / MBL / participation-ratio N_eff already exist in `src/core/metrics.py` (512, 581, 622). Panel L1 only
wires them as labeled diagnostic fields on a new typed result.

## Panel L2 — single-asset template (confirmed)

`permutation_layer.py::_execute_layer` (~330-460): replicates via
`MonteCarloEngine(use_gpu=False).generate_permutation_batch(...)` (356); full optimizer re-run per replicate via
`context.optimizer.optimize_multiple(permuted_datasets, ...)` (391, DG17); `invalid_fraction` gated by
`MAX_INVALID_PERMUTATION_FRACTION = 0.5` (33, 423); p-value via `resampling_p_value` (435-437); degenerate-null
guard on `permuted_std < 1e-12` or invalid-fraction breach (456).

Port: `generate_permutation_batch` → `generate_portfolio_permutation_batch` (monte_carlo_engine.py:350-411,
default `TIME_ALIGNED_JOINT`, local `np.random.default_rng(seed)` at 366-368/393); optimizer call → Panel L1 grid
optimizer (max_θ per replicate). `resampling_p_value` and the guards are reusable as-is.

## L3 — per-window re-optimization + causality guard

Replace the single pre-loop instantiation (292) with a per-window call into the Panel L1 optimizer on that
window's TRAIN slice, mirroring the single-asset per-window optimize-then-test loop (~650-670).

Causality guard: port the 1-bar-extension pattern (689-707) into `_score_panel_window`: extend the warm slice by
one bar, re-run `resolve_universe_positions`, compare per asset, raise a new `PanelCausalityViolationError`
(naming mirrors `PanelAdmissionRefusedError`, 173-180). O(2N) per window.

## Requirements / tests / docs to MODIFY

- `tests/integration/test_portfolio_pipeline.py:87` — replace/repurpose.
- `config_classes.py:175-179` — rewrite the `PortfolioValidationConfig` docstring; re-document `fixed_params`.
- `orchestrator.py:117` — persistent cache disabled for panel runs (out of scope; noted).
- `fingerprint.py` `generate_config_hash` `scheme`/`universe_token` (82-83, 130-133): defined but never called
  with non-None values anywhere (full-repo grep). Pre-existing dead code; not panel-cache wiring.
- `openspec/specs/portfolio-validation-pipeline` (PV1-PV7): new/amended requirements for panel L1/L2.
  `validation-decision-gates`: new DG for the panel causality guard and an L2 DG17-equivalent.
  `validation-transparency`: DSR/N_eff/MBL disclosure follows the VT11-13 pattern.

## GPU — hardcoded `use_gpu=False` sites (all 5)

`walk_forward_layer.py:361` (BootstrapEngine), `walk_forward_layer.py:904`, `permutation_layer.py:356`,
`wf_permutation_layer.py:341`, `wf_permutation_layer.py:644`. Gate them on `gpu_device_available()`
(`gpu_backend.py:38-52`).

## Production-line size forecast

Calibration (archived scanner change): Slice 1 ≈330, Slice 2 ≈485, Slice 3 (3a+3b) ≈1,423.

| Work unit | Production lines |
|---|---|
| Prerequisites | 40-80 |
| Panel L1 | 350-550 |
| Panel L2 | 200-350 |
| L3 per-window re-opt + causality guard + L4/L5 readers | 200-350 |
| GPU batching | 150-350 |
| **Total** | **≈940-1,680** |

The session budget is single-pr / 800 production lines: even the low end exceeds it.

## Risks / open questions

1. **Budget mismatch** — size exception vs chained delivery; decided at the tasks review-workload guard.
2. **`_panel_fixed_params` semantics** — resolved by the orchestrator gate note below.
3. **GPU batching** is the only pure-performance unit with no statistical dependency on L1/L2/L3; natural cut
   candidate if the budget forces one.
4. **Cross-sectional aggregation trap** — the batched L1 combination must reuse the non-linear
   `PortfolioReturnSeriesProducer` formula, not a raw per-asset sum.

## Correction to #2012

Batching is N per-asset (T,P) core calls (each asset has its own return vector and Backtester/cache,
backtest.py:192-224), combined post-hoc through the non-linear aggregation — not one N×P core call.

## Orchestrator gate note (2026-09-21) — correction to risk 2

The explorer suggested L4 keep reading a single parameter set selected by the full L1 run. That violates the
ratified design (an earlier note, trap list): L1 selects on the in-sample history, which overlaps later walk-forward
OOS windows, so scoring those OOS windows with L1-selected parameters is look-ahead. Binding constraint for
design:

- L4 must score each OOS window with that window's own θ̂_w, selected on its TRAIN slice only — the panel
  analogue of the single-asset `_optimization_cache` per-period `best_params` (wf_permutation_layer.py:1096-1113).
  L4 remains conditional (no re-selection inside replicates).
- L1 output feeds L2 and reporting only; it never feeds L3/L4/L5 OOS scoring.
- No OOS-scored quantity (L3, L4, L5) may use parameters selected on data that includes that OOS window.
  How L5 consumes per-window parameters is a design-phase question under this constraint.

## Ready for Proposal

Yes.
