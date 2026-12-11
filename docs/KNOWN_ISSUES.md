# Known Issues — pre-existing, found during PR review

These bugs were surfaced by the adversarial review of `feat/held-position-pnl-signal-vocabulary`
but are **pre-existing on `main`** (not introduced by that PR). They are tracked here so they are
not lost. Each needs its own branch/fix.

## CRITICAL — Layer 4 / Layer 5 slice the full dataset with OOS-local indices

`WalkForwardLayer` builds `oos_start`/`oos_end`/`train_*` as indices **local to `oos_data_full`**
(`context.get_oos_data()`, which starts at `boundaries["oos_start"]` in the full dataset). But:

- `wf_permutation_layer.py:~200` → `context.data.slice_by_index(oos_start, oos_end)`
- `position_sizing_layer.py:~172` (cache-miss fallback) → `context.data.slice_by_index(oos_start, oos_end)`

slice `context.data` (the **full** dataset) with those local indices, selecting **in-sample rows**.
Consequence: Layer 4 permutes/evaluates in-sample data, so its permutation null distribution is
built from data the parameters were fit to → **p-values invalid**, `is_robust` meaningless. The
Layer 5 fallback is only hit on a cache miss (Layer 3 normally populates the cache), so it is a
latent time-bomb, but Layer 4's path runs every time.

**Fix direction:** store global indices in the cache, or add `boundaries["oos_start"]` when slicing
`context.data` in both layers. Add a test that the permuted window equals the actual OOS window.

## HIGH — `total_costs` double-counts slippage (reporting only)

`cost_matrix = transition_mask * (slippage + commission_cost_pct)` already includes slippage in
`total_commission_costs = sum(cost_matrix)`. `BacktestResult.total_costs` then adds
`total_slippage_costs` again → slippage counted twice; `net_return_after_costs` is wrong. The real
`total_return` (from `net_returns_matrix`) is correct — only the reporting fields mislead.
**Fix:** set `total_commission_costs = n_transitions * commission_cost_pct` (exclude slippage), or
drop slippage from the `total_costs` sum.

## MODERATE — `std_oos_performance` uses ddof=0 while the t-test uses ddof=1

`walk_forward_layer.py` reports `std_oos_performance = np.std(valid_performances)` (population,
ddof=0) but `scipy.stats.ttest_1samp` uses sample std (ddof=1). For the common 5–15 period case the
reported std understates variability and is inconsistent with the significance test. Same `np.std`
(ddof=0) appears in `wf_permutation_layer.py` for the Cohen's d denominator. **Fix:** use ddof=1 for
the reported sample std, or document the population-vs-sample choice explicitly.

## Follow-up (consistency, lower priority)

- Optimization (`optimization.py`) scores parameters under the **strategy class** `ALLOW_LONG`/
  `ALLOW_SHORT` defaults, not a per-run `config.allow_long`/`allow_short` override. If a run
  overrides the flags at the layer/config level, in-sample optimization and OOS evaluation use
  different trading rules. (The PR fixes the `SIGNALS_ARE_EVENTS` propagation; full allow-flag
  plumbing into the optimizer is a separate change.)
- Drawdown conventions are split: `max_drawdown` (historical) measures from the starting equity as a
  simple fraction, `calculate_max_drawdown_from_returns` (historical log) from the first observed bar
  in log units, and `_max_drawdown_and_tuw` from the first observed bar as a simple fraction; so
  `calculate_romad_from_returns` divides by different drawdowns on its historical and permutation
  paths. Pinned by `tests/unit/test_drawdown_conventions.py`; unifying them is an owner decision
  because it changes ROMAD values.
- Layer 5 / `TesterCore` sizing benefit: both sides are now scored as simple returns, but `compute_hpr` linearizes the trade (`HPR = 1 + (f/L)·log_r`, not `1 + (f/L)·(exp(log_r) - 1)`), so the sized side is understated by about `(f/L)·log_r²/2` per trade (a small bias against sizing for ROMAD and TOTAL_RETURN). For SHARPE_RATIO, which is scale-invariant, this residual is the whole benefit (`Sharpe(log_r) - Sharpe(exp(log_r) - 1)`); ROMAD_CAR and MAX_DRAWDOWN are unaffected (identical equity paths). Pinned by `tests/unit/test_position_sizing_scoring_convention.py`; changing `compute_hpr` is an owner decision.
- `find_optimal_f`: `f_bounds` bounds the search, not the returned allocation; a raw f vector summing above 1.0 is divided by its sum, so returned f can fall below the lower bound (pinned by `tests/unit/test_position_sizing_genetic_seed.py`).
