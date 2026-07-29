# Proposal: Portfolio-level validation for scanner strategies

## Intent

Strategies whose per-asset trade frequency is structurally low (channel scanner: ~5 triggers/yr/asset, ~135/yr across 26 assets — an earlier note) cannot be validated per asset: the min-trades gate (`optimization.py:34`) rejects them and every layer runs on ~50 trades over 10y. The evidence exists only in the **aggregate** stream. The pipeline has no portfolio path: `Strategy.generate_signals` (`strategies.py:62`) takes one `OHLCData`, `MultiMarketOHLC` (`preprocessing.py:258`) is dead code, and `generate_permutation_batch` (`monte_carlo_engine.py:119`) permutes a single series.

**Correction of record**: an earlier note claimed independent per-asset permutation stays valid for scanners. Obs #864 proves that WRONG. A permutation test is exact only if the data law is invariant under the applied group; independent per-asset time-permutations require cross-sectional independence (false for equities). Correct group = **row permutation** of the T×N panel. Scanner triggers cluster in time via common factors; independent permutation de-clusters them into a fantasy diversified null → understated aggregate variance and synchronized drawdown. Bias is anti-conservative for scale-dependent stats (total return, drawdown), so "conservative therefore safe" does not apply.

## Scope

### In Scope
- **`PermutationScheme`** enum: `TIME_ALIGNED_JOINT` (default — one σ applied to all assets, preserves contemporaneous covariance exactly), `INDEPENDENT_PER_ASSET` (opt-in, docstring-gated as valid only under cross-asset independence), `CROSS_SECTIONAL_LABELS` (reserved, raises `NotImplementedError`). `MultiMarketOHLC` overload of `generate_permutation_batch` with shared index arrays; `preserve_trend` blocks shared across assets (an earlier note).
- **Parameter scope declaration**: `global` (default, one hypothesis) | `per_asset` (forbidden below an aggregate trade-density floor) | `shrunk` (declared, raises — see Open Questions). Asset-specific quantities derived by fixed global rules (ATR multiples, percentiles) = zero extra DoF.
- **Scanner execution seam**: `Strategy` universe hook (per-asset signals over `MultiMarketOHLC`), `Backtester.run_portfolio_backtest` sibling to `run_backtest` (`backtest.py:89`), orchestrator threading. Single-asset path untouched.
- **Aggregation**: per-asset trade streams → one portfolio log-return stream via `compute_portfolio_lsm_metrics` (`metrics.py:405`); min-trades gate evaluated on the **aggregate** count.
- **Walk-forward over the panel**: calendar-aligned date-indexed windows (today positional), purge = max per-asset warm-up lookback + embargo at each IS/OOS boundary, OOS aggregation by **concatenation** (preserves the compounding path), per-window metrics kept only for Eje-B stability.
- **Layer 4**: per-window row-permutation of the OOS panel; combine across windows with Eje-B aggregation (§0/§4 of `STATISTICAL_FRAMEWORK.md`), NOT FDR-across-periods — that is the OQ-B2 category error.
- **Layer 5**: resample date cohorts / time blocks of the portfolio stream, not individual trades — independent trade shuffling destroys concurrency → understates max DD → optimal-f too aggressive (an earlier note).
- **Verdict reporting**: transaction costs and ex-ante selectability surfaced in the report (Bajgrowicz-Scaillet 2012 precedent: costs erased in-sample rule performance).
- Typed result objects, log-return internals, strict TDD per `CLAUDE.md`.

### Out of Scope
- **Channel-scanner strategy** — deferred to a third change (argued below).
- Selection-aware validation (re-running asset selection inside every replicate). v1 = fixed ex-ante universe as ONE aggregate hypothesis: no selection, maximum power.
- `shrunk` partial pooling (James-Stein / empirical Bayes) — needs shrinkage re-estimated inside every replicate.
- `CROSS_SECTIONAL_LABELS` implementation (rank/cross-sectional strategies are a different null).
- The `hypothesis_families.py:390-447` shared-row fix — same bug class, owned by `statistical-calibration-audit`.
- Point-in-time universe construction (data-layer problem, see Risks).

### Why the channel scanner is a separate change
1. **Confounding**: an unverified harness plus a new strategy means a negative verdict cannot be attributed. The harness must pass calibration first.
2. The infra is strategy-agnostic and reusable; the detector needs its own graduation (`scratchpad/channel_detection.py` → `src/analysis/channel_detection.py`) with its own tests.
3. Review budget: either alone approaches 400 lines.
This change ships a **synthetic test-only scanner fixture** (known-edge and known-no-edge) so the pipeline is exercised end-to-end without a research claim riding on it.

## Capabilities

### New Capabilities
- `portfolio-permutation`: permutation group semantics over a T×N panel; scheme selection, shared-index generation, shared blocks.
- `parameter-scope-declaration`: per-parameter `global`/`per_asset`/`shrunk` scoping and density gating.
- `scanner-strategy-execution`: universe execution interface and portfolio backtest.
- `portfolio-validation-pipeline`: L1-L5 orchestration over the aggregate — min-trades gate, panel walk-forward, OOS concatenation, verdict.

### Modified Capabilities
- None. `openspec/specs/` is empty; no existing spec requirements change.

## Approach

Additive seams, no rewrite of the single-asset path. `MultiMarketOHLC` becomes the carrier (already enforces index alignment via `validate_alignment`, which the shared-σ design requires). Permutation scheme is an explicit config field, never inferred — the wrong default is a silent statistical error, so it must be a recorded decision. Every new scheme's **size** is verified against the calibration harness from `statistical-calibration-audit` before any strategy runs through it: a permutation scheme nobody measured the Type-I rate of is an untested claim.

Reference behavior exists: `neurotrader888/mcpt` `bar_permute.get_permutation` already takes a `List[DataFrame]` with a shared permutation index; `bashtage/arch` uses a common bootstrap across models; White's Reality Check and Hansen's SPA reuse resampled time indices across models. tfactory diverged from its own lineage.

**Rough phasing** (three review-sized slices):
1. Permutation core — scheme enum, `MultiMarketOHLC` batch generation, shared blocks, calibration verification.
2. Execution seam — universe hook, `run_portfolio_backtest`, aggregation, parameter scoping.
3. Pipeline — panel walk-forward, L4/L5 portfolio semantics, orchestrator, reports.

## Affected Areas

| Area | Impact | Description |
|------|--------|-------------|
| `src/simulation/monte_carlo_engine.py:119` | Modified | `MultiMarketOHLC` overload, shared indices, shared blocks |
| `src/core/validation/base/config_classes.py` | Modified | `PermutationScheme`, universe + param-scope config |
| `src/core/strategies.py:62` | Modified | Universe execution hook (additive) |
| `src/core/backtest.py:89` | Modified | `run_portfolio_backtest` sibling |
| `src/core/validation/layers/{permutation,walk_forward,wf_permutation,position_sizing}_layer.py` | Modified | Portfolio semantics; WF positional → date-indexed |
| `src/core/validation/orchestrator.py` | Modified | Panel threading |
| `src/core/optimization.py:34` | Modified | Min-trades gate on aggregate count |
| `src/preprocessing.py:258` | Modified | `MultiMarketOHLC` promoted from dead code |
| `src/visualization/generators/` | Modified | Portfolio verdict, costs, per-asset attribution |
| `docs/STATISTICAL_FRAMEWORK.md` | Modified | New section: portfolio null + supersession of an earlier note |
| `tests/` | New | Calibration tests, synthetic scanner fixture |

## Risks

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| New scheme is itself miscalibrated | Med | Size verification on synthetic no-edge panels before any strategy runs; blocking gate |
| Survivorship bias — `DataFetcher` returns today's tickers, not point-in-time | High | Cannot fix in this change. Record universe + as-of date in the result; report an explicit survivorship caveat in the verdict |
| Row permutation destroys lagged cross-correlation | Low | Intended for per-asset-signal scanners; documented as invalidating lead-lag strategies |
| Aggregate trade count masks an edge concentrated in 2-3 assets | Med | Per-asset attribution in the report; concentration is a stated robustness criterion, not a pass/fail gate in v1 |
| Bar permutation exact only under iid/exchangeability, not "uncorrelated" (Romano/Tirlea/Wolf 2022) | Med | Documented assumption; `preserve_trend` blocks as the partial mitigation |
| Scope creep into selection-aware inference | Med | Fixed ex-ante universe is a hard v1 boundary |

## Rollback Plan

Every change is additive behind new methods, config fields, and enum values; the single-asset path is untouched, so a revert cannot regress existing validations. Three chained PRs → `git revert` per slice, newest first. No persistent-cache migration: portfolio runs use new fingerprint inputs (universe + scheme) and therefore new cache keys; existing entries are never read by the new path.

## Dependencies

- **`statistical-calibration-audit`** (blocking) — the calibration harness must exist to verify the portfolio scheme's Type-I rate. The `hypothesis_families.py` shared-row fix there is the same principle at strategy scope.
- `MultiMarketOHLC.validate_alignment` — shared-σ requires an identical index across assets; ragged calendars must be resolved upstream.

## Open Questions (statistically unresolved — do NOT decide silently)

1. **Aligned calendar vs. real universes**: shared-σ needs identical indices. Intersect dates (drops data), forward-fill (fabricates bars), or reject ragged universes? Rejecting is the only clearly sound option; confirm before spec.
2. **Trade-density floor for `per_asset` scope**: the threshold that makes per-asset optimization admissible has no principled value yet.
3. **Eje-B aggregator across WF windows**: block-bootstrap of the mean vs. sign test — both tolerate dependence; power differs.
4. **Layer 5 cohort width**: date-cohort resampling needs a block-length rule; concurrency structure is what defines it.

## Success Criteria

- [ ] `TIME_ALIGNED_JOINT` holds nominal size on synthetic no-edge panels with realistic cross-asset correlation; `INDEPENDENT_PER_ASSET` measurably fails there (the bias is demonstrated, not asserted).
- [ ] Synthetic known-edge scanner is detected; known-no-edge scanner is rejected.
- [ ] A single-asset validation run produces byte-identical results to `main` (no regression).
- [ ] Walk-forward windows are calendar-aligned with purge ≥ max per-asset lookback plus embargo; verified by test.
- [ ] Report shows aggregate verdict, per-asset attribution, transaction-cost sensitivity, and the survivorship caveat.
- [ ] Each slice under 400 changed lines.
