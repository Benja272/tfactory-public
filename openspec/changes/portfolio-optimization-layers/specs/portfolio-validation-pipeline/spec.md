# Delta for Portfolio Validation Pipeline

## MODIFIED Requirements

### Requirement: Panel walk-forward is calendar-aligned with per-window re-optimized parameters

Walk-forward windows MUST be calendar-aligned and date-indexed (not positional). For each
window, the strategy parameters θ̂_w used to score that window's OOS slice MUST be
selected by the Panel L1 grid optimizer on that window's TRAIN slice ONLY. Each asset MUST
receive its own REAL, unpermuted warm-up before its OOS slice. The TRAIN slice MAY end
exactly where the OOS slice begins (contiguous windows, no purge): the TRAIN objective is
realized P&L over TRAIN bars only, so for a causal strategy no TRAIN observation depends on
an OOS bar. Purge and embargo are NOT applied on this path; they belong to the B7 opt-in
OOS-independence mode, which is out of scope.
(Previously: fixed per-window parameters, "no re-optimization in v1" —
`config_classes.py:175-179`, `walk_forward_layer.py:250-252`. Also previously: "Purge MUST
be at least the max per-asset warm-up lookback plus embargo" — never implemented by the
archived change (`purge_bars`, `panel_windows.py:122`, has no consumer; windows are built
with `train_end == oos_start`, `panel_windows.py:100-101`) and removed here because purge
guards forward-spanning labels, which this path does not have. Causality is enforced by
the panel causality guard instead.)
(Decision: items 2+3, 11; an earlier note orchestrator gate note; Phase: slice 3.)

#### Scenario: Uniform warm-up is real

- GIVEN a panel of assets and a window whose OOS slice begins at `oos_start`
- WHEN the window is scored
- THEN every asset was preceded by the same real, unpermuted warm-up of
  `min(oos_start, warmup_bars)` bars, and only `[oos_start, oos_end)` is scored
  (`tests/unit/test_walk_forward_layer.py:107`; narrowing recorded in D-008)

#### Scenario: Contiguous windows carry no TRAIN-to-OOS dependency

- GIVEN a causal strategy and a window with TRAIN bars [a, b) and OOS bars [b, c)
- WHEN θ̂_w is selected on the TRAIN slice
- THEN the TRAIN objective reads no bar return at or after index b
- AND no purge or embargo gap is inserted between b and the first OOS bar

#### Scenario: θ̂_w depends only on TRAIN

- GIVEN a window with a TRAIN slice and an OOS slice
- WHEN θ̂_w is selected for that window
- THEN it depends only on bars inside the TRAIN slice, never on that window's OOS slice
  or on any later window

## ADDED Requirements

### Requirement: Panel Layer 1 is a non-gating grid optimizer

Panel Layer 1 MUST select the best parameter set θ over the PORTFOLIO objective via grid
search and MUST report θ together with its diagnostics. It MUST carry no verdict label
and MUST NOT function as a gate. Its output MUST feed Layer 2 and the report only; it
MUST NEVER feed Layer 3, Layer 4, or Layer 5 OOS scoring.
(Decision: Proposal question round #2, resolved 2026-09-22; Design: an earlier note.)

#### Scenario: Report has no verdict badge

- GIVEN a completed Panel Layer 1 result
- WHEN it is inspected
- THEN it shows the selected θ and its diagnostics, and carries no PASS/FAIL label

#### Scenario: L1 output never reaches OOS scoring

- GIVEN a full L1→L4 panel run
- WHEN the parameters used to score any OOS window are traced
- THEN none of them originate from the full-history L1 selection

### Requirement: Layer 4 consumes per-window θ̂_w, never the L1 selection

Layer 4 MUST score each OOS window using that window's own θ̂_w produced by Layer 3,
staying conditional (no re-selection inside replicates). No OOS-scored quantity in
Layer 3, 4, or 5 MAY use parameters selected on data that includes that OOS window.
(Decision: an earlier note orchestrator gate note — binding constraint; Phase: slice 3.)

#### Scenario: Conditional test per window

- GIVEN a panel walk-forward run with K windows
- WHEN Layer 4 permutes replicates inside window w
- THEN θ̂_w stays fixed across all replicates of that window

### Requirement: Layer 5 sizes the pooled OOS stream built from per-window θ̂_w

Panel Layer 5 MUST build its pooled OOS stream by concatenating each window's OOS
returns scored with that window's own θ̂_w, then size the resulting pooled stream.
(Decision: Proposal question round #1, resolved 2026-09-22.)

#### Scenario: Pooled stream reflects per-window parameters

- GIVEN K windows each with its own θ̂_w
- WHEN Layer 5 assembles its pooled OOS stream
- THEN window w's contribution was scored with θ̂_w, never with another window's
  parameters or the L1 selection

### Requirement: Batched panel grid combination matches the reference aggregator

The batched Panel L1 mechanism (N per-asset (T,P) core calls combined post-hoc) MUST
combine per-asset returns using the SAME non-linear cross-sectional aggregation
`log(1 + Σ_i w_i·(exp(r_i) − 1))` used by `PanelObjective.evaluate`, never a raw sum of
log returns.
(Design: an earlier note risk "raw log-return sum in batched L1"; explore.md batching
mechanism.)

#### Scenario: Batched and unbatched objective agree

- GIVEN the same parameter set evaluated once via the batched grid path and once via
  `PanelObjective.evaluate`
- WHEN the two objective values are compared
- THEN they are numerically equal

### Requirement: Panel Layer 4's observed statistic equals Layer 3's pooled statistic

The observed criterion Layer 4 scores MUST equal, bit-for-bit, the pooled OOS statistic
Layer 3 reports for the same run.
(Proposal Success Criteria.)

#### Scenario: No silent divergence

- GIVEN a completed panel run
- WHEN Layer 4's observed statistic and Layer 3's pooled statistic are compared
- THEN they are bit-for-bit identical

### Requirement: The single-asset path is unaffected

Introducing panel L1/L2 and per-window re-optimization MUST NOT change any single-asset
validation result.
(Proposal Success Criteria; Approach — "single-asset path untouched".)

#### Scenario: Single-asset regression is byte-identical

- GIVEN `tests/integration/test_single_asset_regression.py` run before and after this
  change
- WHEN its fixed-seed results are compared
- THEN they are byte-identical
