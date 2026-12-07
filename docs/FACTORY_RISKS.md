# Factory risks and limitations — living document

**Purpose**: an honest register of the GENERAL risks, assumptions and limitations of tfactory that
are not bugs, but properties of the system that every user of its verdicts must know. It is updated
whenever a risk appears, changes severity or is mitigated. (Bugs are tracked separately until they
are fixed.)

**Last updated**: 2026-08-14 (seeded at the close of the statistical audit register).

---

## R1 — Exchangeability assumption in all permutation tests

All bar-permutation tests (layers 2 and 4, monkey test) are exact under the COMPOSITE null "there is
no edge AND the bars are exchangeable". Volatility clustering violates exchangeability for
variance-sensitive statistics → a rejection may be due to the edge or to non-exchangeability
(Romano & Tirlea 2022). **Mitigation**: autocorrelation ladder (item 13: check → blocks →
NOT_VALIDATABLE); the harness CHARACTERIZES the distortion under GARCH (N3) instead of asserting
size=α; reports declare the composite null (visibility requirement).
**Residual**: the characterized distortion exists; read the reports with that in mind.

## R2 — Survivorship bias in the data — NO STRUCTURAL CHANGE, now caveated in the real report (portfolio-scanner-validation, 2026-09-07)

`DataFetcher` fetches TODAY's tickers: a universe defined by current membership imports survivorship
directly into the backtest (companies that went bankrupt are missing). No point-in-time source is
available. **Still no structural fix** — it is a limit of the data layer, not of the validation
pipeline. **What did change**: the portfolio path now RENDERS the caveat literally and mandatorily in
every multi-asset report, whether PASS or FAIL
(`src/visualization/generators/portfolio_validation_generator.py::SURVIVORSHIP_CAVEAT`,
`openspec/specs/validation-transparency/spec.md` VT12) — previously it was a design obligation
without an implementation; it is now text verified by a test in the real output. Known upward bias,
unmitigated.

## R3 — Simplified transaction-cost modeling

Fixed slippage and commission per position transition. No market impact, no spreads that vary by
volatility regime, no shorting (borrow) costs. A sobering precedent (Bajgrowicz & Scaillet 2012): low
costs erased ALL the in-sample performance of 7,846 technical rules. **Mitigation**: verdicts must be
reported with cost sensitivity (part of the visibility requirement); high-turnover strategies are the
most exposed.

## R4 — Reproducibility break from fixing the lookahead (item 10) — APPLIED (P1, 2026-08-18)

The fix of the 1-bar lookahead (Contract A, D1 in `backtest.py._matrix_backtest_core`) HAS BEEN
APPLIED and INVALIDATED all numbers generated with the previous engine (`pre_contract`): outputs under
`test_outputs/**`, `strategies/*/reports/**`, `comparison_analysis_output/` and any persistent cache
computed before the token bump. The metrics of momentum strategies FELL when regenerated (expected —
it is honesty, not regression); see the B0→B1 detail in
`tests/calibration/baselines/{B0,B1}.json` (`compare_baselines`).

**Invalidation table** (everything generated before this fix, without exception):
- `test_outputs/**` — regenerated on the causal engine in the approved curation (task 1.14).
- `strategies/*/reports/**` — same.
- `comparison_analysis_output/` — regenerable on demand by `strategy_comparison_analysis.py`;
  it was removed from the repo (not versioned) because it carried the same engine obsolescence as
  `test_outputs/**` and was missing from the original invalidation list.
- Any persistent cache entry (`.pkl`/`.json`) computed under the `pre_contract` token — invalidated
  automatically by the `algo_registry` bump (D3): the fingerprint changes and the old entry produces
  a clean MISS, never a stale HIT.

**Mitigation applied**: cache token bump (`execution_contract=contract_a_v1`), full curated
regeneration, a contract guard test (`tests/unit/test_execution_contract.py`, EC3) that verifies the
CONTRACT —not the internal mechanism— so any future reimplementation that reintroduces the lookahead
is caught again.
**Residual**: any conclusion from previous sessions based on MAGNITUDES (not on mechanisms) must be
re-evaluated post-fix; conclusions based on mechanisms (e.g. "the engine uses matrices") remain valid.

## R5 — Low-frequency strategies structurally not validatable per asset — SUBSTANTIALLY MITIGATED (portfolio-scanner-validation, 2026-09-07)

The adaptive floor (10 trades/year) scales with time: more history does NOT help a strategy that
trades little by design (measured: cvx_rsi_range tops out at 4-5.5 trades/year in any window). **The
portfolio/scanner path now EXISTS and runs end to end** (`PanelObjective`, DG22): the minimum-trades
gate is evaluated on the aggregated `PER_TRADE` count of the WHOLE declared universe, not per asset —
measured with the known-with-edge synthetic fixture (26 assets × ~5 triggers/year, no individual asset
exceeds the floor, the pooled count does). **Residual**: there is still a single GLOBAL parameter set
per run (there is no portfolio grid-search optimizer in v1, see
`openspec/changes/archive/2026-09-20-portfolio-scanner-validation/tasks.md`, note 2.19); a
low-frequency strategy PER ASSET whose edge does not hold at the aggregate level still receives
NOT_VALIDATABLE or FAIL in Layer 4 — correct, and no longer limiting for lack of a route.

## R6 — The search for the optimal f (layer 5) is an uncorrected selection — UPDATED (P6/P11, 2026-09-02)

Optimizing f (grid/GA over the leverage space) is also pick-the-best, and no layer corrects that
multiplicity (the DSR/PBO equivalent for the f space does not exist). This risk remains OPEN as is —
P6 did not add that correction. What P6 DID add is a more honest quantification of tail risk once f
is chosen: `vince_drawdown_risk` now reports exact order-statistic confidence intervals for the CAR
p95 and the max_dd p99 (`car_ci_lower/upper`, `max_dd_ci_lower/upper`, with `quantile_level` and
`ci_level` separated — previously conflated into a single `confidence`). **P11 note**: those fields
exist in `VinceDrawdownRiskResult` but `position_sizing_layer.py` still does NOT forward them to
`PathRiskDiagnostic` (which only copies the `car` point) — the layer-5 report does not show them
today; see the finding recorded in `apply-progress.md` (P11) of the statistical-calibration-audit
change (`openspec/changes/archive/2026-09-03-statistical-calibration-audit/apply-progress.md`) for
follow-up.
**Severity**: lower than the parameter grid (small search space, smooth objective), but recorded.
**Future mitigation**: sensitivity of f (plateau vs point) in the layer-5 report, and wiring the
newly added CI fields through to the report.

**Breakdown (portfolio-optimization-layers, 2026-10-01).** R6 grouped two distinct selection biases;
they should not be merged:

- **Selection bias of the parameter grid — now MEASURED on the panel path.** Panel Layer 2 re-searches
  the full grid on every permuted replicate (a joint, time-aligned draw shared across assets and
  columns), so the null includes the selection of the maximum over `P`. Calibration: L2 and L4 with
  size inside the Clopper-Pearson interval at ρ ∈ {0, 0.5, 0.9}
  (`STATISTICAL_FRAMEWORK.md` §7.6). This covers only the panel grid; the single-asset path already
  measured this with its Layer 2.
- **Selection bias of the search for the optimal f (layer 5) — STILL OPEN, unchanged.** Nothing in this
  change corrects or measures the multiplicity of the f space. All the text above (severity, future
  mitigation, unwired CI fields) remains in force. R6 is NOT closed.

## R7 — Data quality and availability

Sources: daily Tiingo/Yahoo (Alpha Vantage intermittent). No systematic cross-validation between
sources, no formally verified handling of splits/dividends, daily bars only.
**Mitigation**: a data pre-flight as a future improvement; fetches are recorded in logs.

## R8 — Calibration coverage — UPDATED (P0-P10/P11, 2026-09-02)

The calibration harness (`src/simulation/calibration/`, `tests/calibration/`) ALREADY EXISTS and
verifies the promises UNDER THE NULLS IT SIMULATES (N1-N6). A promise can hold under N1-N6 and fail
under market dynamics that are not represented. The levels measured per gate (replacing the
previously assumed levels) are tabulated in `STATISTICAL_FRAMEWORK.md` §5.0. **Mitigation**: N5
(blocks of real returns) bounds the gap; the limitation is now rendered explicitly in EVERY HTML
validation report (P11, "Standing Limitations" in `validation_report.html`) instead of living only in
this document.

## R9 — Tier S items pending primary verification

Two conclusions remain supported by secondary sources (see section 0 of the register): the MinBTL
formula (M3 — conditional: without a primary source it is not implemented) and the superiority of
StepSPA (deferred). **Rule**: nothing Tier S is coded without verifying the primary source.

## R10 — A single asset per run — CLOSED (portfolio-scanner-validation, 2026-09-07)

The architecture validated a strategy on ONE symbol per run. **The portfolio path now exists and runs
end to end** (`LayerExecutionContext.universe`, panel Layers 3-5, a single pooled L4 verdict via
`TIME_ALIGNED_JOINT` — see `STATISTICAL_FRAMEWORK.md` §6): a declared `MultiMarketOHLC` of N assets
with an aligned calendar produces an aggregate verdict, with per-asset attribution reported (never
gated, RATIFIED C) and the single-asset path untouched (dispatch lock, three non-regression locks,
design §1). There is still no portfolio Layer 1/2 (no multi-asset grid-search nor in-sample
portfolio permutation in v1 — deferred, see `design.md` §7) nor universe selection inside each
replicate (universe fixed ex ante, a single aggregate hypothesis). The "single asset" risk is closed;
the derived risks that do persist are documented in R2 (survivorship) and R5 (single global
parameter residual).

---

**Relation to other docs**: the theory is in `STATISTICAL_FRAMEWORK.md`; change proposals are in
`openspec/changes/`.
