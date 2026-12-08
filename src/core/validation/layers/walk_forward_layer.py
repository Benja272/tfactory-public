"""
Layer 3: Walk-Forward Testing

This layer performs walk-forward testing with intelligent caching for subsequent tests.
Extracted from TesterCore.run_walk_forward_test() lines 687-898.
"""

import traceback
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.metrics import calculate_performance_metrics
from src.core.panel_grid_evaluator import PanelGridEvaluation, PanelGridEvaluator, PanelParameterGrid
from src.core.portfolio_return_series import PortfolioReturnSeriesProducer
from src.core.result_types.backtest_results import PanelPositions
from src.core.result_types.optimization_results import OptimizationResult
from src.core.result_types.tester_results import (
    BootstrapConsistencyResult,
    OOSPeriodResult,
    RegimeBreakdownResult,
    RegimePerformance,
    StatisticalTestResult,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
from src.core.validation.base.execution_context import REPORT_RENDER_ERRORS, LayerExecutionContext
from src.core.validation.base.layer_base import BaseValidationLayer
from src.core.validation.panel_windows import (
    BOUNDARY_CARRY_PORTED_REASON,
    TRANSITION_BAR_EXCLUSION_REASON,
    DateWindow,
    PanelOOSWindowArtifact,
    PanelWindowPlanner,
)
from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS, ConsistencyPanel
from src.core.validation.results.wf_permutation_results import OOSWindowArtifact
from src.logger_instance import validation_logger
from src.preprocessing import MultiMarketOHLC, OHLCData
from src.simulation.bootstrap_engine import BootstrapEngine

# PEC2 (design §9): panel Layer 3 re-selects θ̂_w per window on TRAIN, and
# Layers 4/5 read those per-window selections -- a panel cache entry computed
# under the one-fixed-parameter-set scheme must miss.
register_algo_token("panel_window_selection", "v1")

# Same degenerate-stream tolerance as `permutation_layer.DEGENERATE_NULL_STD_TOLERANCE`
# (not imported: that module reaches this one through the Layer 4 import chain).
# Exact `== 0` would miss floating-point noise such as 1e-15.
DEGENERATE_BOOTSTRAP_STD_TOLERANCE = 1e-12


def _majority_vote_regime_label(
    hidden_states: np.ndarray,
    state_labels: Dict[int, str],
    oos_start: int,
    oos_end: int,
) -> str:
    """Return the modal regime label for a given OOS window slice.

    Args:
        hidden_states: Full array of HMM state integers for the OOS data.
        state_labels: Mapping from state integer to string label.
        oos_start: Start index (inclusive) of the OOS window within hidden_states.
        oos_end: End index (exclusive) of the OOS window within hidden_states.

    Returns:
        The regime label that appears most frequently in the window (mode).
        Ties are broken by the smallest state integer (first argmax behaviour).
    """
    window = hidden_states[oos_start:oos_end]
    if len(window) == 0:
        return "unknown"
    values, counts = np.unique(window, return_counts=True)
    dominant_state = int(values[np.argmax(counts)])
    return state_labels.get(dominant_state, f"state_{dominant_state}")


def _aggregate_regime_performances(periods: List[OOSPeriodResult]) -> RegimeBreakdownResult:
    """Aggregate OOS performance statistics per regime label.

    Considers only periods where regime_label is set and validatable is True
    and oos_performance is finite.

    Args:
        periods: List of OOSPeriodResult objects with regime_label already populated.

    Returns:
        RegimeBreakdownResult with per-regime statistics.
    """
    groups: Dict[str, List[float]] = {}
    for p in periods:
        if p.regime_label is None:
            continue
        if p.validatable is False:
            continue
        if not np.isfinite(p.oos_performance):
            continue
        groups.setdefault(p.regime_label, []).append(p.oos_performance)

    total_labeled = sum(len(v) for v in groups.values())

    regime_performances = []
    for label, perfs in groups.items():
        n = len(perfs)
        arr = np.array(perfs)
        rp = RegimePerformance(
            regime_label=label,
            n_periods=n,
            mean_oos_performance=float(np.mean(arr)),
            std_oos_performance=float(np.std(arr, ddof=0)) if n > 1 else 0.0,
            positive_periods=int(np.sum(arr > 0)),
            coverage_pct=float(n / total_labeled) if total_labeled > 0 else 0.0,
        )
        regime_performances.append(rp)

    regime_performances.sort(key=lambda x: x.mean_oos_performance, reverse=True)

    n_states = len(groups)
    return RegimeBreakdownResult(
        regime_performances=regime_performances,
        n_states_detected=n_states,
        detector_config=f"RegimeDetector(n_states={n_states})",
    )


def _compute_regime_breakdown(
    oos_results: List[OOSPeriodResult],
    regime_analysis,
    config: WalkForwardLayerConfig,
) -> Optional[RegimeBreakdownResult]:
    """Attach per-period regime labels and aggregate into RegimeBreakdownResult.

    Import of RegimeDetector is NOT at module level to avoid mandatory hmmlearn
    dependency when enable_regime_breakdown=False.

    Args:
        oos_results: Walk-forward period results (mutated in-place to set regime_label).
        regime_analysis: RegimeAnalysisResult from RegimeDetector.detect_regimes().
        config: Walk-forward config (currently unused, kept for future extension).

    Returns:
        RegimeBreakdownResult, or None if no valid periods.
    """
    hidden_states = regime_analysis.hidden_states
    state_labels = regime_analysis.state_labels

    for period in oos_results:
        # An empty or out-of-range window already maps to "unknown" inside the vote;
        # any other failure is a real error and propagates.
        period.regime_label = _majority_vote_regime_label(hidden_states, state_labels, period.oos_start, period.oos_end)

    return _aggregate_regime_performances(oos_results)


class CausalityViolationError(RuntimeError):
    """
    Raised when the walk-forward causality guardrail detects strategy lookahead.

    The 1-bar extension check works as follows:
      1. After computing oos_pos over the warm + OOS slice, extend the warm slice
         by exactly one extra bar (if oos_end < n_data) and re-run resolve_positions.
      2. Clip the extended result to the same [oos_start:oos_end] window.
      3. Compare element-wise with the original oos_pos.
      4. A mismatch means the strategy reads future data at the position boundary
         (i.e., bar oos_end leaks into positions at bar oos_end-1 or earlier).

    Known limitation: only detects 1-bar lookahead. k-bar lookahead for k > 1 is
    not caught by this check and requires k-extended re-runs.
    """


class PanelAdmissionRefusedError(RuntimeError):
    """The DG22 portfolio-wide min-trades gate refused admission.

    Typed to match `CausalityViolationError`'s style in this same module: a
    named exception a caller can catch specifically, rather than a bare
    `RuntimeError` indistinguishable from any other failure raised here
    (Judgment Day round 1, Slice 3a, Block 3.5).
    """


class PanelCausalityViolationError(RuntimeError):
    """The panel path detected positions that depend on bars they must not see.

    Raised by two checks (design §5-6):
      * the INCREMENTAL prefix-reuse audit: full-history positions truncated
        at the first window's boundary b differ from a cold resolve on
        `[0, b)` -- reusing the prefix would let later bars reach an earlier
        window's selection, so both the reuse and the run are refused;
      * the 1-bar extension guard in `_score_panel_window` (the panel port of
        `CausalityViolationError`'s check): re-resolving the warm OOS slice
        extended by one bar changes a position inside `[oos_start, oos_end)`.

    Known limitation, shared with `CausalityViolationError`: the extension
    guard only detects 1-bar lookahead at the window's end.
    """


@dataclass(frozen=True)
class PanelWindowSelection:
    """One panel walk-forward window's parameter selection (design §5).

    The full `param_grid` is searched by `PanelGridEvaluator` on the window's
    TRAIN span `[train_start, train_end)` only, DG22 applies at that span's
    own threshold, and the winner follows the one grid tie rule
    (`PanelGridEvaluation.best_index()`). `admitted` is False when DG22 gated
    out every grid column on the TRAIN span; such a window is excluded,
    symmetrically, from Layer 3's pooled stream, Layer 4's observed and null
    sums, and Layer 5 (a flat segment there).
    """

    period_idx: int
    train_start: int
    train_end: int
    admitted: bool
    params: Optional[Dict[str, float]]
    grid_index: Optional[int]
    train_objective: Optional[float]
    """Log-space portfolio TOTAL_RETURN of `params` over the TRAIN span
    (ALL_BARS), the value the argmax selected on. None when not admitted."""
    n_admissible: int
    min_trades_threshold: int


@dataclass(frozen=True)
class PanelWindowScore:
    """One scored panel OOS window: the portfolio ALL_BARS series, each
    asset's own series, and the positions decided for `[oos_start, oos_end)`
    under the window's selected parameters."""

    observed_bar_returns: NDArray[np.float64]
    per_asset_bar_returns: Dict[str, NDArray[np.float64]]
    oos_positions: Dict[str, pd.Series]
    oos_trade_count: int
    """Trade entries over the scored OOS span, summed across assets (the same
    `trade_counts` kernel definition Layer 1's gate uses)."""


@dataclass(frozen=True)
class PanelWindowOOSContribution:
    """One scored window's OOS contribution, read from the series Layer 3 cached."""

    period_idx: int
    total_return: float
    """Sum of the window's portfolio OOS bar log returns (a LOG return, not a percentage)."""
    n_bars: int
    n_trades: int


def pooled_panel_oos_bar_returns(cache: Dict[int, NDArray[np.float64]]) -> NDArray[np.float64]:
    """The panel pooled OOS stream: every scored window's cached bar returns
    concatenated in window order. The ONE pooling rule Layers 3, 4 and 5
    share, so Layer 4's observed statistic is Layer 3's pooled statistic by
    construction."""
    if not cache:
        return np.empty(0, dtype=np.float64)
    return np.concatenate([cache[i] for i in sorted(cache)])


class BootstrapStatus(Enum):
    """Why the Layer 3 panel bootstrap range is, or is not, populated: a `None`
    range is never ambiguous between a disabled test and a skipped one."""

    RAN = "ran"
    DISABLED = "disabled"
    SKIPPED_TOO_SHORT = "skipped_too_short"
    SKIPPED_ZERO_VARIANCE = "skipped_zero_variance"


@dataclass(frozen=True)
class PortfolioConsistencyPanelResult:
    """Panel Layer 3 descriptive result (PV5, RATIFIED A3): NO PASS/FAIL badge.

    The sign test is shown as a COUNT (`windows_positive`/`windows_total`),
    never a p-value; the bootstrap is a RANGE on the pooled OOS mean. Both are
    descriptive only -- design §6 forbids a p-value anywhere in this panel.
    """

    windows_positive: int
    windows_total: int
    worst_window_total_return: float
    dispersion: float
    """Std of per-window portfolio total returns."""
    bootstrap_ci_lower: Optional[float]
    bootstrap_ci_upper: Optional[float]
    per_asset_attribution: Dict[str, float]
    """Each asset's summed ALL_BARS log-return contribution across every
    pooled window -- the raw input VT13's 1/HHI headline is computed from."""
    effective_asset_count: Optional[float]
    """RATIFIED C2 headline: `1/HHI` over each asset's ABSOLUTE share of total
    attribution magnitude -- "effective number of assets carrying the edge".
    Ranges from 1 (one asset carries everything) to `len(symbols)` (perfectly
    even split). Computed here, not in the renderer (P11): this is a
    statistic, and the renderer may only consume it. `None` when
    `per_asset_attribution`'s total magnitude is <= 0 (empty, or every asset's
    contribution cancels to exactly zero) -- outside the documented `[1,
    len(symbols)]` domain, so left undefined rather than reported as a
    misleading `0.0` (Judgment Day round 1, Slice 3b fix round)."""
    top3_share: Optional[float]
    """RATIFIED C1 (shown beneath C2): the top 3 assets' combined absolute
    attribution share of the total. `None` under the same undefined-domain
    condition as `effective_asset_count` above -- both are undefined or both
    are defined together, never one without the other."""
    symbols: List[str]
    as_of_date: pd.Timestamp
    scheme_name: str
    independent_per_asset_justification: Optional[str]
    n_windows: int
    """Windows planned. `windows_total` counts the windows actually scored:
    a window whose TRAIN span admits no parameter set is not scored."""
    pooled_oos_total_return: float
    """Sum of the pooled OOS bar-return stream (log space): the statistic
    Layer 4 tests, computed through the same `pooled_panel_oos_bar_returns`."""
    pooled_oos_bar_count: int
    """Length of the pooled OOS bar-return stream the statistic is summed over."""
    window_oos: Tuple[PanelWindowOOSContribution, ...]
    """One entry per scored (admitted) window, in window order."""
    window_selections: Tuple[PanelWindowSelection, ...]
    """One entry per PLANNED window, in window order, admitted or not."""
    recommendation: str = L3_PANEL_STATUS
    transition_bar_excluded: bool = True
    """Slice 3b (task 3.33): `False` when the Contract-A boundary carry
    recovered EVERY window's own transition bar this run (see
    `BOUNDARY_CARRY_PORTED_REASON`); `True` only if at least one window fell
    back to Slice 3a's containment (warm-up disabled, or the true series
    origin) -- see `transition_bar_exclusion_reason`."""
    transition_bar_exclusion_reason: str = TRANSITION_BAR_EXCLUSION_REASON
    bootstrap_status: BootstrapStatus = BootstrapStatus.DISABLED
    """Outcome of the bootstrap range on the pooled OOS mean (see `BootstrapStatus`)."""


@dataclass(frozen=True)
class _PeriodWindow:
    """Train and OOS index bounds of one walk-forward period (positions within the OOS data segment)."""

    train_start: int
    train_end: int
    oos_start: int
    oos_end: int

    def to_period_result(
        self,
        period_idx: int,
        best_params: Dict[str, Any],
        oos_performance: float,
        train_performance: float,
        validatable: bool,
    ) -> OOSPeriodResult:
        """Build the period's `OOSPeriodResult` (1-based period number)."""
        return OOSPeriodResult(
            period=period_idx + 1,
            train_start=self.train_start,
            train_end=self.train_end,
            oos_start=self.oos_start,
            oos_end=self.oos_end,
            train_size=self.train_end - self.train_start,
            oos_size=self.oos_end - self.oos_start,
            best_params=best_params,
            oos_performance=oos_performance,
            train_performance=train_performance,
            validatable=validatable,
        )


@dataclass(frozen=True)
class _ScoredOOSInputs:
    """Positions and log returns scored for one OOS window (see CONTRACT-A BOUNDARY CARRY)."""

    oos_pos: pd.Series
    """Decided positions clipped to exactly `[oos_start, oos_end)`."""
    scored_positions: pd.Series
    """Positions fed to the backtester; one leading bar longer when `carry_boundary`."""
    scored_log_returns: pd.Series
    carry_boundary: bool


@dataclass(frozen=True)
class _PanelWindowScores:
    """Per-window OOS scores and the caches Layer 4 reads back."""

    oos_bar_returns_cache: Dict[int, NDArray[np.float64]]
    per_asset_bar_returns_cache: Dict[int, Dict[str, NDArray[np.float64]]]
    oos_decided_positions: Dict[int, Dict[str, pd.Series]]
    window_totals: List[float]
    window_oos: List[PanelWindowOOSContribution]
    window_has_carry: List[bool]


@dataclass(frozen=True)
class _PanelBootstrap:
    """Panel bootstrap outcome: its status and, only when it ran, the CI bounds."""

    status: BootstrapStatus
    ci_lower: Optional[float]
    ci_upper: Optional[float]


class WalkForwardLayer(BaseValidationLayer):
    """
    Layer 3: Walk-Forward Testing

    Performs walk-forward testing with intelligent caching for subsequent tests.
    This method performs the actual walk-forward optimization and backtesting
    while populating all caches for efficient reuse in other validation layers.
    """

    def __init__(self):
        super().__init__("Layer 3: Walk-Forward Testing", "layer_3_walk_forward")

    def _execute_panel_layer(
        self, context: LayerExecutionContext, config: WalkForwardLayerConfig
    ) -> PortfolioConsistencyPanelResult:
        """Panel Layer 3 (design §3, §5-6, PV2/PV5): calendar walk-forward
        windows over `context.universe`, descriptive-only (RATIFIED A3, no
        verdict).

        θ̂_w is re-selected per window on TRAIN: the full `param_grid` is
        evaluated on `[train_start, train_end)` only (`train_end == oos_start`,
        no purge gap), DG22 applies per window at the TRAIN span's own
        threshold, and the shared tie rule picks the winner. A window with no
        admissible parameter set is excluded from every downstream stream;
        zero admitted windows raise `PanelAdmissionRefusedError`. The
        causality guard runs: the INCREMENTAL prefix-reuse audit and the 1-bar
        extension check both raise `PanelCausalityViolationError`. Layer 1 is
        never read (design §3: L1 feeds only L2 and reporting).
        """
        universe = context.universe
        # C4 diagnostic at THIS production entry too, before any panel work.
        MultiMarketOHLC.require_aligned_universe(universe.markets)
        pconfig = context.portfolio_config
        if pconfig is None:
            raise RuntimeError("Panel Layer 3 requires context.portfolio_config with a declared param_grid.")
        strategy_class = context.strategy_class
        symbols = list(universe.symbols)
        grid = PanelParameterGrid.from_param_grid(strategy_class, pconfig.param_grid)

        validation_logger.log_progress("Running portfolio panel walk-forward test...")

        windows = PanelWindowPlanner.plan(universe, config)
        selections = self._select_window_params(strategy_class, universe, grid, windows, config, pconfig.weights)
        if not any(selection.admitted for selection in selections.values()):
            raise PanelAdmissionRefusedError(
                f"Portfolio panel walk-forward refused admission: no walk-forward window's TRAIN span "
                f"admitted any of the {len(grid.combos)} grid combinations (DG22, per window) across "
                f"{len(windows)} windows."
            )

        memory_cache = context.get_memory_cache()
        memory_cache["_panel_windows"] = windows
        memory_cache["_panel_symbols"] = symbols
        memory_cache["_panel_weights"] = pconfig.weights
        memory_cache["_panel_window_selections"] = selections
        memory_cache["_panel_scheme"] = pconfig.scheme
        memory_cache["_panel_justification"] = pconfig.independent_per_asset_justification
        memory_cache["_panel_allow_long"] = strategy_class.ALLOW_LONG
        memory_cache["_panel_allow_short"] = strategy_class.ALLOW_SHORT

        scored = self._score_panel_windows(context, config, windows, selections, symbols)
        window_totals = scored.window_totals
        oos_bar_returns_cache = scored.oos_bar_returns_cache
        per_asset_bar_returns_cache = scored.per_asset_bar_returns_cache

        transition_bar_excluded, transition_bar_exclusion_reason = self._transition_bar_declaration(
            scored.window_has_carry
        )
        self._publish_panel_scores(
            memory_cache, config, scored, transition_bar_excluded, transition_bar_exclusion_reason
        )

        pooled_bar_returns = pooled_panel_oos_bar_returns(oos_bar_returns_cache)
        per_asset_attribution = {
            symbol: float(sum(per_asset_bar_returns_cache[i][symbol].sum() for i in per_asset_bar_returns_cache))
            for symbol in symbols
        }
        effective_asset_count, top3_share = self._concentration_stats(per_asset_attribution)
        bootstrap = self._panel_bootstrap_range(config, pooled_bar_returns)
        bootstrap_status = bootstrap.status

        result = PortfolioConsistencyPanelResult(
            windows_positive=sum(1 for t in window_totals if t > 0),
            windows_total=len(window_totals),
            worst_window_total_return=float(min(window_totals)) if window_totals else float("nan"),
            dispersion=float(np.std(window_totals)) if len(window_totals) > 1 else 0.0,
            bootstrap_ci_lower=bootstrap.ci_lower,
            bootstrap_ci_upper=bootstrap.ci_upper,
            per_asset_attribution=per_asset_attribution,
            effective_asset_count=effective_asset_count,
            top3_share=top3_share,
            symbols=symbols,
            as_of_date=universe.index[-1],
            scheme_name=pconfig.scheme.name,
            independent_per_asset_justification=pconfig.independent_per_asset_justification,
            n_windows=len(windows),
            pooled_oos_total_return=float(np.sum(pooled_bar_returns)),
            pooled_oos_bar_count=int(pooled_bar_returns.size),
            window_oos=tuple(scored.window_oos),
            window_selections=tuple(selections[i] for i in sorted(selections)),
            transition_bar_excluded=transition_bar_excluded,
            transition_bar_exclusion_reason=transition_bar_exclusion_reason,
            bootstrap_status=bootstrap_status,
        )
        if bootstrap_status in (BootstrapStatus.SKIPPED_TOO_SHORT, BootstrapStatus.SKIPPED_ZERO_VARIANCE):
            validation_logger.log_result("Panel Layer 3 bootstrap range", bootstrap_status.value, warning=True)
        validation_logger.log_progress(
            f"Portfolio panel walk-forward complete: {result.windows_positive}/{result.windows_total} "
            "windows positive (descriptive, no verdict)"
        )
        return result

    @staticmethod
    def _transition_bar_declaration(window_has_carry: List[bool]) -> Tuple[bool, str]:
        """Slice 3b (task 3.33): the result-level declaration is honest about
        THIS run -- `False`/ported only when every window recovered its own
        transition bar; `True`/Slice-3a-reason if even one window fell back
        (warm-up disabled, or the true series origin).
        """
        transition_bar_excluded = not (bool(window_has_carry) and all(window_has_carry))
        reason = TRANSITION_BAR_EXCLUSION_REASON if transition_bar_excluded else BOUNDARY_CARRY_PORTED_REASON
        return transition_bar_excluded, reason

    @staticmethod
    def _publish_panel_scores(
        memory_cache: dict,
        config: WalkForwardLayerConfig,
        scored: _PanelWindowScores,
        transition_bar_excluded: bool,
        transition_bar_exclusion_reason: str,
    ) -> None:
        """Hand the per-window OOS caches to Layer 4 through the memory cache."""
        memory_cache["_panel_oos_bar_returns_cache"] = scored.oos_bar_returns_cache
        memory_cache["_panel_per_asset_bar_returns_cache"] = scored.per_asset_bar_returns_cache
        memory_cache["_panel_oos_decided_positions"] = scored.oos_decided_positions
        memory_cache["_panel_warmup_bars"] = config.warmup_bars
        memory_cache["_panel_transition_bar_excluded"] = transition_bar_excluded
        memory_cache["_panel_transition_bar_exclusion_reason"] = transition_bar_exclusion_reason
        memory_cache["_panel_base_walk_forward_complete"] = True

    def _score_panel_windows(
        self,
        context: LayerExecutionContext,
        config: WalkForwardLayerConfig,
        windows: List[DateWindow],
        selections: Dict[int, PanelWindowSelection],
        symbols: List[str],
    ) -> _PanelWindowScores:
        """Score every admitted window's OOS span under its own selected params."""
        universe = context.universe
        strategy_class = context.strategy_class
        weights = context.portfolio_config.weights
        oos_bar_returns_cache: Dict[int, NDArray[np.float64]] = {}
        per_asset_bar_returns_cache: Dict[int, Dict[str, NDArray[np.float64]]] = {}
        oos_decided_positions: Dict[int, Dict[str, pd.Series]] = {}

        backtester = Backtester(commission_type="percentage")
        window_totals: List[float] = []
        window_oos: List[PanelWindowOOSContribution] = []
        window_has_carry: List[bool] = []

        for period_idx, window in enumerate(windows):
            selection = selections[period_idx]
            if not selection.admitted:
                validation_logger.log_progress(
                    f"Window {period_idx + 1}: no admissible parameter set on TRAIN "
                    f"(< {selection.min_trades_threshold} pooled trades, DG22) -- excluded"
                )
                continue
            strategy = strategy_class(selection.params)
            warmup = min(window.oos_start, config.warmup_bars)
            has_boundary_carry = self._panel_window_has_boundary_carry(
                period_idx, window, selection, strategy, warmup, symbols
            )
            window_has_carry.append(has_boundary_carry)
            score = self._score_panel_window(
                universe,
                strategy,
                backtester,
                window,
                warmup,
                symbols,
                weights,
                has_boundary_carry,
                config.enable_causality_check,
            )
            oos_bar_returns_cache[period_idx] = score.observed_bar_returns
            per_asset_bar_returns_cache[period_idx] = score.per_asset_bar_returns
            oos_decided_positions[period_idx] = score.oos_positions
            window_totals.append(float(np.sum(score.observed_bar_returns)))
            window_oos.append(
                PanelWindowOOSContribution(
                    period_idx=period_idx,
                    total_return=window_totals[-1],
                    n_bars=int(score.observed_bar_returns.size),
                    n_trades=score.oos_trade_count,
                )
            )
        return _PanelWindowScores(
            oos_bar_returns_cache=oos_bar_returns_cache,
            per_asset_bar_returns_cache=per_asset_bar_returns_cache,
            oos_decided_positions=oos_decided_positions,
            window_totals=window_totals,
            window_oos=window_oos,
            window_has_carry=window_has_carry,
        )

    @staticmethod
    def _panel_window_has_boundary_carry(
        period_idx: int,
        window: DateWindow,
        selection: PanelWindowSelection,
        strategy: Strategy,
        warmup: int,
        symbols: List[str],
    ) -> bool:
        """Whether every asset's artifact for this window carries its boundary decision."""
        # Block 2c (task 3.6/Judgment Day round 1): wire the previously
        # DEAD `PanelOOSWindowArtifact.has_boundary_carry` in as the
        # uniformity assertion it was built for. `warmup` is config-driven
        # (never per-asset in this build, task 3.3's deviation note), so
        # this always holds today; it is wired in as a real runtime guard
        # rather than left unreachable if that ever changes. Slice 3b
        # (task 3.33) also uses its RESULT to decide whether this window
        # gets the full boundary-carry port or Slice 3a's fallback.
        per_asset_artifacts = {
            symbol: OOSWindowArtifact(
                period=period_idx + 1,
                train_start=window.train_start,
                train_end=window.train_end,
                oos_start=window.oos_start,
                oos_end=window.oos_end,
                warmup_bars=warmup,
                best_params=selection.params,
                allow_long=strategy.ALLOW_LONG,
                allow_short=strategy.ALLOW_SHORT,
                observed_bar_returns=np.empty(0, dtype=np.float64),
            )
            for symbol in symbols
        }
        return PanelOOSWindowArtifact(window=window, per_asset=per_asset_artifacts).has_boundary_carry

    @staticmethod
    def _panel_bootstrap_range(
        config: WalkForwardLayerConfig, pooled_bar_returns: NDArray[np.float64]
    ) -> _PanelBootstrap:
        """Bootstrap CI over the pooled OOS stream, or the reason it was skipped."""
        bootstrap_ci_lower: Optional[float] = None
        bootstrap_ci_upper: Optional[float] = None
        bootstrap_status = BootstrapStatus.DISABLED
        if config.enable_bootstrap_test and len(pooled_bar_returns) < 20:
            bootstrap_status = BootstrapStatus.SKIPPED_TOO_SHORT
        elif config.enable_bootstrap_test and float(np.std(pooled_bar_returns)) < DEGENERATE_BOOTSTRAP_STD_TOLERANCE:
            # A flat pooled OOS stream (e.g. a strategy that trades in TRAIN and
            # stays flat OOS) has no sampling variance: the bootstrap range is
            # undefined and statsmodels refuses an effect size of 0. That is an
            # honest outcome, recorded in `bootstrap_status`, not an error.
            bootstrap_status = BootstrapStatus.SKIPPED_ZERO_VARIANCE
        elif config.enable_bootstrap_test:
            # Any failure here is a defect and propagates rather than yielding
            # `None` bounds indistinguishable from "bootstrap disabled".
            engine = BootstrapEngine(financial_mode=True, use_gpu=False, random_state=config.bootstrap_seed)
            bootstrap_result = engine.bootstrap_ttest(
                returns=pooled_bar_returns,
                null_mean=0.0,
                n_bootstrap=config.n_bootstrap,
                method="block",
                ci_method=config.bootstrap_ci_method,
                financial_mode=True,
            )
            bootstrap_ci_lower = float(bootstrap_result.confidence_interval[0])
            bootstrap_ci_upper = float(bootstrap_result.confidence_interval[1])
            bootstrap_status = BootstrapStatus.RAN
        return _PanelBootstrap(status=bootstrap_status, ci_lower=bootstrap_ci_lower, ci_upper=bootstrap_ci_upper)

    @staticmethod
    def _select_window_params(
        strategy_class: type,
        universe: MultiMarketOHLC,
        grid: PanelParameterGrid,
        windows: List[DateWindow],
        config: WalkForwardLayerConfig,
        weights: Optional[Dict[str, float]],
    ) -> Dict[int, PanelWindowSelection]:
        """θ̂_w for every window (design §5): the full grid evaluated on the
        window's TRAIN span alone, selected by the shared tie rule.

        FIXED windows are searched cold, one evaluator per TRAIN slice.
        INCREMENTAL windows reuse one positions resolve per asset (design §6)
        after the prefix audit; the scores are identical to the cold search.
        """
        if config.window_type == WindowType.INCREMENTAL and windows:
            evaluations = WalkForwardLayer._incremental_train_evaluations(
                strategy_class, universe, grid, windows, weights
            )
        else:
            evaluations = [
                WalkForwardLayer._train_evaluator(
                    strategy_class, universe, window.train_end, weights, window.train_start
                ).evaluate(grid)
                for window in windows
            ]
        return {
            period_idx: WalkForwardLayer._window_selection(period_idx, window, evaluation)
            for period_idx, (window, evaluation) in enumerate(zip(windows, evaluations))
        }

    @staticmethod
    def _train_evaluator(
        strategy_class: type,
        universe: MultiMarketOHLC,
        train_end: int,
        weights: Optional[Dict[str, float]],
        train_start: int = 0,
    ) -> PanelGridEvaluator:
        return PanelGridEvaluator(
            strategy_class=strategy_class,
            markets=universe.slice_by_index(train_start, train_end).markets,
            backtester=Backtester(commission_type="percentage"),
            weights=weights,
        )

    @staticmethod
    def _incremental_train_evaluations(
        strategy_class: type,
        universe: MultiMarketOHLC,
        grid: PanelParameterGrid,
        windows: List[DateWindow],
        weights: Optional[Dict[str, float]],
    ) -> List[PanelGridEvaluation]:
        """Prefix reuse (design §6): resolve every combo's positions ONCE per
        asset over `[0, last train_end)` -- never past the last TRAIN bar --
        then score each window on its `[0, train_end)` prefix.

        Reuse is exact only if positions on a prefix do not depend on later
        bars. That is audited, not assumed: the resolve truncated at the first
        window's boundary must equal a cold resolve on `[0, b)` for every
        asset and combo.

        Raises:
            PanelCausalityViolationError: if the audit finds a mismatch.
            ValueError: if a window does not start at bar 0.
        """
        if any(window.train_start != 0 for window in windows):
            raise ValueError("INCREMENTAL prefix reuse requires every TRAIN span to start at bar 0.")
        last_train_end = max(window.train_end for window in windows)
        full_positions = WalkForwardLayer._train_evaluator(
            strategy_class, universe, last_train_end, weights
        ).resolve_grid_positions(grid)

        boundary = windows[0].train_end
        cold_positions = WalkForwardLayer._train_evaluator(
            strategy_class, universe, boundary, weights
        ).resolve_grid_positions(grid)
        for symbol, full, cold in zip(universe.symbols, full_positions, cold_positions):
            if not np.array_equal(full.iloc[:boundary].to_numpy(), cold.to_numpy()):
                raise PanelCausalityViolationError(
                    f"Prefix-reuse audit failed for strategy '{strategy_class.__name__}' on {symbol!r}: "
                    f"positions on [0, {boundary}) change when later bars are present, so a window's "
                    "selection would read bars after its TRAIN span. Refusing both the reuse and the run."
                )

        return [
            WalkForwardLayer._train_evaluator(strategy_class, universe, window.train_end, weights).score_grid_positions(
                grid, [positions.iloc[: window.train_end] for positions in full_positions]
            )
            for window in windows
        ]

    @staticmethod
    def _window_selection(period_idx: int, window: DateWindow, evaluation: PanelGridEvaluation) -> PanelWindowSelection:
        best_index = evaluation.best_index()
        admitted = best_index is not None
        return PanelWindowSelection(
            period_idx=period_idx,
            train_start=window.train_start,
            train_end=window.train_end,
            admitted=admitted,
            params=evaluation.grid.combos[best_index] if admitted else None,
            grid_index=best_index,
            train_objective=float(evaluation.objective_values[best_index]) if admitted else None,
            n_admissible=evaluation.n_admissible,
            min_trades_threshold=evaluation.min_trades_threshold,
        )

    @staticmethod
    def _concentration_stats(
        per_asset_attribution: Dict[str, float],
    ) -> "tuple[Optional[float], Optional[float]]":
        """RATIFIED C: `1/HHI` effective-asset-count headline (design §6,
        option C2) plus the top-3 absolute-share companion (option C1),
        computed over each asset's ABSOLUTE contribution share so that a
        symmetric long/short mix of gains and losses cannot cancel out and
        understate concentration.

        Returns `(None, None)` when total attribution magnitude is <= 0
        (empty `per_asset_attribution`, or every asset's contribution nets to
        exactly zero) -- both statistics are undefined outside their
        documented `[1, len(symbols)]` / `[0, 1]` domains there, not `0.0`
        (Judgment Day round 1, Slice 3b fix round: `0.0` silently read as "one
        asset carries everything, at zero share", which is not what an
        undefined HHI means).
        """
        magnitudes = {symbol: abs(value) for symbol, value in per_asset_attribution.items()}
        total = sum(magnitudes.values())
        if total <= 0.0:
            return None, None
        shares = sorted((m / total for m in magnitudes.values()), reverse=True)
        hhi = sum(s * s for s in shares)
        effective_count = 1.0 / hhi if hhi > 0.0 else 0.0
        top3_share = sum(shares[:3])
        return effective_count, top3_share

    @staticmethod
    def _score_panel_window(
        universe: MultiMarketOHLC,
        strategy,
        backtester: Backtester,
        window: DateWindow,
        warmup: int,
        symbols: List[str],
        weights: Optional[Dict[str, float]],
        has_boundary_carry: bool,
        enable_causality_check: bool,
    ) -> PanelWindowScore:
        """Score one panel OOS window: real per-asset warm-up feeds indicator
        context, only `[oos_start, oos_end)` is scored (design §3). Portfolio
        bars are aggregated ACROSS ASSETS first via the single producer, never
        by summing per-asset totals then combining cross-sectionally (C2).

        Contract-A boundary-carry port (Slice 3b, task 3.33): when
        `has_boundary_carry` holds (mirrors `OOSWindowArtifact.has_boundary_carry`
        exactly -- warm-up available and a full extra decided-position bar
        exists before the window), the position DECIDED at the window's last
        training/warm-up bar (`oos_start - 1`) is fed into the backtest
        alongside the window's own positions, one bar earlier than usual, and
        the market slice is extended one bar earlier still (`oos_start - 2`)
        so `compute_log_returns()`'s own diff-anchor need is satisfied without
        eating any bar the window is supposed to score. Contract A's D1 shift
        then lands on the `oos_start - 1` slot (a real but PRE-OOS, always-
        sacrificial bar) instead of on the window's own `oos_start` bar --
        `oos_start` now holds the carried decision and scores a REAL return.
        Falls back to Slice 3a's diff-anchor-only containment (one prior bar,
        the window's own `oos_start` bar D1-forced flat and dropped) when a
        prior bar exists but a full carry does not -- warm-up disabled -- and
        to the un-extended, un-trimmed behavior at the true series origin,
        where no prior information exists to carry either way (mirrors the
        single-asset no-carry fallback). Both paths still drop exactly one
        leading, always-sacrificial bar from the pooled and every per-asset
        series before they are cached -- what differs is whether that
        sacrificial bar is the window's OWN `oos_start` (containment, a real
        bar lost) or a PRE-OOS bar that was never part of `[oos_start,
        oos_end)` to begin with (carry, nothing lost).

        Causality guard (VDG2, ports the single-asset B7 check): when
        `enable_causality_check` holds and a bar exists after `oos_end`, the
        warm slice is re-resolved one bar longer and each asset's positions
        over `[oos_start, oos_end)` must be unchanged, or
        `PanelCausalityViolationError` is raised. Cost: one extra universe
        resolve per window. Detects 1-bar lookahead only.
        """
        warm_universe = universe.slice_by_index(window.oos_start - warmup, window.oos_end)
        panel_positions_full = strategy.resolve_universe_positions(
            warm_universe, allow_long=strategy.ALLOW_LONG, allow_short=strategy.ALLOW_SHORT
        )
        if enable_causality_check and window.oos_end < len(universe.index):
            extended_positions = strategy.resolve_universe_positions(
                universe.slice_by_index(window.oos_start - warmup, window.oos_end + 1),
                allow_long=strategy.ALLOW_LONG,
                allow_short=strategy.ALLOW_SHORT,
            )
            for symbol in symbols:
                original = panel_positions_full[symbol].iloc[warmup:].to_numpy()
                extended = extended_positions[symbol].iloc[warmup : warmup + window.oos_size].to_numpy()
                if not np.array_equal(original, extended):
                    first_discrepant = int(np.argmax(original != extended))
                    raise PanelCausalityViolationError(
                        f"1-bar extension check failed for strategy '{type(strategy).__name__}' on {symbol!r} "
                        f"in the window starting at bar {window.oos_start}: positions change when bar "
                        f"{window.oos_end} is appended (first discrepant OOS bar: {first_discrepant}), so the "
                        "strategy reads future data."
                    )
        has_prior_bar = window.oos_start >= 1
        if has_boundary_carry:
            oos_positions_by_symbol = {s: panel_positions_full[s].iloc[warmup - 1 :] for s in symbols}
            market_slice_start = window.oos_start - 2
        else:
            oos_positions_by_symbol = {s: panel_positions_full[s].iloc[warmup:] for s in symbols}
            market_slice_start = window.oos_start - 1 if has_prior_bar else window.oos_start
        oos_markets = [m.slice_by_index(market_slice_start, window.oos_end) for m in universe.markets]

        panel_result = backtester.run_portfolio_backtest(
            PanelPositions(symbols=symbols, positions_by_symbol=oos_positions_by_symbol), oos_markets
        )
        all_bars = PortfolioReturnSeriesProducer.from_panel(
            panel_result.per_asset_backtesters, weights, ReturnSeriesKind.ALL_BARS
        )
        per_asset_returns = {
            symbol: panel_result.per_asset_backtesters[symbol].net_bar_returns(0) for symbol in symbols
        }
        decided_positions = {s: panel_positions_full[s].iloc[warmup:] for s in symbols}
        oos_trade_count = sum(int(panel_result.per_asset_backtesters[s].trade_counts()[0]) for s in symbols)
        if not has_prior_bar:
            return PanelWindowScore(all_bars.values, per_asset_returns, decided_positions, oos_trade_count)
        return PanelWindowScore(
            all_bars.values[1:],
            {symbol: arr[1:] for symbol, arr in per_asset_returns.items()},
            decided_positions,
            oos_trade_count,
        )

    def _execute_layer(
        self, context: LayerExecutionContext, config: WalkForwardLayerConfig = None, **layer_params
    ) -> WalkForwardResults:
        """
        Execute walk-forward testing.

        Args:
            context: Shared execution context
            config: Walk-forward configuration
            **layer_params: Additional layer parameters

        Returns:
            WalkForwardResults with complete walk-forward analysis
        """
        # Use provided config or create default
        if config is None:
            config = WalkForwardLayerConfig()

        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        # Dispatch lock (design §1): the panel branch runs ONLY when a
        # universe was declared. Single-asset call path below is untouched.
        if context.universe is not None:
            return self._execute_panel_layer(context, config)

        validation_logger.log_progress("Running walk-forward test with intelligent caching...")

        # Work with OOS portion of data only (respecting temporal separation)
        boundaries = context.data_boundaries
        oos_data_full = context.get_oos_data()
        n_data = len(oos_data_full.data)  # Use only OOS portion

        validation_logger.log_operation(
            "Walk-forward using OOS data segment",
            f"Using rows [{boundaries['oos_start']}:{boundaries['oos_end']}] ({n_data} rows, {n_data / boundaries['total_rows'] * 100:.1f}% of total)",
        )

        memory_cache = self._init_walk_forward_caches(context, config)
        oos_results, parameter_stability = self._run_walk_forward_periods(
            context, config, oos_data_full, memory_cache, n_data
        )

        # Mark caching as complete
        memory_cache["_base_walk_forward_complete"] = True

        oos_bar_returns_pooled = self._pool_oos_bar_returns(config, memory_cache)

        oos_performances = [r.oos_performance for r in oos_results]
        valid_performances = [x for x in oos_performances if np.isfinite(x)]
        summary_stats = self._summarize_performances(oos_performances, valid_performances)

        # DG7 (4b.3/4b.9): the one-sample t-test on the window performances and
        # the Levene early-vs-late variance test are DELETED, not disabled. They
        # were gates over non-IID windows — incremental folds share training
        # data and the OOS windows abut in calendar time — and Layer 4 then
        # tested the same OOS bars again, so the pipeline paid a multiplicity
        # cost for a level neither of them attained. What Layer 3 reports in
        # their place is the descriptive `ConsistencyPanel`, which has no
        # threshold in it at all.
        consistency_panel = ConsistencyPanel.from_window_performances(oos_performances, metric_name=config.metric.value)
        statistical_tests = WalkForwardStatisticalTests(
            trend_test=self._performance_trend_test(valid_performances, config.alpha),
            bootstrap_test=self._block_bootstrap_test(config, oos_bar_returns_pooled),
        )

        # Layer 3 is a descriptive panel, not a gate: there is no PASS and no
        # FAIL to report, and the orchestrator excludes the layer from the gate
        # accounting entirely (`FORMAL_GATE_LAYERS`).
        recommendation = L3_PANEL_STATUS

        validation_logger.log_progress(
            f"Walk-forward test complete: {len(oos_results)} periods, {len(valid_performances)} valid"
        )
        validation_logger.log_progress(f"Mean OOS performance: {summary_stats.mean_oos_performance:.4f}")
        validation_logger.log_progress(f"Consistency panel ({L3_PANEL_STATUS}, no verdict):")
        for line in consistency_panel.describe():
            validation_logger.log_progress(f"{line}")

        # Resolve causality_check_passed:
        # - None  when enable_causality_check=False (check never ran)
        # - True  when check ran on at least one period and none raised (all passed)
        #         or when all periods were at the last bar (silently skipped)
        # - False is never set here because a violation raises before we reach this point
        causality_check_passed: Optional[bool] = None
        if config.enable_causality_check:
            # True covers both: periods that were checked (and passed) and periods
            # silently skipped because oos_end == n_data.
            causality_check_passed = True

        result = WalkForwardResults(
            oos_results=oos_results,
            n_periods=len(oos_results),
            window_type=config.window_type.value,
            summary_stats=summary_stats,
            statistical_tests=statistical_tests,
            parameter_stability=parameter_stability,
            recommendation=recommendation,
            oos_bar_returns_pooled=oos_bar_returns_pooled,
            causality_check_passed=causality_check_passed,
            alpha=config.alpha,
            consistency_panel=consistency_panel,
        )

        self._attach_regime_breakdown(result, config, oos_data_full)
        self._attach_phase_report(context, config, result)
        return result

    @staticmethod
    def _init_walk_forward_caches(context: LayerExecutionContext, config: WalkForwardLayerConfig) -> Dict[str, Any]:
        """Initialize the in-context caches that downstream layers read."""
        memory_cache = context.get_memory_cache()
        memory_cache["_optimization_cache"] = {}
        memory_cache["_backtest_cache"] = {}
        memory_cache["_trade_returns_cache"] = {}
        memory_cache["_oos_trade_returns_cache"] = {}
        memory_cache["_accumulated_returns"] = []
        memory_cache["_signals_cache"] = {}
        # OOS bar-level log-return cache (P0_FOUNDATION: block-bootstrap + pooled permutation)
        if config.cache_oos_bar_returns:
            memory_cache["_oos_bar_returns_cache"] = {}
        return memory_cache

    def _run_walk_forward_periods(
        self,
        context: LayerExecutionContext,
        config: WalkForwardLayerConfig,
        oos_data_full: OHLCData,
        memory_cache: Dict[str, Any],
        n_data: int,
    ) -> Tuple[List[OOSPeriodResult], List[Dict[str, Any]]]:
        """Walk the OOS segment period by period; returns period results and chosen parameters."""
        oos_results: List[OOSPeriodResult] = []
        parameter_stability: List[Dict[str, Any]] = []
        current_pos = config.train_size  # Position within OOS data segment
        period_idx = 0

        while current_pos + config.min_oos_size <= n_data:
            # Define training window
            if config.window_type == WindowType.FIXED:
                train_start = current_pos - config.train_size
                train_end = current_pos
            else:  # INCREMENTAL
                train_start = 0
                train_end = current_pos

            # Define OOS window
            window = _PeriodWindow(
                train_start=train_start,
                train_end=train_end,
                oos_start=current_pos,
                oos_end=min(current_pos + config.step_size, n_data),
            )

            period_result = self._run_period(context, config, oos_data_full, memory_cache, n_data, period_idx, window)
            oos_results.append(period_result)
            parameter_stability.append(period_result.best_params)
            current_pos += config.step_size
            period_idx += 1

        return oos_results, parameter_stability

    def _run_period(
        self,
        context: LayerExecutionContext,
        config: WalkForwardLayerConfig,
        oos_data_full: OHLCData,
        memory_cache: Dict[str, Any],
        n_data: int,
        period_idx: int,
        window: _PeriodWindow,
    ) -> OOSPeriodResult:
        """Optimize on the training window, then score the OOS window with caching."""
        validation_logger.log_progress(
            f"Period {period_idx + 1}: Train [{window.train_start}:{window.train_end}], "
            f"OOS [{window.oos_start}:{window.oos_end}]"
        )

        # STEP 1: Optimize parameters on training data (CACHE THIS)
        train_ohlc = oos_data_full.slice_by_index(window.train_start, window.train_end)
        optimization_result = context.optimizer.optimize(train_ohlc)

        if optimization_result.error is not None:
            raise RuntimeError(f"Optimization failed at period {period_idx + 1}: {optimization_result.error}")

        best_params = optimization_result.best_params
        train_performance = optimization_result.best_metric_value

        # CACHE: Store optimization result
        memory_cache["_optimization_cache"][period_idx] = {
            "best_params": best_params,
            "best_metric_value": train_performance,
            "train_start": window.train_start,
            "train_end": window.train_end,
            "oos_start": window.oos_start,
            "oos_end": window.oos_end,
            "optimization_result": optimization_result,
        }

        # Degenerate training window: the per-window optimization found no parameter
        # set with a finite objective metric (best_signals is None — every candidate
        # produced zero tradeable signals or a non-finite metric). There is no strategy
        # to backtest. Mark the period not-validatable and continue, mirroring the OOS
        # min-trades graceful path below, instead of passing None into the backtester
        # (which crashes in _matrix_backtest_core: 'NoneType' has no attribute 'index').
        if optimization_result.best_signals is None:
            self._cache_degenerate_period(config, memory_cache, period_idx)
            return window.to_period_result(period_idx, best_params, np.nan, train_performance, False)

        # Resolve direction flags: config overrides take precedence over strategy attributes
        oos_strategy_for_flags = context.strategy_class(best_params)
        al = config.allow_long if config.allow_long is not None else oos_strategy_for_flags.ALLOW_LONG
        ash = config.allow_short if config.allow_short is not None else oos_strategy_for_flags.ALLOW_SHORT

        self._cache_train_backtest(context, memory_cache, period_idx, train_ohlc, optimization_result, al, ash)

        scored = self._resolve_oos_positions(
            context, config, oos_data_full, n_data, period_idx, window, best_params, al, ash
        )
        oos_performance, validatable = self._score_oos_window(
            context, config, memory_cache, period_idx, window, best_params, scored
        )
        return window.to_period_result(period_idx, best_params, oos_performance, train_performance, validatable)

    @staticmethod
    def _cache_degenerate_period(config: WalkForwardLayerConfig, memory_cache: Dict[str, Any], period_idx: int) -> None:
        """Warn and fill the trade/bar caches with empty entries for a degenerate training window."""
        warnings.warn(
            f"Training window for period {period_idx + 1} is degenerate "
            f"(no tradeable parameter set); marking period not validatable."
        )
        validation_logger.log_operation(
            f"Period {period_idx + 1} not validatable",
            "degenerate training window: optimizer returned no signals (best_signals is None)",
        )
        memory_cache["_trade_returns_cache"][period_idx] = []
        memory_cache["_oos_trade_returns_cache"][period_idx] = []
        if config.cache_oos_bar_returns:
            memory_cache["_oos_bar_returns_cache"][period_idx] = np.array([], dtype=np.float64)

    @staticmethod
    def _cache_train_backtest(
        context: LayerExecutionContext,
        memory_cache: Dict[str, Any],
        period_idx: int,
        train_ohlc: OHLCData,
        optimization_result: OptimizationResult,
        allow_long: bool,
        allow_short: bool,
    ) -> None:
        """STEP 2: run the train backtest and cache its trades, result and signals."""
        best_params = optimization_result.best_params
        train_signals = optimization_result.best_signals
        train_log_returns = train_ohlc.compute_log_returns()
        train_backtest_list = context.backtester_insample.run_backtest(
            train_signals, train_log_returns, allow_long=allow_long, allow_short=allow_short
        )
        train_backtest = train_backtest_list[0]
        train_detailed = context.backtester_insample.extract_trades([0])[0]

        validation_logger.log_progress(
            f"Period {period_idx + 1}: Train backtest extracted {train_detailed.num_trades} trades"
        )

        # CACHE: Store trade returns for position sizing
        if train_detailed.num_trades > 0:
            memory_cache["_trade_returns_cache"][period_idx] = list(train_detailed.trade_returns)
            memory_cache["_accumulated_returns"].extend(train_detailed.trade_returns)
        else:
            memory_cache["_trade_returns_cache"][period_idx] = []

        # Cache backtest result
        cache_key = (period_idx, "train", str(best_params))
        memory_cache["_backtest_cache"][cache_key] = train_backtest

        # Cache signals for reuse
        signals_key = (period_idx, "train", str(best_params))
        memory_cache["_signals_cache"][signals_key] = train_signals

    def _resolve_oos_positions(
        self,
        context: LayerExecutionContext,
        config: WalkForwardLayerConfig,
        oos_data_full: OHLCData,
        n_data: int,
        period_idx: int,
        window: _PeriodWindow,
        best_params: Dict[str, Any],
        allow_long: bool,
        allow_short: bool,
    ) -> _ScoredOOSInputs:
        """STEP 3: decide OOS positions with indicator warm-up and pick the scored window."""
        # Convert-then-slice: run resolve_positions over warm + OOS range, clip to OOS.
        # This feeds the strategy pre-OOS history so indicators are warm at oos_start
        # without any pre-OOS bar contributing to P&L (positions align with oos_log_returns).
        oos_start, oos_end = window.oos_start, window.oos_end
        warmup = min(oos_start, config.warmup_bars)
        warm_slice = oos_data_full.slice_by_index(oos_start - warmup, oos_end)
        oos_strat = context.strategy_class(best_params)
        warm_pos = oos_strat.resolve_positions(warm_slice.data, allow_long, allow_short)
        oos_pos = warm_pos.iloc[warmup:]
        assert len(oos_pos) == oos_end - oos_start, (
            f"Alignment guardrail failed: len(oos_pos)={len(oos_pos)}, expected {oos_end - oos_start}"
        )

        if config.enable_causality_check and oos_end < n_data:
            self._check_causality(
                context, oos_data_full, period_idx, window, best_params, allow_long, allow_short, warmup, oos_pos
            )

        return self._boundary_carry_inputs(oos_data_full, window, warmup, warm_pos, oos_pos)

    @staticmethod
    def _check_causality(
        context: LayerExecutionContext,
        oos_data_full: OHLCData,
        period_idx: int,
        window: _PeriodWindow,
        best_params: Dict[str, Any],
        allow_long: bool,
        allow_short: bool,
        warmup: int,
        oos_pos: pd.Series,
    ) -> None:
        # ---------------------------------------------------------------
        # CAUSALITY GUARDRAIL (B7_GUARDRAIL)
        # 1-bar extension check: if oos_end < n_data, extend the warm slice
        # by exactly one extra bar, re-run resolve_positions, and compare
        # the clipped [oos_start:oos_end] positions element-wise.
        # A mismatch means bar oos_end leaks into the OOS position array
        # — the strategy reads future data (1-bar lookahead).
        #
        # Complexity: O(2N) per OOS period (one extra resolve_positions call).
        # Silently skipped when oos_end == n_data (no +1 bar available).
        # Raises CausalityViolationError (RuntimeError) on mismatch.
        # ---------------------------------------------------------------
        oos_start, oos_end = window.oos_start, window.oos_end
        ext_slice = oos_data_full.slice_by_index(oos_start - warmup, oos_end + 1)
        ext_strat = context.strategy_class(best_params)
        ext_pos_full = ext_strat.resolve_positions(ext_slice.data, allow_long, allow_short)
        # Clip to the same OOS window (first `warmup` rows are pre-OOS warm-up)
        ext_oos_pos = ext_pos_full.iloc[warmup : warmup + (oos_end - oos_start)]
        # Compare element-wise using numpy (handles both Series and array)
        orig_vals = oos_pos.values
        ext_vals = ext_oos_pos.values
        if len(orig_vals) == len(ext_vals) and not np.array_equal(orig_vals, ext_vals):
            first_discrepant = int(np.argmax(orig_vals != ext_vals))
            raise CausalityViolationError(
                f"Causality violation detected in period {period_idx + 1}: "
                f"strategy '{context.strategy_class.__name__}' reads future data. "
                f"First discrepant bar index within OOS window: {first_discrepant}. "
                f"Positions differ when one extra bar is appended to the OOS slice, "
                f"indicating the strategy uses bar oos_end as lookahead."
            )

    @staticmethod
    def _boundary_carry_inputs(
        oos_data_full: OHLCData,
        window: _PeriodWindow,
        warmup: int,
        warm_pos: pd.Series,
        oos_pos: pd.Series,
    ) -> _ScoredOOSInputs:
        # ---------------------------------------------------------------
        # CONTRACT-A BOUNDARY CARRY (Judgment-Day CRITICAL fix, R#10/EC2)
        # D1 forces bar 0 of whatever array reaches the engine to be flat,
        # discarding the position decided at the last warm-up bar
        # (oos_start-1) — exactly the position Contract A says executes
        # starting bar oos_start. Compounded by compute_log_returns()
        # dropping the SLICE's own first bar, the un-fixed [oos_start,
        # oos_end) slice loses bar oos_start's position AND return
        # entirely before D1 even runs, and the entry transition shows up
        # one bar late. Fix (P4a mechanic): extend the scored window back
        # by exactly one decided-position bar (oos_start-1), run the
        # backtest over [oos_start-1, oos_end), then drop that one
        # leading (always-flat, unscored) bar from everything cached.
        # Falls back to the un-extended behavior when there isn't a full
        # extra bar of history available (true series origin, or warm-up
        # disabled) — that case legitimately has no prior information.
        # ---------------------------------------------------------------
        oos_start, oos_end = window.oos_start, window.oos_end
        carry_boundary = warmup >= 1 and (oos_start - warmup - 1) >= 0
        if carry_boundary:
            oos_pos_scored = warm_pos.iloc[warmup - 1 :]
            ext_ohlc = oos_data_full.slice_by_index(oos_start - warmup - 1, oos_end)
            ext_log_returns = ext_ohlc.compute_log_returns()
            oos_log_returns_scored = ext_log_returns.iloc[-len(oos_pos_scored) :]
            assert len(oos_pos_scored) == len(oos_log_returns_scored) == oos_end - oos_start + 1, (
                f"Boundary-carry alignment guardrail failed: positions={len(oos_pos_scored)}, "
                f"returns={len(oos_log_returns_scored)}, expected {oos_end - oos_start + 1}"
            )
        else:
            oos_pos_scored = oos_pos
            oos_ohlc = oos_data_full.slice_by_index(oos_start, oos_end)
            oos_log_returns_scored = oos_ohlc.compute_log_returns()
        return _ScoredOOSInputs(
            oos_pos=oos_pos,
            scored_positions=oos_pos_scored,
            scored_log_returns=oos_log_returns_scored,
            carry_boundary=carry_boundary,
        )

    @staticmethod
    def _score_oos_window(
        context: LayerExecutionContext,
        config: WalkForwardLayerConfig,
        memory_cache: Dict[str, Any],
        period_idx: int,
        window: _PeriodWindow,
        best_params: Dict[str, Any],
        scored: _ScoredOOSInputs,
    ) -> Tuple[float, bool]:
        """Backtest the OOS window, cache its artifacts; returns (oos_performance, validatable)."""
        oos_backtest = context.backtester_oos.run_backtest(
            scored.scored_positions, scored.scored_log_returns, signals_are_events=False
        )[0]
        oos_detailed = context.backtester_oos.extract_trades([0])[0]

        # Min-trades filter: mark period as not validatable if insufficient trades
        if oos_detailed.num_trades >= config.min_trades_per_oos_period:
            trade_returns = oos_detailed.trade_returns
            # F7-c: the OOS window's own bar span is the honest CAGR horizon --
            # never inferred from num_trades. Without it, ROMAD_CAR (a legal
            # config.metric here) reports rrr=NaN for every period, which
            # metrics.py maps to -inf (see calculate_romad_car_from_returns).
            oos_performance = calculate_performance_metrics(
                trade_returns,
                config.metric,
                "log",
                horizon_bars=window.oos_end - window.oos_start,
                periods_per_year=365,
            )
            validatable = True
        else:
            if oos_detailed.num_trades == 0:
                warnings.warn(f"No trades generated in OOS period {period_idx + 1}")
            validation_logger.log_operation(
                f"OOS period {period_idx + 1} not validatable",
                f"{oos_detailed.num_trades} trades < min {config.min_trades_per_oos_period}",
            )
            oos_performance = np.nan
            validatable = False

        # CACHE: Store OOS results
        cache_key = (period_idx, "oos", str(best_params))
        memory_cache["_backtest_cache"][cache_key] = oos_backtest

        # CACHE: Store OOS trade returns for wf_permutation and position_sizing layers.
        # Non-validatable periods store [] so downstream layers (4, 5) naturally skip them.
        if validatable and oos_detailed.num_trades > 0:
            memory_cache["_oos_trade_returns_cache"][period_idx] = list(oos_detailed.trade_returns)
        else:
            memory_cache["_oos_trade_returns_cache"][period_idx] = []

        # CACHE: Store OOS bar-by-bar strategy log returns (positions * log_returns, net
        # of costs, warm-up excluded) for block-bootstrap (B8) and pooled permutation (B2).
        # gated by WalkForwardLayerConfig.cache_oos_bar_returns (default True).
        # D2/C2: single producer — Backtester.net_bar_returns() reads the _matrix_cache
        # populated by the run_backtest() call above (already Contract-A shift-corrected,
        # D1). No hand-rolled recomputation of the position/return/cost formula here: a
        # second, independently maintained copy is a second place it can drift out of
        # sync with the engine.
        if config.cache_oos_bar_returns:
            full_bar_returns = context.backtester_oos.net_bar_returns(0)
            # Drop the unscored leading boundary bar (oos_start-1, always flat/zero by
            # construction — see CONTRACT-A BOUNDARY CARRY above) so the cached series
            # still covers exactly [oos_start, oos_end).
            bar_returns = full_bar_returns[1:] if scored.carry_boundary else full_bar_returns
            memory_cache["_oos_bar_returns_cache"][period_idx] = bar_returns

        signals_key = (period_idx, "oos", str(best_params))
        memory_cache["_signals_cache"][signals_key] = scored.oos_pos

        return oos_performance, validatable

    @staticmethod
    def _pool_oos_bar_returns(
        config: WalkForwardLayerConfig, memory_cache: Dict[str, Any]
    ) -> Optional[NDArray[np.float64]]:
        """Build the pooled OOS bar-return series (period-order concatenation) for B8/B2 downstream."""
        if config.cache_oos_bar_returns and "_oos_bar_returns_cache" in memory_cache:
            bar_cache = memory_cache["_oos_bar_returns_cache"]
            if bar_cache:
                return np.concatenate([bar_cache[k] for k in sorted(bar_cache.keys())])
        return None

    @staticmethod
    def _summarize_performances(
        oos_performances: List[float], valid_performances: List[float]
    ) -> WalkForwardSummaryStats:
        """Calculate summary statistics over the per-period OOS performances."""
        # Handle the degenerate case where the loop never ran (no periods at all)
        total_periods = len(oos_performances)
        if total_periods == 0:
            # Satisfy the total_periods > 0 invariant of WalkForwardSummaryStats
            return WalkForwardSummaryStats(
                mean_oos_performance=np.nan,
                std_oos_performance=np.nan,
                min_oos_performance=np.nan,
                max_oos_performance=np.nan,
                positive_periods=0,
                total_periods=1,
                valid_periods=0,
                nan_periods=1,
            )
        return WalkForwardSummaryStats(
            mean_oos_performance=float(np.mean(valid_performances)) if valid_performances else np.nan,
            std_oos_performance=float(np.std(valid_performances)) if len(valid_performances) > 1 else np.nan,
            min_oos_performance=float(np.min(valid_performances)) if valid_performances else np.nan,
            max_oos_performance=float(np.max(valid_performances)) if valid_performances else np.nan,
            positive_periods=sum(1 for x in valid_performances if x > 0),
            total_periods=total_periods,
            valid_periods=len(valid_performances),
            nan_periods=len(oos_performances) - len(valid_performances),
        )

    @staticmethod
    def _performance_trend_test(valid_performances: List[float], alpha: float) -> Optional[StatisticalTestResult]:
        """Spearman trend test of the valid window performances over time (needs more than 2 windows)."""
        if len(valid_performances) <= 2:
            return None
        periods = list(range(1, len(valid_performances) + 1))
        trend_test_result = stats.spearmanr(periods, valid_performances)
        return StatisticalTestResult(
            statistic=getattr(trend_test_result, "statistic", None) if trend_test_result else None,
            p_value=getattr(trend_test_result, "pvalue", None),
            is_significant=getattr(trend_test_result, "pvalue", 1.0) < alpha,
            interpretation=f"{'Positive' if trend_test_result and getattr(trend_test_result, 'statistic', 0) > 0 else 'Negative'} trend in performance over time"
            if trend_test_result and getattr(trend_test_result, "pvalue", 1.0) < alpha
            else "No significant trend",
        )

    @staticmethod
    def _block_bootstrap_test(
        config: WalkForwardLayerConfig, oos_bar_returns_pooled: Optional[NDArray[np.float64]]
    ) -> Optional[BootstrapConsistencyResult]:
        """Block-bootstrap consistency test on pooled OOS bar-by-bar log returns (B2_CAPA3_BOOTSTRAP)."""
        # Consumes BootstrapEngine.bootstrap_ttest with method='block' — no reimplementation.
        # stacklevel=3 keeps the warning attributed to the caller of _execute_layer.
        if not config.enable_bootstrap_test:
            return None
        if oos_bar_returns_pooled is None or len(oos_bar_returns_pooled) < 20:
            n_bars_available = len(oos_bar_returns_pooled) if oos_bar_returns_pooled is not None else 0
            warnings.warn(
                f"Block-bootstrap consistency test skipped: pooled OOS bar series has "
                f"{n_bars_available} bars (minimum 20 required). "
                "Increase step_size or OOS data size to enable the bootstrap test.",
                UserWarning,
                stacklevel=3,
            )
            return None
        try:
            engine = BootstrapEngine(
                financial_mode=True,
                use_gpu=False,
                random_state=config.bootstrap_seed,
            )
            bootstrap_result = engine.bootstrap_ttest(
                returns=oos_bar_returns_pooled,
                null_mean=0.0,
                n_bootstrap=config.n_bootstrap,
                method="block",
                ci_method=config.bootstrap_ci_method,
                financial_mode=True,
            )
            n_bars = len(oos_bar_returns_pooled)
            ci_lower = float(bootstrap_result.confidence_interval[0])
            ci_upper = float(bootstrap_result.confidence_interval[1])
            is_significant = (bootstrap_result.p_value < config.alpha) and (ci_lower > 0.0)
            if is_significant:
                interp = (
                    f"Block-bootstrap p={bootstrap_result.p_value:.4f} < alpha={config.alpha} "
                    f"and CI_lower={ci_lower:.6f} > 0: OOS returns are significantly positive."
                )
            else:
                interp = (
                    f"Block-bootstrap p={bootstrap_result.p_value:.4f}: insufficient evidence "
                    f"of positive OOS profitability (CI=[{ci_lower:.6f}, {ci_upper:.6f}])."
                )
            bootstrap_test = BootstrapConsistencyResult(
                statistic=float(bootstrap_result.statistic),
                p_value=float(bootstrap_result.p_value),
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                method_used=bootstrap_result.method_used,
                n_bars=n_bars,
                is_significant=is_significant,
                interpretation=interp,
            )
            validation_logger.log_operation(
                "Block-bootstrap consistency test complete",
                f"n_bars={n_bars}, p={bootstrap_result.p_value:.4f}, "
                f"CI=[{ci_lower:.6f}, {ci_upper:.6f}], significant={is_significant}",
            )
            return bootstrap_test
        except (ValueError, np.linalg.LinAlgError) as exc:
            # Intended: the bootstrap test is a descriptive add-on (Layer 3 decides nothing);
            # a degenerate sample is surfaced as a warning and the test is left out.
            warnings.warn(
                f"Block-bootstrap consistency test failed (non-fatal): {exc}",
                UserWarning,
                stacklevel=3,
            )
            return None

    @staticmethod
    def _attach_regime_breakdown(
        result: WalkForwardResults, config: WalkForwardLayerConfig, oos_data_full: OHLCData
    ) -> None:
        """Regime breakdown (opt-in, default off)."""
        # Import inside the conditional to avoid the hmmlearn dependency when the flag
        # is False (pinned by test_regime_breakdown).
        if config.enable_regime_breakdown and result.oos_results:
            try:
                from src.analysis.regime_detection import RegimeDetector

                detector = RegimeDetector()
                regime_analysis = detector.detect_regimes(oos_data_full)
                result.regime_breakdown = _compute_regime_breakdown(result.oos_results, regime_analysis, config)
                validation_logger.log_operation(
                    "Regime breakdown computed",
                    f"{len(result.regime_breakdown.regime_performances)} regimes detected",
                )
            except (ValueError, np.linalg.LinAlgError) as e:
                # Intended: the regime breakdown is descriptive; an HMM that cannot be fit on
                # this OOS sample (degenerate or too short) leaves it out, logged.
                validation_logger.log_operation(f"Regime breakdown failed (non-fatal): {e}")

    def _attach_phase_report(
        self, context: LayerExecutionContext, config: WalkForwardLayerConfig, result: WalkForwardResults
    ) -> None:
        """Generate the detailed Phase 3 report if enabled and an output directory is available."""
        if context.enable_phase_reports and context.output_dir:
            validation_logger.log_operation("Generating Phase 3 report...")
            try:
                report_path = self._generate_phase_report(context, result, config)
                if report_path:
                    validation_logger.log_operation(f"Phase 3 report generated: {report_path}")
                    result.detailed_report_path = str(report_path)
                else:
                    validation_logger.log_operation("Phase 3 report generation returned None")
            except REPORT_RENDER_ERRORS as e:
                # Intended: a failed HTML render must not discard the finished layer result.
                validation_logger.log_operation(f"Phase 3 report generation failed with error: {e}")
                traceback.print_exc()

    def _generate_phase_report(
        self,
        context: LayerExecutionContext,
        wf_results: WalkForwardResults,
        config: WalkForwardLayerConfig,
    ) -> Optional[Path]:
        """
        Generate detailed Phase 3 walk-forward report.

        Args:
            context: Execution context with strategy info and output directory
            wf_results: Walk-forward results to render
            config: Layer config whose allow_long/allow_short overrides take precedence
                    over strategy class flags (mirrors the resolution in the loop).

        Returns:
            Path to generated report or None if failed
        """
        try:
            from src.visualization.generators.phase_generators.walk_forward_report_generator import (
                WalkForwardReportGenerator,
            )

            report_generator = WalkForwardReportGenerator()

            # Obtain direction flags and signal legend from the strategy class.
            # Use best params from the last walk-forward period, or {} if no periods ran.
            _last_params = wf_results.parameter_stability[-1] if wf_results.parameter_stability else {}
            _strat_instance = context.strategy_class(_last_params)
            # Resolve allow_long / allow_short the same way the loop does so the report
            # reflects config overrides, not just the class-level defaults.
            resolved_allow_long = (
                config.allow_long if config.allow_long is not None else context.strategy_class.ALLOW_LONG
            )
            resolved_allow_short = (
                config.allow_short if config.allow_short is not None else context.strategy_class.ALLOW_SHORT
            )
            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": (
                    f"Phase 3 walk-forward testing ({wf_results.n_periods} periods, {wf_results.window_type} window)"
                ),
                "parameters": _last_params,
                "signal_legend": _strat_instance.signal_legend(),
                "allow_long": resolved_allow_long,
                "allow_short": resolved_allow_short,
            }

            strategy_safe_name = strategy_info["name"].replace(" ", "_").lower()
            if context.output_dir is None:
                raise ValueError("Output directory is not set")
            report_path = context.output_dir / f"{strategy_safe_name}_phase3_walk_forward.html"

            generated_path = report_generator.generate_phase_report(
                phase_results=wf_results,
                output_path=report_path,
                strategy_info=strategy_info,
                title=f"{strategy_info['name']} - Phase 3: Walk-Forward Testing",
            )

            validation_logger.log_operation(f"Generated Phase 3 report: {generated_path.name}")
            return generated_path

        except REPORT_RENDER_ERRORS as e:
            # Intended: a failed HTML render must not discard the finished layer result.
            validation_logger.log_operation(f"Failed to generate Phase 3 report: {str(e)}")
            traceback.print_exc()
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        return 30.0  # Walk-forward typically takes ~30 seconds
