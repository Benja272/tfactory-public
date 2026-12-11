"""
Layer 5: Position Sizing Validation

This layer performs position sizing validation using cached trade returns for massive speedup.
Extracted from TesterCore.run_position_sizing_validation() lines 1318-1621.
"""

import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.metrics import calculate_performance_metrics, compute_hpr, log_drawdown_path, max_drawdown
from src.core.portfolio_return_series import PortfolioReturnSeriesProducer
from src.core.position_sizing import (
    MAX_DD_QUANTILE_LEVEL,
    find_optimal_f,
    quantile_order_statistic_ci,
    vince_drawdown_risk,
)
from src.core.result_types.backtest_results import PanelPositions
from src.core.result_types.tester_results import (
    OptimalFStatistics,
    PathRiskDiagnostic,
    PerformanceStatistics,
    PositionSizingResults,
    PositionSizingSummary,
    SizingBenefitStatistics,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from src.core.return_series import ReturnSeriesKind, ReturnSeriesProducer
from src.core.validation.base.config_classes import PositionSizingLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.base.layer_base import BaseValidationLayer
from src.core.validation.layers.walk_forward_layer import pooled_panel_oos_bar_returns
from src.core.validation.panel_windows import TRANSITION_BAR_EXCLUSION_REASON
from src.logger_instance import validation_logger
from src.preprocessing import MetricType, MultiMarketOHLC
from src.simulation.autocorr_detection import AutocorrelationDetector

# 11.17: the path-risk diagnostic now carries P6's car_ci_lower/upper and
# max_dd_ci_lower/upper CI fields (previously discarded), so a persistently
# cached PositionSizingResults from before this fix would silently report no
# CI forever. The underlying vince_drawdown_risk computation is unchanged —
# only what this layer copies out of it — so this is a NEW token guarding
# PathRiskDiagnostic's field set, not a bump of position_sizing_sampling.
register_algo_token("path_risk_diagnostic_fields", "v1")

# A sizing benefit counts as an improvement only above this fraction of max(|sized|, |unsized|);
# inside the band it is "no change". Sizing a scale-invariant metric (Sharpe) leaves sized and
# unsized equal up to rounding (~1e-16 relative), and that noise must not PASS Layer 5.
SIZING_BENEFIT_RTOL = 1e-9


def is_sizing_improvement(benefit: float, sized: float, unsized: float) -> bool:
    """True when ``benefit`` exceeds SIZING_BENEFIT_RTOL * max(|sized|, |unsized|)."""
    return bool(benefit > SIZING_BENEFIT_RTOL * max(abs(sized), abs(unsized)))


PANEL_CI_LEVEL = 0.95
"""Judgment Day round 1, Block 3.1: mirrors `vince_drawdown_risk`'s own
`confidence` default (`position_sizing.py`'s `_resolve_levels`), which is what
the single-asset Layer 5 call implicitly gets for `ci_level` since it passes
`quantile_level` explicitly but never `ci_level`. The panel path has no
`vince_drawdown_risk` call to inherit that default from, so it is named here
instead of silently reusing `config.car_confidence` for both roles."""


@dataclass(frozen=True)
class PortfolioPositionSizingResult:
    """Panel Layer 5 result (PV6, RATIFIED B3+B2-floor): resamples DATE
    COHORTS of the PORTFOLIO stream, never individual trades, so a
    synchronized drawdown across assets in one window stays together. Reuses
    the existing `PathRiskDiagnostic` contract (CI fields included) at the
    portfolio-stream level.
    """

    diagnostic: Optional[PathRiskDiagnostic]
    """`None` when the diagnostic could not or should not be computed --
    `config.compute_path_risk_diagnostic=False`, an empty pooled stream, or a
    `cohort_width` that would make the block-bootstrap degenerate (see
    `diagnostic_refusal_reason`, Judgment Day round 1, Block 3.2-3.4)."""
    politis_white_length: int
    """Block length on the portfolio IN_MARKET_BARS stream -- one of the two
    cohort-width inputs, recorded per the ratified decision."""
    p90_holding_period_days: float
    """The other cohort-width input: p90 of pooled per-asset trade durations."""
    cohort_width: int
    """`max(politis_white_length, round(p90_holding_period_days))` (B3+B2-floor)."""
    diagnostic_refusal_reason: Optional[str] = None
    """Set exactly when `diagnostic` is `None`."""
    transition_bar_excluded: bool = True
    """Slice 3b (task 3.33): `pooled_bar_returns` is read from Layer 3's
    cache, so this mirrors whatever Layer 3 declared for the run -- `False`
    when the Contract-A boundary carry recovered every window's own
    transition bar, `True` if at least one window fell back to Slice 3a's
    containment. See `transition_bar_exclusion_reason`."""
    transition_bar_exclusion_reason: str = TRANSITION_BAR_EXCLUSION_REASON


@dataclass(frozen=True)
class _PeriodSizing:
    """Outcome of the optimal-f search for one walk-forward period."""

    optimal_f: float
    success: bool
    error: Optional[str]


@dataclass(frozen=True)
class _PeriodsOutcome:
    """Per-period rows plus the bar span the evaluated periods' train windows cover."""

    enhanced_oos_results: List[Dict]
    position_sizing_evolution: List[Dict]
    min_train_start: Optional[int]
    max_train_end: Optional[int]


def _block_bootstrap_paths(
    returns: np.ndarray, block_size: int, n_simulations: int, rng: np.random.Generator
) -> np.ndarray:
    """Moving-block resampling of a bar-return stream, block-at-a-time.

    Sampling whole CONSECUTIVE blocks (never individual bars) keeps every
    cohort's concurrent cross-asset exposure intact in each simulated path
    (PV6: "never shuffling individual trades independently").
    """
    n = len(returns)
    block_size = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / block_size))
    paths = np.empty((n_simulations, n), dtype=np.float64)
    for i in range(n_simulations):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        path = np.concatenate([returns[s : s + block_size] for s in starts])[:n]
        paths[i] = path
    return paths


def _max_drawdown_and_tuw(log_returns: np.ndarray) -> "tuple[float, int]":
    """Max drawdown and time-under-water (bars) for one log-return path.

    Convention (deliberately different from ``metrics.max_drawdown``; the owner keeps
    them separate): reference point is the FIRST OBSERVED BAR (``log_drawdown_path``
    as-is, so a first-bar loss is NOT a drawdown), returned as a SIMPLE fraction
    ``1 - exp(-max_log_dd)``. ``[-0.1, 0.05, 0.02]`` -> (0.0, 0);
    ``[0.1, -0.05, 0.02]`` -> (0.0488, 2). Time-under-water counts bars with a log
    drawdown above 1e-12.

    Only caller: the panel Layer 5 path, for both the bootstrap paths and the realized
    pooled stream, so the realized-vs-simulated percentile is internally consistent.
    """
    drawdown = log_drawdown_path(log_returns)
    max_dd = float(1.0 - np.exp(-np.max(drawdown))) if len(drawdown) else 0.0
    tuw = int(np.sum(drawdown > 1e-12))
    return max_dd, tuw


class PositionSizingLayer(BaseValidationLayer):
    """
    Layer 5: Position Sizing Validation

    This layer performs position sizing validation using cached trade returns for massive speedup.
    Achieves ~30% performance improvement by:
    1. Using cached trade returns from walk-forward test
    2. Using cached optimization results
    3. Avoiding redundant backtesting computations
    """

    def __init__(self):
        super().__init__("Layer 5: Position Sizing Validation", "layer_5_position_sizing")

    def _execute_panel_layer(self, context: LayerExecutionContext, config: PositionSizingLayerConfig):
        """Panel Layer 5 (design §3, PV6): date-cohort/time-block resampling
        of the PORTFOLIO stream. One continuous portfolio backtest over the
        full OOS range, on the positions Layer 3 DECIDED per window under
        each window's own θ̂_w (`_panel_oos_decided_positions`, concatenated
        in window order; a non-admitted window is a flat segment), so
        IN_MARKET_BARS and per-asset trade durations are available for the
        B3+B2-floor cohort width. The bootstrap stream is Layer 3's pooled
        cache. Layer 1 is never read.
        """
        universe = context.universe
        MultiMarketOHLC.require_aligned_universe(universe.markets)
        memory_cache = context.get_memory_cache()
        if not memory_cache.get("_panel_base_walk_forward_complete", False):
            raise RuntimeError("Layer 5 panel requires Layer 3 panel results. Run Layer 3 (panel) first.")

        windows = memory_cache["_panel_windows"]
        symbols: List[str] = memory_cache["_panel_symbols"]
        weights: Optional[Dict[str, float]] = memory_cache["_panel_weights"]
        selections = memory_cache["_panel_window_selections"]
        decided_positions = memory_cache["_panel_oos_decided_positions"]
        observed_cache = memory_cache["_panel_oos_bar_returns_cache"]

        pooled_bar_returns = pooled_panel_oos_bar_returns(observed_cache)

        oos_start = windows[0].oos_start
        oos_end = windows[-1].oos_end
        oos_index = universe.index[oos_start:oos_end]
        oos_positions = {}
        for symbol in symbols:
            segments = [
                decided_positions[period_idx][symbol]
                if selections[period_idx].admitted
                else pd.Series(0, index=universe.index[window.oos_start : window.oos_end], dtype=int)
                for period_idx, window in enumerate(windows)
            ]
            oos_positions[symbol] = pd.concat(segments)
            if not oos_positions[symbol].index.equals(oos_index):
                raise RuntimeError(
                    f"Panel Layer 5: the per-window decided positions for {symbol!r} do not tile "
                    f"[{oos_start}, {oos_end}) contiguously in window order."
                )
        oos_markets = [m.slice_by_index(oos_start, oos_end) for m in universe.markets]
        backtester = Backtester(commission_type="percentage")
        full_result = backtester.run_portfolio_backtest(
            PanelPositions(symbols=symbols, positions_by_symbol=oos_positions), oos_markets
        )

        in_market = PortfolioReturnSeriesProducer.from_panel(
            full_result.per_asset_backtesters, weights, ReturnSeriesKind.IN_MARKET_BARS
        )
        politis_white_length = (
            AutocorrelationDetector.optimal_block_length(in_market.values) if in_market.values.size else 1
        )

        durations: List[int] = []
        for symbol in symbols:
            trades = full_result.per_asset_backtesters[symbol].extract_trades([0])[0].trades
            durations.extend(t.duration_days for t in trades)
        p90_holding = float(np.percentile(durations, 90)) if durations else 0.0
        # RATIFIED B3+B2-floor: Politis-White measures dependence, not
        # concurrency -- the p90 holding period is the FLOOR that keeps a
        # cohort at least as wide as a typical held trade.
        cohort_width = max(int(politis_white_length), int(round(p90_holding)))

        rng = np.random.default_rng(context.random_state)
        diagnostic, diagnostic_refusal_reason = self._panel_path_risk_diagnostic(
            pooled_bar_returns, cohort_width, config, rng
        )

        validation_logger.log_progress(
            f"Portfolio panel position sizing: cohort_width={cohort_width} "
            f"(politis_white={politis_white_length}, p90_holding={p90_holding:.1f}d)"
        )
        return PortfolioPositionSizingResult(
            diagnostic=diagnostic,
            politis_white_length=int(politis_white_length),
            p90_holding_period_days=p90_holding,
            cohort_width=cohort_width,
            diagnostic_refusal_reason=diagnostic_refusal_reason,
            transition_bar_excluded=memory_cache.get("_panel_transition_bar_excluded", True),
            transition_bar_exclusion_reason=memory_cache.get(
                "_panel_transition_bar_exclusion_reason", TRANSITION_BAR_EXCLUSION_REASON
            ),
        )

    @staticmethod
    def _panel_path_risk_diagnostic(
        pooled_bar_returns: np.ndarray, cohort_width: int, config: PositionSizingLayerConfig, rng: np.random.Generator
    ) -> Tuple[Optional[PathRiskDiagnostic], Optional[str]]:
        """Bootstrap the pooled portfolio stream into a path-risk diagnostic, or return a refusal reason."""
        n_simulations = 1000

        diagnostic: Optional[PathRiskDiagnostic] = None
        diagnostic_refusal_reason: Optional[str] = None

        if not config.compute_path_risk_diagnostic:
            # Block 3.4: the single-asset path gates its own diagnostic on
            # this same flag (position_sizing_layer.py:547) -- the panel path
            # ignored it entirely before this fix.
            diagnostic_refusal_reason = "compute_path_risk_diagnostic=False -- diagnostic not computed"
            validation_logger.log_progress(f"Portfolio panel position sizing: {diagnostic_refusal_reason}")
        elif not pooled_bar_returns.size:
            # Block 3.2 (Judgment Day round 2, fix 1): an empty pooled stream
            # cannot be bootstrapped at all -- there is nothing to resample a
            # distribution from, so this branch refuses like its flag-off
            # (:197-202) and degenerate-cohort (below) siblings: `diagnostic`
            # stays None with a refusal reason, never a fabricated
            # `PathRiskDiagnostic` built from placeholder point estimates.
            diagnostic_refusal_reason = "no pooled OOS bar returns available -- nothing to bootstrap"
            validation_logger.log_progress(f"Portfolio panel position sizing: {diagnostic_refusal_reason}")
        elif cohort_width >= pooled_bar_returns.size:
            # Block 3.3: `_block_bootstrap_paths` clamps `block_size` to the
            # stream length, leaving exactly ONE valid starting position --
            # every simulated path would then be IDENTICAL to the observed
            # stream (zero variance), which is not a real resampling
            # distribution to report a CI from.
            diagnostic_refusal_reason = (
                f"cohort_width={cohort_width} >= pooled stream length={pooled_bar_returns.size}: the "
                "moving-block bootstrap would have exactly one valid starting position, producing "
                "IDENTICAL zero-variance paths (a fabricated zero-width CI) rather than a real "
                "resampling distribution"
            )
            validation_logger.log_progress(f"Portfolio panel position sizing: refused -- {diagnostic_refusal_reason}")
        else:
            paths = _block_bootstrap_paths(pooled_bar_returns, cohort_width, n_simulations, rng)
            max_dds = np.empty(n_simulations, dtype=np.float64)
            tuws = np.empty(n_simulations, dtype=np.int64)
            for i in range(n_simulations):
                max_dds[i], tuws[i] = _max_drawdown_and_tuw(paths[i])
            # Panel convention: first observed bar as reference (a first-bar loss is not a
            # drawdown). The single-asset path uses max_drawdown (starting equity) instead.
            realized_max_dd, _ = _max_drawdown_and_tuw(pooled_bar_returns)
            path_risk_percentile = float(np.mean(max_dds <= realized_max_dd))
            # Block 3.1: car and max_dd are DIFFERENT quantile levels of the
            # SAME simulated max-dd distribution (mirrors the single-asset
            # mapping at position_sizing.py:951-952) -- each gets its own
            # `quantile_order_statistic_ci`, never one CI copied onto both
            # semantically distinct fields.
            car_95 = float(np.percentile(max_dds, config.car_confidence * 100))
            car_ci_lower, car_ci_upper = quantile_order_statistic_ci(max_dds, config.car_confidence, PANEL_CI_LEVEL)
            max_dd_ci_lower, max_dd_ci_upper = quantile_order_statistic_ci(
                max_dds, MAX_DD_QUANTILE_LEVEL, PANEL_CI_LEVEL
            )
            tuw_p50 = float(np.percentile(tuws, 50))
            tuw_p95 = float(np.percentile(tuws, 95))
            tuw_max = float(np.max(tuws))

            diagnostic = PathRiskDiagnostic(
                path_risk_percentile=path_risk_percentile,
                realized_max_dd=realized_max_dd,
                car_95=car_95,
                tuw_p50=tuw_p50,
                tuw_p95=tuw_p95,
                tuw_max=tuw_max,
                n_simulations=n_simulations,
                car_ci_lower=car_ci_lower,
                car_ci_upper=car_ci_upper,
                max_dd_ci_lower=max_dd_ci_lower,
                max_dd_ci_upper=max_dd_ci_upper,
            )
        return diagnostic, diagnostic_refusal_reason

    def _execute_layer(
        self, context: LayerExecutionContext, config: Optional[PositionSizingLayerConfig] = None, **layer_params
    ) -> PositionSizingResults:
        """
        Execute position sizing validation with cached trade returns.

        Args:
            context: Shared execution context
            config: Position sizing configuration
            **layer_params: Additional layer parameters

        Returns:
            PositionSizingResults with comprehensive position sizing analysis
        """
        # Use provided config or create default
        if config is None:
            config = PositionSizingLayerConfig()

        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        # Dispatch lock (design §1): panel branch runs ONLY when a universe
        # was declared. Single-asset call path below is untouched.
        if context.universe is not None:
            return self._execute_panel_layer(context, config)

        validation_logger.log_progress("Running position sizing validation with cached trade returns...")

        # Ensure base walk-forward has been run to populate caches
        memory_cache = context.get_memory_cache()
        if not memory_cache.get("_base_walk_forward_complete", False):
            raise RuntimeError("Layer 5 requires Layer 3 results. Run Layer 3 (walk-forward) first.")

        validation_logger.log_progress("Using cached walk-forward results...")

        # Get cached data
        optimization_cache = memory_cache.get("_optimization_cache", {})
        trade_returns_cache = memory_cache.get("_trade_returns_cache", {})
        oos_trade_returns_cache = memory_cache.get("_oos_trade_returns_cache", {})
        accumulated_returns = memory_cache.get("_accumulated_returns", [])

        # Create minimal base results from cache
        base_wf_results = WalkForwardResults(
            oos_results=[],
            n_periods=len(optimization_cache),
            window_type="incremental",  # Default value
            summary_stats=WalkForwardSummaryStats(),
            statistical_tests=WalkForwardStatisticalTests(),
            parameter_stability=[],
            recommendation="",
        )

        outcome = self._evaluate_all_periods(
            context, optimization_cache, trade_returns_cache, oos_trade_returns_cache, len(accumulated_returns), config
        )
        enhanced_oos_results = outcome.enhanced_oos_results
        position_sizing_evolution = outcome.position_sizing_evolution

        # Calculate position sizing summary statistics
        validation_logger.log_progress("Calculating position sizing summary statistics...")
        position_sizing_summary_dict = self._summarize_periods(enhanced_oos_results, position_sizing_evolution)
        periods_with_sizing = position_sizing_summary_dict["periods_with_sizing"]

        # Determine overall recommendation
        mean_benefit = position_sizing_summary_dict["sizing_benefits"]["mean"]
        recommendation, recommendation_reason = self._recommend(
            mean_benefit,
            position_sizing_summary_dict["improvement_rate"],
            max(
                abs(position_sizing_summary_dict["sized_performance"]["mean"]),
                abs(position_sizing_summary_dict["unsized_performance"]["mean"]),
            ),
        )

        validation_logger.log_progress(f"Position sizing validation complete: {recommendation}")
        validation_logger.log_progress(f"Periods with sizing: {periods_with_sizing}/{len(enhanced_oos_results)}")
        validation_logger.log_progress(f"Mean benefit: {mean_benefit:.4f}")
        validation_logger.log_progress(f"Total accumulated trades: {len(accumulated_returns)}")

        path_risk_diagnostic = self._compute_accumulated_path_risk(
            config, accumulated_returns, outcome.min_train_start, outcome.max_train_end
        )

        position_sizing_summary = self._to_typed_summary(position_sizing_summary_dict)

        result = PositionSizingResults(
            strategy_class=context.strategy_class.__name__,
            optimizer_id=getattr(context.optimizer, "get_id", lambda: "unknown")(),
            window_type="incremental",  # Default value
            min_trades_for_sizing=config.min_trades_for_sizing,
            position_sizing_config={
                "n_clusters": config.n_clusters,
                "max_dd_threshold": config.max_dd_threshold,
                "use_car": config.use_car,
                "car_confidence": config.car_confidence,
                "ruin_threshold": config.ruin_threshold,
                "f_bounds": config.f_bounds,
            },
            base_walk_forward_results=base_wf_results,
            oos_results=enhanced_oos_results,
            position_sizing_evolution=position_sizing_evolution,
            position_sizing_summary=position_sizing_summary,
            total_accumulated_trades=len(accumulated_returns),
            final_optimal_f=position_sizing_summary_dict["optimal_f_statistics"]["final_f"],
            recommendation=recommendation,
            recommendation_reason=recommendation_reason,
            path_risk_diagnostic=path_risk_diagnostic,
        )

        self._attach_phase_report(context, result)

        return result

    @staticmethod
    def _recommend(mean_benefit: float, improvement_rate: float, benefit_scale: float) -> Tuple[str, str]:
        """PASS/FAIL verdict from the mean sizing benefit and improvement rate.

        ``benefit_scale`` is max(|mean sized|, |mean unsized|): a mean benefit within
        SIZING_BENEFIT_RTOL of it is no change, not a positive benefit.
        """
        if (
            np.isfinite(mean_benefit)
            and is_sizing_improvement(mean_benefit, benefit_scale, 0.0)
            and improvement_rate > 0.5
        ):
            return (
                "PASS",
                f"Positive mean benefit ({mean_benefit:.4f}) with {improvement_rate:.1%} improvement rate",
            )
        return (
            "FAIL",
            f"Poor sizing performance: mean benefit={mean_benefit:.4f}, improvement rate={improvement_rate:.1%}",
        )

    @staticmethod
    def _to_typed_summary(position_sizing_summary_dict: Dict) -> PositionSizingSummary:
        """Create PositionSizingSummary with typed nested objects (not raw dicts)."""
        summary_fields = dict(position_sizing_summary_dict)
        summary_fields["unsized_performance"] = PerformanceStatistics(
            **position_sizing_summary_dict["unsized_performance"]
        )
        summary_fields["sized_performance"] = PerformanceStatistics(**position_sizing_summary_dict["sized_performance"])
        summary_fields["sizing_benefits"] = SizingBenefitStatistics(**position_sizing_summary_dict["sizing_benefits"])
        summary_fields["optimal_f_statistics"] = OptimalFStatistics(
            **position_sizing_summary_dict["optimal_f_statistics"]
        )
        return PositionSizingSummary(**summary_fields)

    def _attach_phase_report(self, context: LayerExecutionContext, result: PositionSizingResults) -> None:
        """Generate the Phase 5 detailed report if enabled and an output directory is available."""
        if context.enable_phase_reports and context.output_dir:
            validation_logger.log_operation("Generating Phase 5 report...")
            try:
                report_path = self._generate_phase_report(context, result)
                if report_path:
                    validation_logger.log_operation(f"Phase 5 report generated: {report_path}")
                    result.detailed_report_path = str(report_path)
                else:
                    validation_logger.log_operation("Phase 5 report generation returned None")
            except Exception as e:
                validation_logger.log_operation(f"Phase 5 report generation failed with error: {e}")
                traceback.print_exc()

    def _evaluate_all_periods(
        self,
        context: LayerExecutionContext,
        optimization_cache: Dict,
        trade_returns_cache: Dict,
        oos_trade_returns_cache: Dict,
        n_accumulated_total: int,
        config: PositionSizingLayerConfig,
    ) -> _PeriodsOutcome:
        """Evaluate every cached period in order and track the bar span the periods cover."""
        # Initialize results tracking
        enhanced_oos_results = []
        position_sizing_evolution = []

        # F7-c: bar span this walk-forward run's periods actually cover (train
        # start of the first period through train end of the last), tracked as
        # the loop below visits each cached period. `accumulated_returns` is the
        # TRAIN trade returns cached across every period Layer 3 ran (see
        # walk_forward_layer.py), so this is the honest window basis for the
        # accumulated-trades path-risk diagnostic further down — never the trade
        # count, which is what the pre-F7-c code silently defaulted to via
        # vince_drawdown_risk's old periods_per_year=365 default.
        min_train_start: Optional[int] = None
        max_train_end: Optional[int] = None

        # Process each cached period for position sizing
        validation_logger.log_progress(f"Processing {len(optimization_cache)} cached periods...")

        for period_idx in sorted(optimization_cache.keys()):
            cached_opt = optimization_cache[period_idx]
            min_train_start = (
                cached_opt["train_start"]
                if min_train_start is None
                else min(min_train_start, cached_opt["train_start"])
            )
            max_train_end = (
                cached_opt["train_end"] if max_train_end is None else max(max_train_end, cached_opt["train_end"])
            )

            enhanced_period, evolution_entry = self._evaluate_period(
                context,
                period_idx,
                cached_opt,
                trade_returns_cache,
                oos_trade_returns_cache,
                n_accumulated_total,
                config,
            )
            enhanced_oos_results.append(enhanced_period)
            position_sizing_evolution.append(evolution_entry)

        return _PeriodsOutcome(
            enhanced_oos_results=enhanced_oos_results,
            position_sizing_evolution=position_sizing_evolution,
            min_train_start=min_train_start,
            max_train_end=max_train_end,
        )

    def _evaluate_period(
        self,
        context: LayerExecutionContext,
        period_idx: int,
        cached_opt: Dict,
        trade_returns_cache: Dict,
        oos_trade_returns_cache: Dict,
        n_accumulated_total: int,
        config: PositionSizingLayerConfig,
    ) -> Tuple[Dict, Dict]:
        """Size and evaluate one cached period; returns its result row and its evolution entry."""
        cached_trades = trade_returns_cache.get(period_idx, [])
        validation_logger.log_progress(
            f"Period {period_idx + 1}: {n_accumulated_total} accumulated trades, {len(cached_trades)} this period"
        )

        # Get accumulated trades up to this period (PERFORMANCE GAIN: Use cache!)
        accumulated_up_to_period = []
        for prev_period in range(period_idx):
            if prev_period in trade_returns_cache:
                accumulated_up_to_period.extend(trade_returns_cache[prev_period])

        sizing = self._compute_period_optimal_f(period_idx, accumulated_up_to_period, config)

        # F7-c: this period's OOS window bar span — the honest CAGR horizon
        # for whatever it takes to place its trades, never their count.
        period_horizon_bars = cached_opt["oos_end"] - cached_opt["oos_start"]

        oos_trade_returns = self._get_oos_trade_returns(context, period_idx, cached_opt, oos_trade_returns_cache)

        # Calculate unsized performance (f=1, 100% capital). Scored as SIMPLE returns exactly like
        # the sized side, so the sizing benefit compares one convention and differs only by sizing.
        if len(oos_trade_returns) > 0:
            unsized_performance = calculate_performance_metrics(
                np.exp(oos_trade_returns) - 1.0,
                config.metric,
                "simple",
                horizon_bars=period_horizon_bars,
                periods_per_year=365,
            )
        else:
            unsized_performance = np.nan

        sized_performance = self._compute_sized_performance(
            period_idx,
            oos_trade_returns,
            accumulated_up_to_period,
            sizing,
            unsized_performance,
            period_horizon_bars,
            config,
        )

        enhanced_period = self._build_enhanced_period(
            period_idx,
            cached_opt,
            accumulated_up_to_period,
            sizing,
            unsized_performance,
            sized_performance,
            config.metric,
        )
        evolution_entry = {
            "period": period_idx + 1,
            "accumulated_trades": len(accumulated_up_to_period),
            "optimal_f": sizing.optimal_f,
            "position_sizing_success": sizing.success,
            "sizing_error": sizing.error,
        }
        return enhanced_period, evolution_entry

    @staticmethod
    def _compute_period_optimal_f(
        period_idx: int, accumulated_up_to_period: List[float], config: PositionSizingLayerConfig
    ) -> _PeriodSizing:
        """Calculate optimal f for one period from the trades accumulated before it."""
        optimal_f = 1.0  # Default to no position sizing
        position_sizing_success = False
        sizing_error = None

        if len(accumulated_up_to_period) >= config.min_trades_for_sizing:
            try:
                validation_logger.log_progress(
                    f"Period {period_idx + 1}: Calculating optimal f from {len(accumulated_up_to_period)} accumulated trades..."
                )

                # Convert to numpy array for position sizing
                log_returns_array = np.array(accumulated_up_to_period)

                # Apply position sizing using accumulated data only (NO FUTURE DATA LEAKAGE)
                sizing_result = find_optimal_f(
                    log_returns_matrix=log_returns_array.reshape(-1, 1),  # Single system
                    n_clusters=config.n_clusters,
                    max_dd_threshold=config.max_dd_threshold,
                    f_bounds=config.f_bounds,
                    use_car=config.use_car,
                    car_confidence=config.car_confidence,
                    ruin_threshold=config.ruin_threshold,
                    optimization_method="scipy",  # Single system, use scipy
                )

                if sizing_result.success and sizing_result.constraint_satisfied:
                    optimal_f = sizing_result.optimal_f_vector[0]
                    position_sizing_success = True
                    validation_logger.log_progress(f"Period {period_idx + 1}: Optimal f = {optimal_f:.4f}")
                else:
                    sizing_error = "Position sizing optimization failed or constraints not satisfied"
                    validation_logger.log_progress(f"Period {period_idx + 1}: Position sizing failed - using f=1.0")

            except Exception as e:
                sizing_error = str(e)
                validation_logger.log_progress(f"Period {period_idx + 1}: Position sizing error: {e}")
                optimal_f = 1.0
        else:
            validation_logger.log_progress(
                f"Period {period_idx + 1}: Only {len(accumulated_up_to_period)} trades, need {config.min_trades_for_sizing} - using f=1.0"
            )

        return _PeriodSizing(optimal_f=optimal_f, success=position_sizing_success, error=sizing_error)

    @staticmethod
    def _get_oos_trade_returns(
        context: LayerExecutionContext,
        period_idx: int,
        cached_opt: Dict,
        oos_trade_returns_cache: Dict,
    ) -> np.ndarray:
        """OOS trade returns for one period, from the cache or by re-running the OOS backtest."""
        oos_start = cached_opt["oos_start"]
        oos_end = cached_opt["oos_end"]
        best_params = cached_opt["best_params"]

        # Get OOS trade returns from cache or extract them
        cached_oos_returns = oos_trade_returns_cache.get(period_idx, None)
        if cached_oos_returns is not None:
            oos_trade_returns = np.array(cached_oos_returns) if len(cached_oos_returns) > 0 else np.array([])
            validation_logger.log_progress(
                f"Period {period_idx + 1}: Using cached OOS trade returns ({len(oos_trade_returns)} trades)"
            )
        else:
            # Fallback: Run OOS backtest and extract trades
            validation_logger.log_progress(f"Period {period_idx + 1}: Cache miss, running OOS backtest")
            oos_ohlc = context.data.slice_by_index(oos_start, oos_end)
            oos_strategy = context.strategy_class(best_params)
            oos_signals = oos_strategy.generate_signals(oos_ohlc.data)
            oos_log_returns = oos_ohlc.compute_log_returns()
            context.backtester_oos.run_backtest(oos_signals, oos_log_returns)
            # RS2/RS4 (P6, 6.7): obtain the PER_TRADE series from the single
            # P2 producer instead of reading trade_returns off extract_trades()
            # directly.
            oos_series = ReturnSeriesProducer.from_backtest(context.backtester_oos, 0, ReturnSeriesKind.PER_TRADE)
            oos_trade_returns = oos_series.values
        return oos_trade_returns

    @staticmethod
    def _compute_sized_performance(
        period_idx: int,
        oos_trade_returns: np.ndarray,
        accumulated_up_to_period: List[float],
        sizing: _PeriodSizing,
        unsized_performance: float,
        period_horizon_bars: int,
        config: PositionSizingLayerConfig,
    ) -> float:
        """Metric of the OOS trades with the period's optimal f applied (unsized when sizing does not apply)."""
        sized_performance = unsized_performance  # Default to same as unsized

        if (
            np.isfinite(unsized_performance)
            and len(oos_trade_returns) > 0
            and sizing.success
            and sizing.optimal_f != 1.0
            and len(accumulated_up_to_period) > 0
        ):
            try:
                # Apply position sizing to OOS returns
                largest_log_loss = (
                    float(-np.min(accumulated_up_to_period)) if np.min(accumulated_up_to_period) < 0 else 1.0
                )

                # Calculate sized HPRs for OOS trades
                sized_hprs = compute_hpr(oos_trade_returns, sizing.optimal_f, largest_log_loss)

                # Convert HPRs to simple returns for metric calculation
                sized_simple_returns = sized_hprs - 1.0  # HPR to simple returns: 1.05 -> 0.05
                sized_performance = calculate_performance_metrics(
                    sized_simple_returns,
                    config.metric,
                    "simple",
                    horizon_bars=period_horizon_bars,
                    periods_per_year=365,
                )

                validation_logger.log_progress(
                    f"Period {period_idx + 1}: Sized performance = {sized_performance:.4f} vs unsized = {unsized_performance:.4f}"
                )

            except Exception as e:
                validation_logger.log_progress(f"Period {period_idx + 1}: Error applying position sizing to OOS: {e}")
                sized_performance = unsized_performance
        return sized_performance

    @staticmethod
    def _build_enhanced_period(
        period_idx: int,
        cached_opt: Dict,
        accumulated_up_to_period: List[float],
        sizing: _PeriodSizing,
        unsized_performance: float,
        sized_performance: float,
        metric: MetricType,
    ) -> Dict:
        """Per-period result row: cached optimization fields plus the dual (unsized/sized) performance."""
        return {
            # Base results from cached optimization
            "period": period_idx + 1,
            "train_start": cached_opt["train_start"],
            "train_end": cached_opt["train_end"],
            "oos_start": cached_opt["oos_start"],
            "oos_end": cached_opt["oos_end"],
            "train_size": cached_opt["train_end"] - cached_opt["train_start"],
            "oos_size": cached_opt["oos_end"] - cached_opt["oos_start"],
            "best_params": cached_opt["best_params"],
            "train_performance": cached_opt["best_metric_value"],
            # Position sizing specific results
            "accumulated_trades_count": len(accumulated_up_to_period),
            "position_sizing_applied": sizing.success,
            "optimal_f": sizing.optimal_f,
            "sizing_error": sizing.error,
            # Dual performance tracking
            "unsized_performance": unsized_performance,  # Pure returns (f=1, 100% capital)
            "sized_performance": sized_performance,  # With position sizing applied
            "sizing_benefit": (
                metric.improvement(sized_performance, unsized_performance)
                if np.isfinite(sized_performance) and np.isfinite(unsized_performance)
                else np.nan
            ),
        }

    @staticmethod
    def _summarize_periods(enhanced_oos_results: List[Dict], position_sizing_evolution: List[Dict]) -> Dict:
        """Aggregate the per-period rows into the summary fields of PositionSizingSummary."""
        valid_unsized = [
            r["unsized_performance"] for r in enhanced_oos_results if np.isfinite(r["unsized_performance"])
        ]
        valid_sized = [r["sized_performance"] for r in enhanced_oos_results if np.isfinite(r["sized_performance"])]
        valid_benefits = [r["sizing_benefit"] for r in enhanced_oos_results if np.isfinite(r["sizing_benefit"])]

        periods_with_sizing = sum(1 for r in enhanced_oos_results if r["position_sizing_applied"])
        periods_improved = sum(
            1
            for r in enhanced_oos_results
            if np.isfinite(r["sizing_benefit"])
            and is_sizing_improvement(r["sizing_benefit"], r["sized_performance"], r["unsized_performance"])
        )

        return {
            "total_periods": len(enhanced_oos_results),
            "periods_with_trades": len(valid_unsized),
            "periods_with_sizing": periods_with_sizing,
            "periods_improved_by_sizing": periods_improved,
            "sizing_success_rate": periods_with_sizing / len(enhanced_oos_results) if enhanced_oos_results else 0.0,
            "improvement_rate": periods_improved / len(valid_benefits) if valid_benefits else 0.0,
            "unsized_performance": {
                "mean": np.mean(valid_unsized) if valid_unsized else np.nan,
                "std": np.std(valid_unsized) if len(valid_unsized) > 1 else np.nan,
                "min": np.min(valid_unsized) if valid_unsized else np.nan,
                "max": np.max(valid_unsized) if valid_unsized else np.nan,
            },
            "sized_performance": {
                "mean": np.mean(valid_sized) if valid_sized else np.nan,
                "std": np.std(valid_sized) if len(valid_sized) > 1 else np.nan,
                "min": np.min(valid_sized) if valid_sized else np.nan,
                "max": np.max(valid_sized) if valid_sized else np.nan,
            },
            "sizing_benefits": {
                "mean": np.mean(valid_benefits) if valid_benefits else np.nan,
                "std": np.std(valid_benefits) if len(valid_benefits) > 1 else np.nan,
                "total_benefit": np.sum(valid_benefits) if valid_benefits else np.nan,
                "best_period": np.argmax(valid_benefits) + 1 if valid_benefits else None,
                "worst_period": np.argmin(valid_benefits) + 1 if valid_benefits else None,
            },
            "optimal_f_statistics": {
                # When no period applied sizing, optimal f defaults to 1.0 (full capital, unsized) —
                # a valid f in [0,1], not nan (OptimalFStatistics rejects nan).
                "mean": np.mean([r["optimal_f"] for r in enhanced_oos_results if r["position_sizing_applied"]])
                if periods_with_sizing > 0
                else 1.0,
                "min": np.min([r["optimal_f"] for r in enhanced_oos_results if r["position_sizing_applied"]])
                if periods_with_sizing > 0
                else 1.0,
                "max": np.max([r["optimal_f"] for r in enhanced_oos_results if r["position_sizing_applied"]])
                if periods_with_sizing > 0
                else 1.0,
                "final_f": position_sizing_evolution[-1]["optimal_f"] if position_sizing_evolution else 1.0,
            },
        }

    @staticmethod
    def _compute_accumulated_path_risk(
        config: PositionSizingLayerConfig,
        accumulated_returns: List[float],
        min_train_start: Optional[int],
        max_train_end: Optional[int],
    ) -> Optional[PathRiskDiagnostic]:
        """Path-risk diagnostic from the accumulated trade returns (None when disabled, too short, or failed)."""
        path_risk_diagnostic = None
        if config.compute_path_risk_diagnostic and len(accumulated_returns) >= 2:
            try:
                accumulated_oos_array = np.array(accumulated_returns)
                # F7-c: `accumulated_returns` is the TRAIN trade returns cached
                # across every period Layer 3 ran (walk_forward_layer.py), so its
                # window is the union of every processed period's train span —
                # `max(train_end) - min(train_start)`, tracked in the loop above.
                # This is a diagnostic (wrapped in try/except below, never a gate),
                # so when no period was processed the horizon is simply omitted
                # rather than guessed, and cagr/rrr on this result are NaN.
                accumulated_horizon_bars = (
                    (max_train_end - min_train_start)
                    if min_train_start is not None and max_train_end is not None
                    else None
                )
                vince_results = vince_drawdown_risk(
                    [accumulated_oos_array],
                    # F7: `confidence` used to set both roles; the CAR quantile is
                    # what car_confidence means, so pass it explicitly and leave
                    # ci_level at its default coverage for the reported intervals.
                    # The two are intentionally decoupled: a non-default
                    # car_confidence changes WHICH quantile is reported, not how
                    # many paths are simulated. `error` is likewise left to resolve
                    # adaptively from car_confidence.
                    quantile_level=config.car_confidence,
                    horizon_bars=accumulated_horizon_bars,
                    periods_per_year=365 if accumulated_horizon_bars is not None else None,
                    random_state=42,
                )
                vr = vince_results[0]
                # Single-asset convention: starting equity as reference, matching Vince's
                # anchored per-path distribution. The panel path uses _max_drawdown_and_tuw
                # (first observed bar) instead.
                realized_max_dd = max_drawdown(accumulated_oos_array, use_permutations=False)

                if vr.path_max_dds_distribution is not None and vr.n_simulations > 0:
                    n_sims = vr.n_simulations
                    distribution = vr.path_max_dds_distribution
                    path_risk_percentile = float(np.sum(distribution <= realized_max_dd) / n_sims)
                    path_risk_percentile = float(np.clip(path_risk_percentile, 0.0, 1.0))

                    path_risk_diagnostic = PathRiskDiagnostic(
                        path_risk_percentile=path_risk_percentile,
                        realized_max_dd=realized_max_dd,
                        car_95=vr.car,
                        tuw_p50=vr.tuw_p50 if vr.tuw_p50 is not None else 0.0,
                        tuw_p95=vr.tuw_p95 if vr.tuw_p95 is not None else 0.0,
                        tuw_max=vr.tuw_max if vr.tuw_max is not None else 0.0,
                        n_simulations=n_sims,
                        # 11.17: P6's exact-order-statistic CIs, threaded through
                        # honestly — None stays None rather than becoming 0.0 or
                        # a repeated point estimate.
                        car_ci_lower=vr.car_ci_lower,
                        car_ci_upper=vr.car_ci_upper,
                        max_dd_ci_lower=vr.max_dd_ci_lower,
                        max_dd_ci_upper=vr.max_dd_ci_upper,
                    )
                    validation_logger.log_progress(
                        f"Path-risk diagnostic: percentile={path_risk_percentile:.3f}, "
                        f"realized_dd={realized_max_dd:.4f}, TUW p50/p95/max="
                        f"{path_risk_diagnostic.tuw_p50:.1f}/{path_risk_diagnostic.tuw_p95:.1f}/"
                        f"{path_risk_diagnostic.tuw_max:.1f}"
                    )
            except Exception as e:
                validation_logger.log_progress(f"Path-risk diagnostic skipped: {e}")
        return path_risk_diagnostic

    def _generate_phase_report(
        self, context: LayerExecutionContext, ps_results: PositionSizingResults
    ) -> Optional[Path]:
        """
        Generate detailed Phase 5 position sizing report.

        Args:
            context: Execution context with strategy info and output directory
            ps_results: Position sizing results to render

        Returns:
            Path to generated report or None if failed
        """
        try:
            # Deferred import: breaks the core -> visualization -> core import
            # cycle at module-import time (same pattern as the other layers).
            from src.visualization.generators.phase_generators.position_sizing_report_generator import (
                PositionSizingReportGenerator,
            )

            report_generator = PositionSizingReportGenerator()

            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": (
                    f"Phase 5 position sizing validation "
                    f"({ps_results.position_sizing_summary.periods_with_sizing} periods sized)"
                ),
                "parameters": ps_results.position_sizing_config,
            }

            strategy_safe_name = strategy_info["name"].replace(" ", "_").lower()
            if context.output_dir is None:
                raise ValueError("Output directory is not set")
            report_path = context.output_dir / f"{strategy_safe_name}_phase5_position_sizing.html"

            generated_path = report_generator.generate_phase_report(
                phase_results=ps_results,
                output_path=report_path,
                strategy_info=strategy_info,
                title=f"{strategy_info['name']} - Phase 5: Position Sizing",
            )

            validation_logger.log_operation(f"Generated Phase 5 report: {generated_path.name}")
            return generated_path

        except Exception as e:
            validation_logger.log_operation(f"Failed to generate Phase 5 report: {str(e)}")
            traceback.print_exc()
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Estimate: 2s per period with sizing
        return 10 * 2.0  # Default for 10 periods
