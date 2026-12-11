"""
Layer 1: In-Sample Optimization

This layer performs parameter optimization on in-sample data (first 10% of dataset).
Extracted from TesterCore.run_comprehensive_validation() lines 1882-1947.
"""

import math
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.metrics import (
    deflated_sharpe_ratio,
    kurtosis_raw,
    minimum_backtest_length,
    participation_ratio,
    sharpe_ratio,
    sharpe_variance_factor,
    skewness,
)
from src.core.optimization import compute_adaptive_min_trades
from src.core.panel_grid_evaluator import PanelGridEvaluation, PanelGridEvaluator, PanelParameterGrid
from src.core.panel_kernel import PARITY_RELATIVE_TOLERANCE
from src.core.portfolio_objective import PanelObjective
from src.core.result_types.optimization_results import (
    OptimizationLayerResult,
    OptimizationResult,
    PanelOptimizationLayerResult,
    PanelSelectionDiagnostics,
)
from src.core.validation.base.config_classes import OptimizationLayerConfig, PortfolioValidationConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.base.layer_base import BaseValidationLayer
from src.core.validation.base.optimizer_compat import resolve_optimizer_kwargs
from src.core.validation.layers.walk_forward_layer import PanelAdmissionRefusedError
from src.logger_instance import validation_logger
from src.preprocessing import MetricType, OHLCData

# 9.11: OptimizationLayerResult now carries min_trades_filter_applied. A
# persistently cached grid-path result from before this fix would unpickle
# with that field missing and fall back to its class default (False) — a lie
# for a cache entry whose threshold actually WAS enforced at compute time
# (the pre-fix code always passed min_trades_for_metric unconditionally to
# any optimizer it could run to completion). This token forces recomputation
# so the field is honest rather than silently wrong for stale caches.
register_algo_token("l1_optimizer_kwarg_resolution", "v1")


@dataclass(frozen=True)
class _OptimizerRun:
    """Outcome of the in-sample optimizer call and the min-trades gate it ran under."""

    optimization_result: OptimizationResult
    adaptive_min_trades: int
    min_trades_filter_applied: bool


class OptimizationLayer(BaseValidationLayer):
    """
    Layer 1: In-Sample Optimization

    Performs parameter optimization on in-sample data to find the best
    strategy parameters for subsequent validation layers.
    """

    def __init__(self):
        super().__init__("Layer 1: In-Sample Optimization", "layer_1_optimization")

    def _execute_layer(
        self, context: LayerExecutionContext, config: OptimizationLayerConfig, **layer_params
    ) -> OptimizationLayerResult:
        """
        Execute in-sample optimization.

        Args:
            context: Shared execution context
            config: Optimization configuration
            **layer_params: Additional layer parameters

        Returns:
            OptimizationLayerResult with optimization results
        """
        # Panel dispatch lock (design §1, §3): every layer's panel branch is
        # entered ONLY when a universe is declared. Single-asset body below
        # is byte-unchanged.
        if context.universe is not None:
            return self._execute_panel_layer(context)

        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        with validation_logger.phase(1, "In-Sample Optimization") as _phase:
            try:
                # Use in-sample data only (first 10% of dataset - oldest data)
                insample_data = context.get_insample_data()
                validation_logger.log_operation(
                    f"Optimizing {context.strategy_class.__name__} with configured optimizer",
                    f"Using in-sample data: {len(insample_data.data)} rows ({len(insample_data.data) / len(context.data.data) * 100:.1f}% of total)",
                )

                run = self._run_optimizer(context, insample_data)
                optimization_result = run.optimization_result
                adaptive_min_trades = run.adaptive_min_trades
                min_trades_filter_applied = run.min_trades_filter_applied

                best_in_sample_params = optimization_result.best_params
                best_in_sample_performance = optimization_result.best_metric_value
                n_combinations = (
                    len(optimization_result.all_results)
                    if optimization_result.all_results is not None
                    else optimization_result.n_evaluations
                )

                best_n_trades = self._best_n_trades(optimization_result)
                self._log_trade_filter(
                    context,
                    optimization_result,
                    best_n_trades,
                    adaptive_min_trades,
                    min_trades_filter_applied,
                    n_combinations,
                )

                # Build result object. A non-finite best metric means no parameter
                # set was measurable: the optimizer ran fine, but there is no winner
                # for the dependent layers to test.
                result = OptimizationLayerResult(
                    best_params=best_in_sample_params,
                    best_performance=best_in_sample_performance,
                    optimization_success=True,
                    n_parameter_combinations=n_combinations,
                    metric_used=config.metric.value,
                    optimization_result=optimization_result,
                    best_n_trades=best_n_trades,
                    adaptive_min_trades=adaptive_min_trades,
                    min_trades_filter_applied=min_trades_filter_applied,
                    recommendation="PASS" if np.isfinite(best_in_sample_performance) else "NOT_VALIDATABLE",
                )

                self._attach_phase_report(
                    context, result, optimization_result, adaptive_min_trades, min_trades_filter_applied, best_n_trades
                )

                self._log_best_performance(
                    config,
                    best_in_sample_params,
                    best_in_sample_performance,
                    optimization_result,
                    n_combinations,
                    adaptive_min_trades,
                )

                return result

            except Exception as e:
                validation_logger.log_result("Layer 1", str(e), False)
                raise RuntimeError(f"Layer 1 optimization failed: {str(e)}") from e

    @staticmethod
    def _run_optimizer(context: LayerExecutionContext, insample_data: OHLCData) -> _OptimizerRun:
        """Run the configured optimizer on the in-sample data under the adaptive min-trades threshold."""
        # Compute adaptive min trades threshold based on data period length
        adaptive_min_trades = compute_adaptive_min_trades(insample_data)
        validation_logger.log_operation(
            "Adaptive min trades threshold",
            f"{adaptive_min_trades} trades (MIN_TRADES_PER_YEAR=10, data period={len(insample_data.data)} bars)",
        )

        # 9.11/DG17: only pass min_trades_for_metric to optimizers that
        # accept it. A grid-search optimizer always does; a
        # Bayesian-shaped one (optimize(self, data), no extra kwargs)
        # does not, and passing it unconditionally used to crash Layer 1
        # outright — the identical defect P9 fixed in Layer 2.
        optimizer_kwargs = resolve_optimizer_kwargs(context.optimizer, adaptive_min_trades)
        min_trades_filter_applied = "min_trades_for_metric" in optimizer_kwargs
        optimization_result = context.optimizer.optimize(insample_data, **optimizer_kwargs)

        if optimization_result.error is not None:
            raise RuntimeError(f"In-sample optimization failed: {optimization_result.error}")
        return _OptimizerRun(optimization_result, adaptive_min_trades, min_trades_filter_applied)

    @staticmethod
    def _best_n_trades(optimization_result: OptimizationResult) -> int:
        """Trade count of the best-scoring parameter set (0 when the grid table has no counts)."""
        best_n_trades = 0
        if optimization_result.all_results is not None and "n_trades" in optimization_result.all_results.columns:
            best_idx = MetricType(optimization_result.objective_metric).best_index(
                optimization_result.all_results[optimization_result.objective_metric]
            )
            best_n_trades = int(optimization_result.all_results.loc[best_idx, "n_trades"])
        return best_n_trades

    @staticmethod
    def _log_trade_filter(
        context: LayerExecutionContext,
        optimization_result: OptimizationResult,
        best_n_trades: int,
        adaptive_min_trades: int,
        min_trades_filter_applied: bool,
        n_combinations: int,
    ) -> None:
        """Log the best strategy's trade count and how many parameter sets the min-trades gate removed."""
        if min_trades_filter_applied:
            validation_logger.log_result(
                "Best Strategy Trades", f"{best_n_trades} trades (adaptive threshold: {adaptive_min_trades})"
            )
        else:
            # 9.11: the configured optimizer's optimize() does not accept
            # min_trades_for_metric, so the adaptive threshold below was
            # computed but never enforced — say so rather than presenting
            # it as an applied filter.
            validation_logger.log_result(
                "Best Strategy Trades",
                f"{best_n_trades} trades (adaptive threshold {adaptive_min_trades} NOT enforced: "
                f"{type(context.optimizer).__name__}.optimize() does not accept min_trades_for_metric)",
            )
        if optimization_result.n_filtered_by_min_trades > 0:
            validation_logger.log_progress(
                f"Phase 1 trade filter: {optimization_result.n_filtered_by_min_trades}/{n_combinations} "
                f"param sets filtered (<{adaptive_min_trades} trades)"
            )

    def _attach_phase_report(
        self,
        context: LayerExecutionContext,
        result: OptimizationLayerResult,
        optimization_result: OptimizationResult,
        adaptive_min_trades: int,
        min_trades_filter_applied: bool,
        best_n_trades: int,
    ) -> None:
        """Generate the Phase 1 report when enabled and record its path on the result."""
        # Generate Phase 1 detailed report if enabled and output directory available
        if context.enable_phase_reports and context.output_dir:
            validation_logger.log_operation("Generating Phase 1 report...")
            try:
                report_path = self._generate_phase_report(
                    context,
                    optimization_result,
                    # 9.11: a threshold is only "enforced" when it was
                    # actually passed to the optimizer. Reporting it
                    # unconditionally would present an unenforced filter
                    # as applied (mirrors P9's Layer 2 fix).
                    adaptive_min_trades=adaptive_min_trades if min_trades_filter_applied else None,
                    best_n_trades=best_n_trades,
                )
                if report_path:
                    validation_logger.log_operation(f"Phase 1 report generated: {report_path}")
                    result.detailed_report_path = str(report_path)
                else:
                    validation_logger.log_operation("Phase 1 report generation returned None")
            except Exception as e:
                validation_logger.log_operation(f"Phase 1 report generation failed with error: {e}")
                validation_logger.log_progress(f"DEBUG: Report generation exception: {e}")
                traceback.print_exc()

    @staticmethod
    def _log_best_performance(
        config: OptimizationLayerConfig,
        best_in_sample_params: Dict,
        best_in_sample_performance: float,
        optimization_result: OptimizationResult,
        n_combinations: int,
        adaptive_min_trades: int,
    ) -> None:
        """Log the winning parameters and the metric, or why no metric was measurable."""
        validation_logger.log_result("Best Parameters", best_in_sample_params)
        if np.isfinite(best_in_sample_performance):
            validation_logger.log_result(f"Best {config.metric.value}", best_in_sample_performance, True)
        elif optimization_result.n_filtered_by_min_trades == n_combinations:
            # Only blame the min-trades gate when it actually filtered
            # EVERY param set — otherwise this claims a root cause that
            # was never verified.
            validation_logger.log_result(
                f"Best {config.metric.value}",
                f"not measurable (all {n_combinations} param sets below min-trades threshold {adaptive_min_trades})",
                warning=True,
            )
        else:
            validation_logger.log_result(
                f"Best {config.metric.value}",
                "not measurable (non-finite optimization metric)",
                warning=True,
            )

    def _generate_phase_report(
        self,
        context: LayerExecutionContext,
        optimization_result: OptimizationResult,
        adaptive_min_trades: Optional[int] = None,
        best_n_trades: Optional[int] = None,
    ) -> Optional[Path]:
        """
        Generate detailed Phase 1 optimization report.

        Args:
            context: Execution context with strategy info
            optimization_result: Results from optimization
            adaptive_min_trades: Adaptive minimum-trades threshold used for Phase 1
                filtering (threaded through to the report generator via kwargs).
            best_n_trades: Trade count of the best-performing parameter set
                (threaded through to the report generator via kwargs).

        Returns:
            Path to generated report or None if failed
        """
        try:
            # Create report generator
            # Deferred import: breaks the core -> visualization -> core import
            # cycle at module-import time (same pattern as the other layers).
            from src.visualization.generators.phase_generators.optimization_report_generator import (
                OptimizationReportGenerator,
            )

            report_generator = OptimizationReportGenerator()

            # Build strategy info for report — include signal legend and direction flags
            # Instantiate the strategy with best params to call signal_legend()
            _strat_instance = context.strategy_class(optimization_result.best_params)
            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": f"Phase 1 optimization using {context.optimizer.__class__.__name__}",
                "parameters": optimization_result.best_params,
                "signal_legend": _strat_instance.signal_legend(),
                "allow_long": context.strategy_class.ALLOW_LONG,
                "allow_short": context.strategy_class.ALLOW_SHORT,
            }

            # Generate report path
            strategy_safe_name = strategy_info["name"].replace(" ", "_").lower()
            if context.output_dir is None:
                raise ValueError("Output directory is not set")
            report_path = context.output_dir / f"{strategy_safe_name}_phase1_optimization.html"

            # Generate the report
            generated_path = report_generator.generate_phase_report(
                optimization_result=optimization_result,
                output_path=report_path,
                strategy_info=strategy_info,
                ohlc_data=context.data,  # Original data for price charts
                title=f"{strategy_info['name']} - Phase 1: In-Sample Optimization",
                adaptive_min_trades=adaptive_min_trades,
                best_n_trades=best_n_trades,
            )

            validation_logger.log_operation(f"Generated Phase 1 report: {generated_path.name}")
            return generated_path

        except Exception as e:
            validation_logger.log_progress(f"DEBUG: Exception caught in _generate_phase_report: {e}")
            validation_logger.log_progress(f"DEBUG: Exception type: {type(e)}")
            traceback.print_exc()
            validation_logger.log_operation(f"Failed to generate Phase 1 report: {str(e)}")
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        return 5.0  # Optimization typically takes ~5 seconds

    def _execute_panel_layer(self, context: LayerExecutionContext) -> PanelOptimizationLayerResult:
        """Panel Layer 1 (design §3): descriptive full-history grid search
        over `context.get_insample_universe()`. No verdict -- the
        orchestrator registers this layer in `DESCRIPTIVE_PANEL_LAYERS`
        rather than routing it through the PASS/FAIL/NOT_VALIDATABLE
        trinary. `L1 output is read only by L2 and reporting, never by L3,
        L4 or L5` (design §3).
        """
        pconfig = context.portfolio_config
        if pconfig is None:
            raise RuntimeError("Panel Layer 1 requires context.portfolio_config with a declared param_grid.")

        insample_universe = context.get_insample_universe()
        grid = PanelParameterGrid.from_param_grid(context.strategy_class, pconfig.param_grid)
        evaluator = PanelGridEvaluator(
            strategy_class=context.strategy_class,
            markets=insample_universe.markets,
            backtester=Backtester(commission_type="percentage"),
            weights=pconfig.weights,
        )
        evaluation = evaluator.evaluate(grid)

        # Tie rule (design §3): `best_index()` is the one rule Layer 1 and
        # every Layer 2 replicate share -- lowest grid index among the maxima,
        # None when every combo is gated out.
        best_index = evaluation.best_index()
        if best_index is None:
            raise PanelAdmissionRefusedError(
                f"Panel Layer 1 refused admission: every one of {len(grid.combos)} grid "
                f"combinations was gated out (< {evaluation.min_trades_threshold} pooled trades, DG22)."
            )
        best_params = grid.combos[best_index]
        best_objective = float(evaluation.objective_values[best_index])
        best_trade_count = int(evaluation.trade_counts[best_index])

        self._cross_check_against_runtime_oracle(context, pconfig, best_params, best_objective, best_trade_count)

        diagnostics = self._compute_panel_diagnostics(evaluation, best_index, pconfig)

        return PanelOptimizationLayerResult(
            best_params=best_params,
            best_objective=best_objective,
            grid=grid,
            n_admissible=evaluation.n_admissible,
            n_gated_out=evaluation.n_gated_out,
            min_trades_threshold=evaluation.min_trades_threshold,
            diagnostics=diagnostics,
            best_trade_count=best_trade_count,
            best_per_asset_trade_counts=evaluation.per_asset_trade_counts[:, best_index].copy(),
        )

    def _cross_check_against_runtime_oracle(
        self,
        context: LayerExecutionContext,
        pconfig: PortfolioValidationConfig,
        best_params: dict,
        best_objective: float,
        best_trade_count: int,
    ) -> None:
        """Re-evaluate the grid's selected θ through `PanelObjective` (the
        runtime oracle, design §3) — the SAME θ must reproduce the SAME
        total return and trade count. A mismatch means the batched grid path
        and the live reference path have silently diverged and must raise,
        never be reported as agreement.
        """
        oracle_result = PanelObjective(
            strategy_class=context.strategy_class,
            markets=context.get_insample_universe().markets,
            backtester=Backtester(commission_type="percentage"),
            min_trades_for_metric=0,
            weights=pconfig.weights,
        ).evaluate(best_params)

        if oracle_result.total_n_trades != best_trade_count:
            raise RuntimeError(
                f"Panel Layer 1 runtime-oracle mismatch: grid trade count {best_trade_count} != "
                f"PanelObjective trade count {oracle_result.total_n_trades} for params {best_params!r}."
            )
        oracle_return = oracle_result.portfolio_total_return
        if not (math.isfinite(best_objective) and math.isfinite(oracle_return)):
            raise RuntimeError(
                f"Panel Layer 1 runtime-oracle mismatch: non-finite value (grid objective {best_objective!r}, "
                f"PanelObjective total return {oracle_return!r}) for params {best_params!r}. The selected "
                "column is admissible, so neither side may be NaN or infinite."
            )
        if abs(best_objective - oracle_return) > PARITY_RELATIVE_TOLERANCE * max(1.0, abs(oracle_return)):
            raise RuntimeError(
                f"Panel Layer 1 runtime-oracle mismatch: grid objective {best_objective!r} != "
                f"PanelObjective total return {oracle_result.portfolio_total_return!r} for params {best_params!r}."
            )

    def _compute_panel_diagnostics(
        self,
        evaluation: PanelGridEvaluation,
        best_index: int,
        pconfig: PortfolioValidationConfig,
    ) -> PanelSelectionDiagnostics:
        """DSR/N_eff/MBL (design §3, VT-P1) — all three on the SAME basis:
        per-bar, non-annualized, portfolio ALL_BARS returns. Reporting-only:
        a `None` field means the diagnostic was not computable for this run,
        never a fabricated value (mirrors optimization.py's L1 grid-search
        pattern for the identical diagnostics).
        """
        basis = "per-bar, non-annualized, portfolio ALL_BARS (in-sample universe)"
        bar_returns = evaluation.bar_returns
        best_column = bar_returns[:, best_index]
        t_obs = best_column.shape[0]

        dsr = None
        if t_obs >= 2 and evaluation.n_admissible > 1:
            sr_hat = sharpe_ratio(best_column, annualize=False)
            skew = skewness(best_column)
            kurt = kurtosis_raw(best_column)
            if sharpe_variance_factor(sr_hat, skew, kurt) > 0:
                dsr = deflated_sharpe_ratio(
                    sr_hat=sr_hat,
                    skew=skew,
                    kurtosis_raw_value=kurt,
                    n_periods=t_obs,
                    n_trials=evaluation.n_admissible,
                )

        mbl_years = None
        if evaluation.n_admissible > 1:
            mbl_years = minimum_backtest_length(n_trials=evaluation.n_admissible).min_btl_years

        n_eff = None
        admissible_mask = np.isfinite(evaluation.objective_values)
        admissible_columns = bar_returns[:, admissible_mask]
        active_columns = np.std(admissible_columns, axis=0, ddof=1) > 0
        if int(active_columns.sum()) >= 2:
            grid_correlation = np.corrcoef(admissible_columns[:, active_columns], rowvar=False)
            n_eff = participation_ratio(grid_correlation)
            # T-1 bound (optimization.py:636): by Cauchy-Schwarz, N_eff can
            # never exceed T-1 for T bars fed into corrcoef -- an assert here
            # would only ever catch a construction bug, never a real result.
            assert n_eff.n_eff <= (t_obs - 1) + 1e-6, f"N_eff={n_eff.n_eff:.4f} exceeded the T-1={t_obs - 1} invariant"

        # B2.11: dsr is Bailey/Lopez de Prado's Sharpe-based deflation --
        # meaningful only when the actual selection criterion IS
        # argmax-Sharpe. Panel L1 selects on `pconfig.objective` (v1: always
        # TOTAL_RETURN), so disclose the mismatch whenever it is not Sharpe.
        dsr_selection_caveat = None
        if pconfig.objective != MetricType.SHARPE_RATIO:
            dsr_selection_caveat = (
                f"dsr describes a hypothetical argmax-Sharpe selection; the actual panel Layer 1 "
                f"selection criterion is argmax-{pconfig.objective.value} (design §3)."
            )

        return PanelSelectionDiagnostics(
            basis=basis,
            dsr=dsr,
            n_eff=n_eff,
            mbl_years=mbl_years,
            dsr_selection_caveat=dsr_selection_caveat,
        )
