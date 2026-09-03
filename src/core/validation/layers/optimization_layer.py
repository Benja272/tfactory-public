"""
Layer 1: In-Sample Optimization

This layer performs parameter optimization on in-sample data (first 10% of dataset).
Extracted from TesterCore.run_comprehensive_validation() lines 1882-1947.
"""

import traceback
from pathlib import Path
from typing import Optional

import numpy as np

from src.core.optimization import compute_adaptive_min_trades
from src.core.result_types.optimization_results import OptimizationLayerResult, OptimizationResult

from ....logger_instance import validation_logger
from ...cache.algo_registry import register_algo_token
from ..base.config_classes import OptimizationLayerConfig
from ..base.execution_context import LayerExecutionContext
from ..base.layer_base import BaseValidationLayer
from ..base.optimizer_compat import resolve_optimizer_kwargs

# 9.11: OptimizationLayerResult now carries min_trades_filter_applied. A
# persistently cached grid-path result from before this fix would unpickle
# with that field missing and fall back to its class default (False) — a lie
# for a cache entry whose threshold actually WAS enforced at compute time
# (the pre-fix code always passed min_trades_for_metric unconditionally to
# any optimizer it could run to completion). This token forces recomputation
# so the field is honest rather than silently wrong for stale caches.
register_algo_token("l1_optimizer_kwarg_resolution", "v1")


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

                # Compute adaptive min trades threshold based on data period length
                adaptive_min_trades = compute_adaptive_min_trades(insample_data)
                validation_logger.log_operation(
                    "Adaptive min trades threshold",
                    f"{adaptive_min_trades} trades (MIN_TRADES_PER_YEAR=10, "
                    f"data period={len(insample_data.data)} bars)",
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

                best_in_sample_params = optimization_result.best_params
                best_in_sample_performance = optimization_result.best_metric_value
                n_combinations = (
                    len(optimization_result.all_results)
                    if optimization_result.all_results is not None
                    else optimization_result.n_evaluations
                )

                # Log best strategy trade count
                best_n_trades = 0
                if (
                    optimization_result.all_results is not None
                    and "n_trades" in optimization_result.all_results.columns
                ):
                    best_idx = optimization_result.all_results[optimization_result.objective_metric].idxmax()
                    best_n_trades = int(optimization_result.all_results.loc[best_idx, "n_trades"])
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
                        print(f"DEBUG: Report generation exception: {e}")
                        traceback.print_exc()

                validation_logger.log_result("Best Parameters", best_in_sample_params)
                if np.isfinite(best_in_sample_performance):
                    validation_logger.log_result(f"Best {config.metric.value}", best_in_sample_performance, True)
                elif optimization_result.n_filtered_by_min_trades == n_combinations:
                    # Only blame the min-trades gate when it actually filtered
                    # EVERY param set — otherwise this claims a root cause that
                    # was never verified.
                    validation_logger.log_result(
                        f"Best {config.metric.value}",
                        f"not measurable (all {n_combinations} param sets below "
                        f"min-trades threshold {adaptive_min_trades})",
                        warning=True,
                    )
                else:
                    validation_logger.log_result(
                        f"Best {config.metric.value}",
                        "not measurable (non-finite optimization metric)",
                        warning=True,
                    )

                return result

            except Exception as e:
                validation_logger.log_result("Layer 1", str(e), False)
                raise RuntimeError(f"Layer 1 optimization failed: {str(e)}")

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
            from ....visualization.generators.phase_generators.optimization_report_generator import (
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
            print(f"DEBUG: Exception caught in _generate_phase_report: {e}")
            print(f"DEBUG: Exception type: {type(e)}")
            traceback.print_exc()
            validation_logger.log_operation(f"Failed to generate Phase 1 report: {str(e)}")
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        return 5.0  # Optimization typically takes ~5 seconds
