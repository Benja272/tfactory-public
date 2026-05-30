"""
Layer 3: Walk-Forward Testing

This layer performs walk-forward testing with intelligent caching for subsequent tests.
Extracted from TesterCore.run_walk_forward_test() lines 687-898.
"""

import traceback
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats

from ....logger_instance import validation_logger
from ...metrics import calculate_performance_metrics
from ...result_types.tester_results import (
    OOSPeriodResult,
    StatisticalTestResult,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from ..base.config_classes import WalkForwardLayerConfig, WindowType
from ..base.execution_context import LayerExecutionContext
from ..base.layer_base import BaseValidationLayer


class WalkForwardLayer(BaseValidationLayer):
    """
    Layer 3: Walk-Forward Testing

    Performs walk-forward testing with intelligent caching for subsequent tests.
    This method performs the actual walk-forward optimization and backtesting
    while populating all caches for efficient reuse in other validation layers.
    """

    def __init__(self):
        super().__init__("Layer 3: Walk-Forward Testing", "layer_3_walk_forward")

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

        print("Running walk-forward test with intelligent caching...")

        # Work with OOS portion of data only (respecting temporal separation)
        boundaries = context.data_boundaries
        oos_data_full = context.get_oos_data()
        data_df = oos_data_full.data  # Use only OOS portion
        n_data = len(data_df)

        validation_logger.log_operation(
            "Walk-forward using OOS data segment",
            f"Using rows [{boundaries['oos_start']}:{boundaries['oos_end']}] ({n_data} rows, {n_data / boundaries['total_rows'] * 100:.1f}% of total)",
        )

        # Initialize caches in context for other layers to use
        memory_cache = context.get_memory_cache()
        memory_cache["_optimization_cache"] = {}
        memory_cache["_backtest_cache"] = {}
        memory_cache["_trade_returns_cache"] = {}
        memory_cache["_oos_trade_returns_cache"] = {}
        memory_cache["_accumulated_returns"] = []
        memory_cache["_signals_cache"] = {}

        oos_results = []
        parameter_stability = []
        current_pos = config.train_size  # Position within OOS data segment
        period_idx = 0

        # Walk-forward loop with caching
        while current_pos + config.min_oos_size <= n_data:
            # Define training window
            if config.window_type == WindowType.FIXED:
                train_start = current_pos - config.train_size
                train_end = current_pos
            else:  # INCREMENTAL
                train_start = 0
                train_end = current_pos

            # Define OOS window
            oos_start = current_pos
            oos_end = min(current_pos + config.step_size, n_data)

            # Split data
            oos_data = data_df.iloc[oos_start:oos_end].copy()

            print(f"Period {period_idx + 1}: Train [{train_start}:{train_end}], OOS [{oos_start}:{oos_end}]")

            # STEP 1: Optimize parameters on training data (CACHE THIS)
            train_ohlc = oos_data_full.slice_by_index(train_start, train_end)
            optimization_result = context.optimizer.optimize(train_ohlc)

            if optimization_result.error is not None:
                raise RuntimeError(f"Optimization failed at period {period_idx + 1}: {optimization_result.error}")

            best_params = optimization_result.best_params
            train_performance = optimization_result.best_metric_value

            # CACHE: Store optimization result
            memory_cache["_optimization_cache"][period_idx] = {
                "best_params": best_params,
                "best_metric_value": train_performance,
                "train_start": train_start,
                "train_end": train_end,
                "oos_start": oos_start,
                "oos_end": oos_end,
                "optimization_result": optimization_result,
            }

            # STEP 2: Run train backtest and extract trades for position sizing cache
            train_signals = optimization_result.best_signals
            train_log_returns = train_ohlc.compute_log_returns()
            train_backtest_list = context.backtester_insample.run_backtest(train_signals, train_log_returns)
            train_backtest = train_backtest_list[0]
            train_detailed = context.backtester_insample.extract_trades([0])[0]

            print(f"   Period {period_idx + 1}: Train backtest extracted {train_detailed.num_trades} trades")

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

            # STEP 3: Test on OOS data (CACHE THIS)
            oos_strategy = context.strategy_class(best_params)
            oos_signals = oos_strategy.generate_signals(oos_data)
            # Create OHLCData object from OOS slice to properly compute log returns
            oos_ohlc = oos_data_full.slice_by_index(oos_start, oos_end)
            oos_log_returns = oos_ohlc.compute_log_returns()
            oos_backtest = context.backtester_oos.run_backtest(oos_signals, oos_log_returns)[0]
            oos_detailed = context.backtester_oos.extract_trades([0])[0]

            # Calculate OOS performance
            if oos_detailed.num_trades > 0:
                trade_returns = oos_detailed.trade_returns
                oos_performance = calculate_performance_metrics(trade_returns, config.metric, "log")
            else:
                warnings.warn(f"No trades generated in OOS period {period_idx + 1}")
                oos_performance = np.nan

            # CACHE: Store OOS results
            cache_key = (period_idx, "oos", str(best_params))
            memory_cache["_backtest_cache"][cache_key] = oos_backtest

            # CACHE: Store OOS trade returns for wf_permutation and position_sizing layers
            if oos_detailed.num_trades > 0:
                memory_cache["_oos_trade_returns_cache"][period_idx] = list(oos_detailed.trade_returns)
            else:
                memory_cache["_oos_trade_returns_cache"][period_idx] = []

            signals_key = (period_idx, "oos", str(best_params))
            memory_cache["_signals_cache"][signals_key] = oos_signals

            # Store results
            oos_results.append(
                OOSPeriodResult(
                    period=period_idx + 1,
                    train_start=train_start,
                    train_end=train_end,
                    oos_start=oos_start,
                    oos_end=oos_end,
                    train_size=train_end - train_start,
                    oos_size=oos_end - oos_start,
                    best_params=best_params,
                    oos_performance=oos_performance,
                    train_performance=train_performance,
                )
            )

            parameter_stability.append(best_params)
            current_pos += config.step_size
            period_idx += 1

        # Mark caching as complete
        memory_cache["_base_walk_forward_complete"] = True

        # Calculate summary statistics
        oos_performances = [r.oos_performance for r in oos_results]
        valid_performances = [x for x in oos_performances if np.isfinite(x)]

        summary_stats = WalkForwardSummaryStats(
            mean_oos_performance=float(np.mean(valid_performances)) if valid_performances else np.nan,
            std_oos_performance=float(np.std(valid_performances)) if len(valid_performances) > 1 else np.nan,
            min_oos_performance=float(np.min(valid_performances)) if valid_performances else np.nan,
            max_oos_performance=float(np.max(valid_performances)) if valid_performances else np.nan,
            positive_periods=sum(1 for x in valid_performances if x > 0),
            total_periods=len(oos_results),
            valid_periods=len(valid_performances),
            nan_periods=len(oos_performances) - len(valid_performances),
        )

        # Statistical tests
        consistency_test = None
        stability_test = None
        trend_test = None

        if len(valid_performances) > 1:
            # Consistency test: H₀: Mean OOS return ≤ 0
            consistency_test_result = stats.ttest_1samp(valid_performances, 0)
            consistency_test = StatisticalTestResult(
                statistic=getattr(consistency_test_result, "statistic", None),
                p_value=getattr(consistency_test_result, "pvalue", None),
                is_significant=getattr(consistency_test_result, "pvalue", 1.0) < config.alpha,
                interpretation="Mean OOS performance significantly > 0"
                if consistency_test_result and getattr(consistency_test_result, "pvalue", 1.0) < config.alpha
                else "No significant positive performance",
            )

            # Stability test
            mid_point = len(valid_performances) // 2
            early_results = valid_performances[:mid_point]
            late_results = valid_performances[mid_point:]

            if len(early_results) > 1 and len(late_results) > 1:
                stability_test_result = stats.levene(early_results, late_results)
                stability_test = StatisticalTestResult(
                    statistic=getattr(stability_test_result, "statistic", None),
                    p_value=getattr(stability_test_result, "pvalue", None),
                    is_significant=getattr(stability_test_result, "pvalue", 1.0) < config.alpha,
                    interpretation="Performance variance is stable over time"
                    if stability_test_result and getattr(stability_test_result, "pvalue", 1.0) >= config.alpha
                    else "Performance variance changes over time",
                )

            # Trend test
            if len(valid_performances) > 2:
                periods = list(range(1, len(valid_performances) + 1))
                trend_test_result = stats.spearmanr(periods, valid_performances)
                trend_test = StatisticalTestResult(
                    statistic=getattr(trend_test_result, "statistic", None) if trend_test_result else None,
                    p_value=getattr(trend_test_result, "pvalue", None),
                    is_significant=getattr(trend_test_result, "pvalue", 1.0) < config.alpha,
                    interpretation=f"{'Positive' if trend_test_result and getattr(trend_test_result, 'statistic', 0) > 0 else 'Negative'} trend in performance over time"
                    if trend_test_result and getattr(trend_test_result, "pvalue", 1.0) < config.alpha
                    else "No significant trend",
                )

        statistical_tests = WalkForwardStatisticalTests(
            consistency_test=consistency_test, stability_test=stability_test, trend_test=trend_test
        )

        # Overall recommendation
        consistency_significant = consistency_test.is_significant if consistency_test else False
        recommendation = "PASS" if consistency_significant else "FAIL"

        print(f"Walk-forward test complete: {len(oos_results)} periods, {len(valid_performances)} valid")
        print(f"Mean OOS performance: {summary_stats.mean_oos_performance:.4f}")
        print(f"Recommendation: {recommendation}")

        result = WalkForwardResults(
            oos_results=oos_results,
            n_periods=len(oos_results),
            window_type=config.window_type.value,
            summary_stats=summary_stats,
            statistical_tests=statistical_tests,
            parameter_stability=parameter_stability,
            recommendation=recommendation,
        )

        # Generate Phase 3 detailed report if enabled and output directory available
        if context.enable_phase_reports and context.output_dir:
            validation_logger.log_operation("Generating Phase 3 report...")
            try:
                report_path = self._generate_phase_report(context, result)
                if report_path:
                    validation_logger.log_operation(f"Phase 3 report generated: {report_path}")
                    result.detailed_report_path = str(report_path)
                else:
                    validation_logger.log_operation("Phase 3 report generation returned None")
            except Exception as e:
                validation_logger.log_operation(f"Phase 3 report generation failed with error: {e}")
                traceback.print_exc()

        return result

    def _generate_phase_report(self, context: LayerExecutionContext, wf_results: WalkForwardResults) -> Optional[Path]:
        """
        Generate detailed Phase 3 walk-forward report.

        Args:
            context: Execution context with strategy info and output directory
            wf_results: Walk-forward results to render

        Returns:
            Path to generated report or None if failed
        """
        try:
            from ....visualization.generators.phase_generators.walk_forward_report_generator import (
                WalkForwardReportGenerator,
            )

            report_generator = WalkForwardReportGenerator()

            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": (
                    f"Phase 3 walk-forward testing ({wf_results.n_periods} periods, {wf_results.window_type} window)"
                ),
                "parameters": wf_results.parameter_stability[-1] if wf_results.parameter_stability else {},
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

        except Exception as e:
            validation_logger.log_operation(f"Failed to generate Phase 3 report: {str(e)}")
            traceback.print_exc()
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        return 30.0  # Walk-forward typically takes ~30 seconds
