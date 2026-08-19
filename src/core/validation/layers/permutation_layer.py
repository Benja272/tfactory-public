"""
Layer 2: In-Sample Permutation Test

This layer performs bar permutation testing to detect overfitting in in-sample optimization.
Extracted from TesterCore.run_bar_permutation_test() lines 900-1049.
"""

import traceback
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from ....logger_instance import validation_logger
from ....simulation import MonteCarloEngine
from ....simulation.resampling import Alternative, resampling_p_value
from ...optimization import compute_adaptive_min_trades
from ...result_types.tester_results import PermutationResults
from ...return_series import ReturnSeriesKind
from ..base.config_classes import PermutationLayerConfig
from ..base.execution_context import LayerExecutionContext
from ..base.layer_base import BaseValidationLayer

# Maximum fraction of permutation iterations allowed to be invalidated by the
# min-trades gate (fully filtered, no valid metric value) before the null
# distribution is considered too degraded to trust.
MAX_INVALID_PERMUTATION_FRACTION = 0.5


class PermutationLayer(BaseValidationLayer):
    """
    Layer 2: In-Sample Permutation Test

    Tests if in-sample optimization performance is due to curve-fitting by
    comparing it against optimization results on permuted (pattern-broken) data.

    Statistical Hypothesis:
    H₀: In-sample optimization performance is due to overfitting/random chance
    H₁: In-sample optimization found genuine patterns in the data
    """

    def __init__(self):
        super().__init__("Layer 2: In-Sample Permutation Test", "layer_2_permutation")

    def _execute_layer(
        self,
        context: LayerExecutionContext,
        config: Optional[PermutationLayerConfig] = None,
        in_sample_performance: Optional[float] = None,
        **layer_params,
    ) -> PermutationResults:
        """
        Execute in-sample permutation test.

        Args:
            context: Shared execution context
            config: Permutation configuration
            in_sample_performance: Performance from Layer 1 optimization
            **layer_params: Additional layer parameters

        Returns:
            PermutationResults with overfitting analysis
        """
        # Use provided config or create default
        if config is None:
            config = PermutationLayerConfig()

        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        # Get in-sample performance from Layer 1 if not provided
        if in_sample_performance is None:
            memory_cache = context.get_memory_cache()
            if "layer_1_optimization" not in memory_cache:
                raise RuntimeError(
                    "Layer 2 requires Layer 1 results. Run Layer 1 first or provide in_sample_performance."
                )

            layer1_result = memory_cache["layer_1_optimization"]
            in_sample_performance = layer1_result.best_performance

        # Compute adaptive minimum trades threshold for permutation Sharpe filtering.
        # Uses max(adaptive_threshold, 50% of Phase 1 best trade count) where
        # adaptive_threshold scales with data period (MIN_TRADES_PER_YEAR × years).
        insample_ohlc = context.get_insample_data()
        adaptive_threshold = compute_adaptive_min_trades(insample_ohlc)

        phase1_best_n_trades = 0
        memory_cache = context.get_memory_cache()
        if "layer_1_optimization" in memory_cache:
            layer1_result = memory_cache["layer_1_optimization"]
            # Try direct fields first (set by updated optimization_layer)
            if hasattr(layer1_result, "best_n_trades") and layer1_result.best_n_trades > 0:
                phase1_best_n_trades = layer1_result.best_n_trades
            else:
                # Fallback: extract from all_results DataFrame
                opt_result = layer1_result.optimization_result
                if opt_result.all_results is not None and "n_trades" in opt_result.all_results.columns:
                    best_idx = opt_result.all_results[opt_result.objective_metric].idxmax()
                    phase1_best_n_trades = int(opt_result.all_results.loc[best_idx, "n_trades"])

        min_trades_threshold = max(adaptive_threshold, phase1_best_n_trades // 2)
        validation_logger.log_operation(
            "Permutation min trades filter",
            f"threshold={min_trades_threshold} (adaptive={adaptive_threshold}, "
            f"phase1_best_n_trades={phase1_best_n_trades}, 50%={phase1_best_n_trades // 2})",
        )

        # Ensure we have a valid performance value
        if in_sample_performance is None:
            raise RuntimeError("Could not obtain valid in-sample performance for permutation test.")

        # Now in_sample_performance is guaranteed to be float, not None
        original_performance = float(in_sample_performance)

        validation_logger.log_progress("Running bar permutation test for overfitting detection...")

        # Get permutation metric (should match the metric used for in-sample optimization)
        permutation_metric = config.metric
        validation_logger.log_operation("In-sample baseline", f"{original_performance:.4f} ({permutation_metric})")

        # Set random seed for reproducibility
        if context.random_state is not None:
            np.random.seed(context.random_state)

        # Step 2: Generate null distribution by optimizing on permuted data
        validation_logger.log_progress(f"Running {config.n_permutations} permutations for null distribution...")

        # Use in-sample data (already fetched above for adaptive threshold)
        validation_logger.log_operation(
            f"Generating {config.n_permutations} permutations from in-sample data",
            f"Using {len(insample_ohlc.data)} rows ({len(insample_ohlc.data) / len(context.data.data) * 100:.1f}% of total dataset)",
        )

        # Generate all permuted datasets at once using vectorized batch processing
        mc_engine = MonteCarloEngine(use_gpu=False)
        permuted_datasets = mc_engine.generate_permutation_batch(
            ohlc_data=insample_ohlc,  # Use in-sample data only
            n_permutations=config.n_permutations,  # Generate ALL permutations at once
            preserve_trend=config.preserve_trend,
            seed=context.random_state,
        )

        if not permuted_datasets or len(permuted_datasets) != config.n_permutations:
            raise RuntimeError(
                f"Expected {config.n_permutations} permutations, got {len(permuted_datasets) if permuted_datasets else 0}"
            )
        validation_logger.log_progress(
            f"Generated {len(permuted_datasets)} permuted datasets, running batch optimizations"
        )
        # Use optimizer's interface for permutation testing
        validation_logger.log_decision(
            "optimization", "permutation_batch", f"{len(permuted_datasets)} permuted datasets"
        )

        permuted_results = []
        failed_permutations = 0

        # Use optimizer interface for permutation testing
        try:
            validation_logger.log_progress(f"Running optimization on {len(permuted_datasets)} permuted datasets")

            # Run optimization on multiple datasets using optimizer interface
            optimization_results = context.optimizer.optimize_multiple(
                permuted_datasets, min_trades_for_metric=min_trades_threshold
            )
            # Extract metric values, filtering for successful optimizations
            for result in optimization_results:
                if result.optimization_success and np.isfinite(result.best_metric_value):
                    permuted_results.append(result.best_metric_value)
                else:
                    # Failed replicate: excluded from the null distribution, never
                    # filled with 0.0 (DG2, registry item 16). NaN is dropped by
                    # resampling_p_value's finite mask and by the nan-aware stats
                    # below; the ATTEMPTED count still includes it via array length.
                    permuted_results.append(np.nan)
                    failed_permutations += 1

            if not permuted_results:
                raise RuntimeError("CRITICAL: No valid permutation results generated")

            # Aggregate per-param-set filtered counts across all permutation iterations
            total_filtered_param_sets = sum(r.n_filtered_by_min_trades for r in optimization_results)
            total_param_sets_evaluated = sum(r.n_evaluations for r in optimization_results)
            iterations_fully_filtered = sum(
                1 for r in optimization_results if r.optimization_success and r.best_metric_value == -np.inf
            )
            validation_logger.log_progress(f"Optimization completed: {len(permuted_results)} results generated")
            validation_logger.log_progress(
                f"Min trades filter (threshold={min_trades_threshold}): "
                f"{total_filtered_param_sets}/{total_param_sets_evaluated} param sets filtered across all iterations, "
                f"{iterations_fully_filtered}/{len(optimization_results)} iterations had ALL param sets filtered"
            )
            if len(optimization_results) == 0:
                raise RuntimeError("CRITICAL: No optimization results generated for permutation test")
            invalid_fraction = failed_permutations / len(optimization_results)
            if invalid_fraction > MAX_INVALID_PERMUTATION_FRACTION:
                warnings.warn(f"High permutation failure rate: {failed_permutations}/{config.n_permutations} failed")

        except Exception as e:
            validation_logger.log_operation("Batch optimization failed", f"falling back to sequential: {e}")
            raise RuntimeError("Multiple optimization failed")

        permuted_results = np.array(permuted_results)

        # Calculate statistics via the single resampling p-value primitive (DG1).
        # Failed replicates (np.nan above) are excluded from n_valid and the
        # denominator, never counted as "better" — p_value can never be 0.0.
        resampling_result = resampling_p_value(
            original_performance, permuted_results, Alternative.GREATER, n_attempted=len(permuted_results)
        )
        p_value = resampling_result.p_value
        validation_logger.log_operation(
            "Resampling p-value",
            f"n_valid={resampling_result.n_valid}, n_attempted={resampling_result.n_attempted}, "
            f"p_min={resampling_result.p_min:.4f}",
        )

        # Effect size (Cohen's d) — nan-aware: failed replicates are excluded.
        permuted_std = np.nanstd(permuted_results)

        # Degenerate-null guard: a near-zero-variance null (permuted_std below a
        # 1e-12 tolerance — exact `== 0` misses floating-point noise like 1e-15,
        # whether from all-zero-filled failed iterations or a uniform successful
        # metric value) or a majority of iterations invalidated by the min-trades
        # gate makes the p-value meaningless — p = (n_better + 1) / (n + 1) can
        # look arbitrarily "significant" for ANY positive finite observed statistic
        # even though the null carries no real information. This must never
        # present as a real PASS.
        degenerate_null = (permuted_std < 1e-12) or (invalid_fraction > MAX_INVALID_PERMUTATION_FRACTION)

        if degenerate_null:
            # A garbage ratio divided by a ~zero std is not a real effect size —
            # it is not computable when the null is degenerate.
            effect_size = float("nan")
        elif permuted_std > 0:
            effect_size = float((original_performance - np.nanmean(permuted_results)) / permuted_std)
        else:
            effect_size = 0.0

        # Confidence interval (nan-aware: failed replicates excluded)
        ci_lower = float(np.nanpercentile(permuted_results, 2.5))
        ci_upper = float(np.nanpercentile(permuted_results, 97.5))

        if degenerate_null:
            warnings.warn(
                f"Degenerate permutation null distribution (invalid_fraction={invalid_fraction:.1%}, "
                f"permuted_std={permuted_std:.6f}): Layer 2 recommendation forced to NOT_VALIDATABLE.",
                UserWarning,
                stacklevel=2,
            )
            is_significant = False
            p_value = float("nan")
            interpretation = (
                f"⚠️ NOT VALIDATABLE: Permutation null distribution is degenerate "
                f"(permuted_std={permuted_std:.6f}, {failed_permutations}/{len(optimization_results)} iterations "
                f"invalid = {invalid_fraction:.1%}). Cannot assess overfitting from this null distribution."
            )
            validation_logger.log_operation(
                "Permutation null distribution DEGENERATE",
                f"invalid_fraction={invalid_fraction:.1%}, permuted_std={permuted_std:.6f} "
                "— Layer 2 recommendation forced to NOT_VALIDATABLE",
                show_in_normal=True,
            )
        else:
            is_significant = p_value < config.alpha

            # Step 3: Interpret results for overfitting detection
            if is_significant:
                interpretation = f"✅ LIKELY GENUINE: In-sample performance ({original_performance:.4f}) significantly outperforms random optimization (p={p_value:.4f})"
            else:
                interpretation = f"⚠️ POSSIBLE OVERFITTING: In-sample performance ({original_performance:.4f}) not significantly better than random (p={p_value:.4f})"

        p_value_display = f"{p_value:.4f}" if np.isfinite(p_value) else "N/A"
        effect_size_display = f"{effect_size:.4f}" if np.isfinite(effect_size) else "N/A"
        validation_logger.log_result("p-value", f"{p_value_display}, Cohen's d = {effect_size_display}")
        validation_logger.log_result("Interpretation", interpretation, is_significant, warning=degenerate_null)

        result = PermutationResults(
            test_statistic=original_performance,
            p_value=p_value,
            confidence_interval=(ci_lower, ci_upper),
            effect_size=effect_size,
            is_significant=is_significant,
            # VALID replicate count (nan-aware effect_size/CI basis); see
            # n_permutations_attempted below for the separate attempted total.
            n_samples=resampling_result.n_valid,
            method=f"in_sample_overfitting_test_{'trend_preserving' if config.preserve_trend else 'full_shuffle'}",
            observed_metric_name=config.metric.value,
            min_trades_threshold=min_trades_threshold,
            n_filtered_param_sets=total_filtered_param_sets,
            iterations_fully_filtered=iterations_fully_filtered,
            recommendation="NOT_VALIDATABLE" if degenerate_null else ("PASS" if is_significant else "FAIL"),
            alpha=config.alpha,
            # RS3/RS4/RS5: best_metric_value is computed by optimization.py from
            # trade_returns_array (optimization.py:404-447) — PER_TRADE today, not
            # IN_MARKET_BARS. Migrating the statistic basis is future scope.
            series_kind=ReturnSeriesKind.PER_TRADE,
            series_label=f"per-trade {config.metric.value}",
            n_permutations_attempted=resampling_result.n_attempted,
        )

        # Generate Phase 2 detailed report if enabled and output directory available
        if context.enable_phase_reports and context.output_dir:
            validation_logger.log_operation("Generating Phase 2 report...")
            try:
                report_path = self._generate_phase_report(context, result)
                if report_path:
                    validation_logger.log_operation(f"Phase 2 report generated: {report_path}")
                    result.detailed_report_path = str(report_path)
                else:
                    validation_logger.log_operation("Phase 2 report generation returned None")
            except Exception as e:
                validation_logger.log_operation(f"Phase 2 report generation failed with error: {e}")
                traceback.print_exc()

        return result

    def _generate_phase_report(
        self, context: LayerExecutionContext, permutation_result: PermutationResults
    ) -> Optional[Path]:
        """
        Generate detailed Phase 2 permutation test report.

        Args:
            context: Execution context with strategy info and output directory
            permutation_result: Results from permutation testing

        Returns:
            Path to generated report or None if failed
        """
        if context.output_dir is None:
            return None

        try:
            from ....visualization.generators.phase_generators.permutation_report_generator import (
                PermutationReportGenerator,
            )

            report_generator = PermutationReportGenerator()

            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": "Phase 2 permutation test — overfitting detection",
                "parameters": {},
            }

            strategy_safe_name = (context.strategy_name or "strategy").replace(" ", "_").lower()
            report_path = context.output_dir / f"{strategy_safe_name}_phase2_permutation.html"

            generated_path = report_generator.generate_phase_report(
                phase_results=permutation_result,
                output_path=report_path,
                strategy_info=strategy_info,
                title=f"{strategy_info['name']} - Phase 2: In-Sample Permutation Test",
            )

            validation_logger.log_operation(f"Generated Phase 2 report: {generated_path.name}")
            return generated_path

        except Exception as e:
            validation_logger.log_operation(f"Failed to generate Phase 2 report: {str(e)}")
            traceback.print_exc()
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Rough estimate: 0.05s per permutation (will be overridden with actual config)
        return 1000 * 0.05  # Default for 1000 permutations
