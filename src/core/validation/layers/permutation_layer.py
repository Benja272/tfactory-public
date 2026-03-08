"""
Layer 2: In-Sample Permutation Test

This layer performs bar permutation testing to detect overfitting in in-sample optimization.
Extracted from TesterCore.run_bar_permutation_test() lines 900-1049.
"""

import numpy as np
import warnings
from typing import Optional

from ..base.layer_base import BaseValidationLayer
from ..base.execution_context import LayerExecutionContext
from ..base.config_classes import PermutationLayerConfig
from ....logger_instance import validation_logger
from ...result_types.tester_results import PermutationResults
from ....simulation import MonteCarloEngine
from ...optimization import MIN_TRADES_FOR_SHARPE, compute_adaptive_min_trades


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
        **layer_params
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
            if 'layer_1_optimization' not in memory_cache:
                raise RuntimeError("Layer 2 requires Layer 1 results. Run Layer 1 first or provide in_sample_performance.")

            layer1_result = memory_cache['layer_1_optimization']
            in_sample_performance = layer1_result.best_performance

        # Compute adaptive minimum trades threshold for permutation Sharpe filtering.
        # Uses max(adaptive_threshold, 50% of Phase 1 best trade count) where
        # adaptive_threshold scales with data period (MIN_TRADES_PER_YEAR × years).
        insample_ohlc = context.get_insample_data()
        adaptive_threshold = compute_adaptive_min_trades(insample_ohlc)

        phase1_best_n_trades = 0
        memory_cache = context.get_memory_cache()
        if 'layer_1_optimization' in memory_cache:
            layer1_result = memory_cache['layer_1_optimization']
            # Try direct fields first (set by updated optimization_layer)
            if hasattr(layer1_result, 'best_n_trades') and layer1_result.best_n_trades > 0:
                phase1_best_n_trades = layer1_result.best_n_trades
            else:
                # Fallback: extract from all_results DataFrame
                opt_result = layer1_result.optimization_result
                if opt_result.all_results is not None and 'n_trades' in opt_result.all_results.columns:
                    best_idx = opt_result.all_results[opt_result.objective_metric].idxmax()
                    phase1_best_n_trades = int(opt_result.all_results.loc[best_idx, 'n_trades'])

        min_trades_threshold = max(adaptive_threshold, phase1_best_n_trades // 2)
        validation_logger.log_operation(
            "Permutation min trades filter",
            f"threshold={min_trades_threshold} (adaptive={adaptive_threshold}, "
            f"phase1_best_n_trades={phase1_best_n_trades}, 50%={phase1_best_n_trades // 2})"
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
            f"Using {len(insample_ohlc.data)} rows ({len(insample_ohlc.data)/len(context.data.data)*100:.1f}% of total dataset)"
        )
        
        # Generate all permuted datasets at once using vectorized batch processing  
        mc_engine = MonteCarloEngine(use_gpu=False)
        permuted_datasets = mc_engine.generate_permutation_batch(
            ohlc_data=insample_ohlc,  # Use in-sample data only
            n_permutations=config.n_permutations,  # Generate ALL permutations at once
            preserve_trend=config.preserve_trend,
            seed=context.random_state
        )
        
        if not permuted_datasets or len(permuted_datasets) != config.n_permutations:
            raise RuntimeError(f"Expected {config.n_permutations} permutations, got {len(permuted_datasets) if permuted_datasets else 0}")
        validation_logger.log_progress(f"Generated {len(permuted_datasets)} permuted datasets, running batch optimizations")
        # Use optimizer's interface for permutation testing
        validation_logger.log_decision("optimization", "permutation_batch", f"{len(permuted_datasets)} permuted datasets")
        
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
                    permuted_results.append(0.0)
                    failed_permutations += 1
            
            if not permuted_results:
                raise RuntimeError("CRITICAL: No valid permutation results generated")

            # Aggregate per-param-set filtered counts across all permutation iterations
            total_filtered_param_sets = sum(r.n_filtered_by_min_trades for r in optimization_results)
            total_param_sets_evaluated = sum(r.n_evaluations for r in optimization_results)
            iterations_fully_filtered = sum(
                1 for r in optimization_results
                if r.optimization_success and r.best_metric_value == -np.inf
            )
            validation_logger.log_progress(
                f"Optimization completed: {len(permuted_results)} results generated"
            )
            validation_logger.log_progress(
                f"Min trades filter (threshold={min_trades_threshold}): "
                f"{total_filtered_param_sets}/{total_param_sets_evaluated} param sets filtered across all iterations, "
                f"{iterations_fully_filtered}/{len(optimization_results)} iterations had ALL param sets filtered"
            )
            if failed_permutations > config.n_permutations * 0.5:
                warnings.warn(f"High permutation failure rate: {failed_permutations}/{config.n_permutations} failed")
            
        except Exception as e:
            validation_logger.log_operation("Batch optimization failed", f"falling back to sequential: {e}")
            raise RuntimeError("Multiple optimization failed")
        
        permuted_results = np.array(permuted_results)
        
        # Calculate statistics
        n_better = np.sum(permuted_results >= original_performance)
        p_value = float((n_better + 1) / (len(permuted_results) + 1))  # Conservative p-value
        
        # Effect size (Cohen's d)
        permuted_std = np.std(permuted_results)
        if permuted_std > 0:
            effect_size = float((original_performance - np.mean(permuted_results)) / permuted_std)
        else:
            effect_size = 0.0
        
        # Confidence interval
        ci_lower = float(np.percentile(permuted_results, 2.5))
        ci_upper = float(np.percentile(permuted_results, 97.5))
        
        is_significant = p_value < config.alpha
        
        # Step 3: Interpret results for overfitting detection
        if is_significant:
            interpretation = f"✅ LIKELY GENUINE: In-sample performance ({original_performance:.4f}) significantly outperforms random optimization (p={p_value:.4f})"
        else:
            interpretation = f"⚠️ POSSIBLE OVERFITTING: In-sample performance ({original_performance:.4f}) not significantly better than random (p={p_value:.4f})"
        
        validation_logger.log_result("p-value", f"{p_value:.4f}, Cohen's d = {effect_size:.4f}")
        validation_logger.log_result("Interpretation", interpretation, is_significant)
        
        result = PermutationResults(
            test_statistic=original_performance,
            p_value=p_value,
            confidence_interval=(ci_lower, ci_upper),
            effect_size=effect_size,
            is_significant=is_significant,
            n_samples=len(permuted_results),
            method=f"in_sample_overfitting_test_{'trend_preserving' if config.preserve_trend else 'full_shuffle'}"
        )
        
        return result
    
    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Rough estimate: 0.05s per permutation (will be overridden with actual config)
        return 1000 * 0.05  # Default for 1000 permutations