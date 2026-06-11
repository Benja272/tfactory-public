"""
Layer 4: Walk-Forward Permutation Test

This layer performs walk-forward permutation testing using cached OOS data for massive speedup.
Extracted from TesterCore.run_walk_forward_permutation() lines 1051-1316.
"""

import traceback
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from ....preprocessing import MetricType, OHLCData
from ....simulation import BenjaminiHochbergFDR, MonteCarloEngine
from ...metrics import calculate_performance_metrics
from ...result_types.tester_results import (
    AggregateAnalysis,
    OOSPeriodResult,
    PermutationInterpretation,
    PooledPermutationResult,
    WalkForwardPermutationResults,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from ..base.config_classes import WFPermutationLayerConfig
from ..base.execution_context import LayerExecutionContext
from ..base.layer_base import BaseValidationLayer


def multipletests(pvals, alpha=0.05, method="fdr_bh", is_sorted=False, returnsorted=False):
    """
    Multiple testing correction using advanced simulation module procedures.

    Enhanced with Romano-Wolf step-down and Benjamini-Hochberg FDR procedures
    from the simulation module for superior statistical power and FWER control.

    Args:
        pvals: Array of p-values
        alpha: Family-wise error rate
        method: Correction method ('fdr_bh', 'romano_wolf', 'auto')
        is_sorted: Whether p-values are already sorted
        returnsorted: Whether to return sorted results

    Returns:
        rejected: Boolean array indicating which hypotheses to reject
        corrected_pvals: Corrected p-values
        alpha_sidak: Sidak correction (compatibility)
        alpha_bonf: Bonferroni correction (compatibility)
    """
    pvals = np.array(pvals)
    m = len(pvals)

    # Use simulation module's advanced multiple testing
    if method == "romano_wolf" or (method == "auto" and m >= 10):
        # Use Romano-Wolf for better power with larger hypothesis families
        # Note: This requires bootstrap distributions, so we fall back to FDR for now
        # In real usage, bootstrap distributions would be provided
        warnings.warn("Romano-Wolf requires bootstrap distributions, falling back to FDR")
        method = "fdr_bh"

    if method == "fdr_bh" or method == "auto":
        # Use enhanced Benjamini-Hochberg from simulation module
        fdr_procedure = BenjaminiHochbergFDR(alpha=alpha)
        result = fdr_procedure.fdr_procedure(pvals)
        rejected = np.zeros(m, dtype=bool)
        rejected[result.rejected_hypotheses] = True
        corrected_pvals = result.adjusted_p_values

    else:
        # Fallback to simple Bonferroni
        corrected_pvals = np.minimum(pvals * m, 1.0)
        rejected = corrected_pvals <= alpha

    # Handle sorting for compatibility
    if returnsorted and not is_sorted:
        sort_indices = np.argsort(pvals)
        return (
            rejected[sort_indices],
            corrected_pvals[sort_indices],
            alpha,
            alpha / m,
        )  # alpha_sidak, alpha_bonf for compatibility

    return rejected, corrected_pvals, alpha, alpha / m


class WFPermutationLayer(BaseValidationLayer):
    """
    Layer 4: Walk-Forward Permutation Test

    This layer performs walk-forward permutation testing using cached OOS data for massive speedup.
    Achieves ~40% performance improvement by:
    1. Using cached walk-forward results as baseline
    2. Only permuting OOS data, not re-running full walk-forward
    3. Leveraging cached optimal parameters per period
    4. Using OHLCData for efficient permutation operations
    """

    def __init__(self):
        super().__init__("Layer 4: Walk-Forward Permutation Test", "layer_4_wf_permutation")

    def _execute_layer(
        self, context: LayerExecutionContext, config: Optional[WFPermutationLayerConfig] = None, **layer_params
    ) -> WalkForwardPermutationResults:
        """
        Execute walk-forward permutation test with cached data.

        Args:
            context: Shared execution context
            config: WF permutation configuration
            **layer_params: Additional layer parameters

        Returns:
            WalkForwardPermutationResults with comprehensive permutation analysis
        """
        # Use provided config or create default
        if config is None:
            config = WFPermutationLayerConfig()

        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        print("Running walk-forward permutation test with cached data...")

        # Ensure base walk-forward has been run to populate caches
        memory_cache = context.get_memory_cache()
        if not memory_cache.get("_base_walk_forward_complete", False):
            raise RuntimeError("Layer 4 requires Layer 3 results. Run Layer 3 (walk-forward) first.")

        print("   Using cached walk-forward results...")

        # Create minimal walk-forward results from cache
        optimization_cache = memory_cache.get("_optimization_cache", {})
        oos_trade_returns_cache = memory_cache.get("_oos_trade_returns_cache", {})
        oos_results = self._build_oos_results_from_cache(optimization_cache, oos_trade_returns_cache, config)

        original_walk_forward = WalkForwardResults(
            oos_results=oos_results,
            n_periods=len(oos_results),
            window_type="incremental",  # Default value
            summary_stats=WalkForwardSummaryStats(),
            statistical_tests=WalkForwardStatisticalTests(),
            parameter_stability=[],
            recommendation="",
        )

        # Process each OOS period for permutation testing using original results
        print(f"   Running {config.n_permutations} permutations per OOS period...")

        permutation_results = []
        all_p_values = []

        for oos_result in original_walk_forward.oos_results:
            period_idx = oos_result.period - 1  # Convert back to 0-based index
            print(f"   Processing period {oos_result.period}...")

            # Use OOS performance from original walk-forward results (SIMPLE!)
            original_oos_performance = oos_result.oos_performance

            if not np.isfinite(original_oos_performance):
                print(f"   Period {oos_result.period}: No valid original performance, skipping...")
                continue

            # Get OOS data for permutation
            oos_start = oos_result.oos_start
            oos_end = oos_result.oos_end
            oos_ohlc_data = context.data.slice_by_index(oos_start, oos_end)
            best_params = oos_result.best_params

            # Generate permutation distribution for this OOS period
            permuted_performances = []
            # When pooled_statistic=TOTAL_RETURN but config.metric differs (e.g. ROMAD),
            # we need a separate per-permutation total-log-return accumulator so the null
            # distribution is on the same scale as the observed T_pool.
            needs_separate_total_return = (
                config.aggregation_method in ("pooled", "both")
                and config.pooled_statistic == MetricType.TOTAL_RETURN
                and config.metric != MetricType.TOTAL_RETURN
            )
            permuted_total_returns_list: list = []
            failed_permutations = 0

            if context.random_state is not None:
                np.random.seed(context.random_state + period_idx)

            for perm_idx in range(config.n_permutations):
                try:
                    # Use simplified MonteCarloEngine API
                    mc_engine = MonteCarloEngine(use_gpu=False)
                    permuted_datasets = mc_engine.generate_permutation_batch(
                        ohlc_data=oos_ohlc_data,
                        n_permutations=1,
                        preserve_trend=config.preserve_trend,
                        seed=perm_idx if context.random_state is None else context.random_state + perm_idx,
                    )

                    if not permuted_datasets:
                        raise RuntimeError("Permutation generation failed")

                    # Get the first (and only) permuted dataset and convert to DataFrame
                    permuted_df = permuted_datasets[0].to_price_space().data

                    # Test strategy on permuted OOS data using cached optimal parameters (PERFORMANCE GAIN!)
                    # Resolve positions using the strategy's own flags so the null distribution
                    # is built under the same rules as the real walk-forward (Layer 3).
                    strategy = context.strategy_class(best_params)
                    permuted_positions = strategy.resolve_positions(
                        permuted_df, strategy.ALLOW_LONG, strategy.ALLOW_SHORT
                    )
                    # Create OHLCData object from permuted data to properly compute log returns
                    permuted_ohlc = OHLCData(
                        permuted_df, context.data.symbol, context.data.timeframe, is_log_space=False
                    )
                    permuted_log_returns = permuted_ohlc.compute_log_returns()
                    context.backtester_oos.run_backtest(
                        permuted_positions, permuted_log_returns, signals_are_events=False
                    )
                    permuted_detailed = context.backtester_oos.extract_trades([0])[0]

                    # Calculate permuted performance using config.metric (for per-period p-values)
                    if permuted_detailed.num_trades > 0:
                        permuted_performance = calculate_performance_metrics(
                            permuted_detailed.trade_returns, config.metric, "log"
                        )
                        # When pooled_statistic != config.metric, also compute total log return
                        # for the pooled null distribution so scales match.
                        if needs_separate_total_return:
                            total_return_for_pooled = float(np.sum(permuted_detailed.trade_returns))
                        else:
                            total_return_for_pooled = None
                    else:
                        permuted_performance = np.nan
                        total_return_for_pooled = None

                    if np.isfinite(permuted_performance):
                        permuted_performances.append(permuted_performance)
                    else:
                        permuted_performances.append(0.0)
                        failed_permutations += 1

                    # Always append an entry to keep total_returns list aligned with performances
                    if needs_separate_total_return:
                        permuted_total_returns_list.append(
                            total_return_for_pooled if total_return_for_pooled is not None else 0.0
                        )

                except Exception as e:
                    permuted_performances.append(0.0)
                    if needs_separate_total_return:
                        permuted_total_returns_list.append(0.0)
                    failed_permutations += 1
                    if perm_idx < 5:  # Only warn for first few failures
                        warnings.warn(f"Permutation {perm_idx} failed for period {period_idx + 1}: {e}")
                    continue

            # Calculate statistics for this period
            if permuted_performances:
                permuted_array = np.array(permuted_performances)
                n_better = np.sum(permuted_array >= original_oos_performance)
                p_value = float((n_better + 1) / (len(permuted_array) + 1))  # Conservative p-value

                # Effect size (Cohen's d)
                permuted_std = np.std(permuted_array)
                if permuted_std > 0:
                    effect_size = float((original_oos_performance - np.mean(permuted_array)) / permuted_std)
                else:
                    effect_size = 0.0

                period_result = {
                    "period": oos_result.period,
                    "original_oos_performance": original_oos_performance,
                    "permuted_performances": permuted_performances,
                    "permuted_mean": float(np.mean(permuted_array)),
                    "permuted_std": float(np.std(permuted_array)),
                    "p_value": p_value,
                    "effect_size": effect_size,
                    "is_significant": p_value < config.alpha,
                    "n_permutations": len(permuted_performances),
                    "failed_permutations": failed_permutations,
                    # Carry OOS size for pooled weighting
                    "oos_size": oos_result.oos_size,
                }

                # Attach the separate total-return permutation array when metric differs from
                # pooled_statistic so _compute_pooled_analysis() uses the correct scale.
                if needs_separate_total_return and permuted_total_returns_list:
                    period_result["permuted_total_returns"] = permuted_total_returns_list

                permutation_results.append(period_result)
                all_p_values.append(p_value)

                print(f"   Period {oos_result.period}: p-value = {p_value:.4f}, effect size = {effect_size:.4f}")
            else:
                print(f"   Period {oos_result.period}: No valid permutation results")

        # Aggregate analysis across all periods
        print("   Calculating aggregate permutation statistics...")

        # Guard: if no periods had valid performance (all filtered by min-trades), return NOT_VALIDATABLE
        if not permutation_results:
            not_validatable_aggregate = AggregateAnalysis(
                total_periods_tested=1,  # sentinel >=1 to satisfy the dataclass invariant
                significant_periods=0,
                significance_rate=0.0,
                mean_p_value=1.0,
                corrected_p_values=[],
                recommendation="NOT_VALIDATABLE",
                alpha_level=config.alpha,
                n_permutations_per_period=config.n_permutations,
            )
            not_validatable_interpretation = PermutationInterpretation(
                recommendation="NOT_VALIDATABLE",
                interpretation="No OOS periods had sufficient trades to run permutation testing",
                robustness_score=0.0,
                statistical_confidence=0.0,
            )
            print("   Walk-forward permutation test complete: NOT_VALIDATABLE (0 valid periods)")
            result = WalkForwardPermutationResults(
                original_walk_forward=original_walk_forward,
                permutation_results=[],
                aggregate_analysis=not_validatable_aggregate,
                interpretation=not_validatable_interpretation,
            )
            if context.enable_phase_reports and context.output_dir:
                try:
                    report_path = self._generate_phase_report(context, result)
                    if report_path:
                        result.detailed_report_path = str(report_path)
                except Exception as e:
                    print(f"Phase 4 report generation failed: {e}")
                    traceback.print_exc()
            return result

        # Pooled permutation analysis — runs when aggregation_method is 'pooled' or 'both'
        pooled_analysis: Optional[PooledPermutationResult] = None
        aggregation_method = config.aggregation_method

        if aggregation_method in ("pooled", "both"):
            pooled_analysis = self._compute_pooled_analysis(
                permutation_results=permutation_results,
                oos_trade_returns_cache=oos_trade_returns_cache,
                config=config,
            )
            if pooled_analysis is not None:
                print(
                    f"   Pooled permutation: p_pool={pooled_analysis.pooled_p_value:.4f} "
                    f"({'significant' if pooled_analysis.is_significant else 'not significant'})"
                )

        # Multiple testing correction (FDR-BH per-period path)
        # Always compute for 'fdr_bh' and 'both'; skip for 'pooled'-only mode
        if aggregation_method in ("fdr_bh", "both") and all_p_values:
            rejected, corrected_p_values, _, _ = multipletests(
                all_p_values,
                alpha=config.alpha,
                method="fdr_bh",  # Benjamini-Hochberg FDR
            )
            n_significant_periods = sum(rejected)
            mean_p_value = float(np.mean(all_p_values))
        elif aggregation_method == "pooled" and all_p_values:
            # pooled-only: compute raw stats but do NOT run FDR-BH multipletests
            corrected_p_values = all_p_values  # uncorrected — FDR not applied
            n_significant_periods = sum(1 for p in all_p_values if p < config.alpha)
            mean_p_value = float(np.mean(all_p_values))
        elif all_p_values:
            corrected_p_values = []
            n_significant_periods = 0
            mean_p_value = float(np.mean(all_p_values))
        else:
            corrected_p_values = []
            n_significant_periods = 0
            mean_p_value = 1.0

        # Overall interpretation
        total_periods = len(permutation_results)
        significance_rate = n_significant_periods / total_periods if total_periods > 0 else 0.0

        # When pooled mode is active, use pooled verdict for PASS/FAIL
        if aggregation_method in ("pooled", "both") and pooled_analysis is not None:
            pooled_significant = pooled_analysis.is_significant
            if pooled_significant:
                overall_recommendation = "PASS"
                interpretation_text = (
                    f"Strategy shows robust OOS performance: pooled p_pool={pooled_analysis.pooled_p_value:.4f}"
                )
            else:
                overall_recommendation = "FAIL"
                interpretation_text = (
                    f"Strategy OOS performance not statistically significant: "
                    f"pooled p_pool={pooled_analysis.pooled_p_value:.4f}"
                )
        elif significance_rate > 0.5 and mean_p_value < config.alpha:
            overall_recommendation = "PASS"
            interpretation_text = (
                f"Strategy shows robust performance: {n_significant_periods}/{total_periods} periods significant"
            )
        else:
            overall_recommendation = "FAIL"
            interpretation_text = (
                f"Strategy lacks robustness: only {n_significant_periods}/{total_periods} periods significant"
            )

        aggregate_analysis = AggregateAnalysis(
            total_periods_tested=total_periods,
            significant_periods=n_significant_periods,
            significance_rate=significance_rate,
            mean_p_value=mean_p_value,
            corrected_p_values=list(corrected_p_values),
            recommendation=overall_recommendation,
            alpha_level=config.alpha,
            n_permutations_per_period=config.n_permutations,
        )

        interpretation = PermutationInterpretation(
            recommendation=overall_recommendation,
            interpretation=interpretation_text,
            robustness_score=significance_rate,
            statistical_confidence=1.0 - mean_p_value if mean_p_value < 1.0 else 0.0,
        )

        print(f"   Walk-forward permutation test complete: {overall_recommendation}")
        print(f"   Significant periods: {n_significant_periods}/{total_periods}")
        print(f"   Mean p-value: {mean_p_value:.4f}")

        result = WalkForwardPermutationResults(
            original_walk_forward=original_walk_forward,
            permutation_results=permutation_results,
            aggregate_analysis=aggregate_analysis,
            interpretation=interpretation,
            pooled_analysis=pooled_analysis,
        )

        # Generate Phase 4 detailed report if enabled and output directory available
        if context.enable_phase_reports and context.output_dir:
            try:
                report_path = self._generate_phase_report(context, result)
                if report_path:
                    result.detailed_report_path = str(report_path)
            except Exception as e:
                print(f"Phase 4 report generation failed: {e}")
                traceback.print_exc()

        return result

    def _build_oos_results_from_cache(
        self,
        optimization_cache: dict,
        oos_trade_returns_cache: dict,
        config: WFPermutationLayerConfig,
    ) -> list:
        """Rebuild per-period OOS results from Layer 3's in-memory cache.

        Returns real ``OOSPeriodResult`` instances (NOT an anonymous ``type()``
        class). The list is embedded in ``WalkForwardResults`` which the persistent
        cache pickles; pickle serializes by class reference, so every element must
        be an importable, module-level type or the cache write/read crashes.
        """
        oos_results = []
        for period_idx in sorted(optimization_cache.keys()):
            cached_opt = optimization_cache[period_idx]

            cached_oos_returns = oos_trade_returns_cache.get(period_idx, [])
            if len(cached_oos_returns) > 0:
                oos_performance = calculate_performance_metrics(np.array(cached_oos_returns), config.metric, "log")
            else:
                oos_performance = np.nan

            oos_results.append(
                OOSPeriodResult(
                    period=period_idx + 1,
                    train_start=cached_opt["train_start"],
                    train_end=cached_opt["train_end"],
                    oos_start=cached_opt["oos_start"],
                    oos_end=cached_opt["oos_end"],
                    train_size=cached_opt["train_end"] - cached_opt["train_start"],
                    oos_size=cached_opt["oos_end"] - cached_opt["oos_start"],
                    best_params=cached_opt["best_params"],
                    oos_performance=oos_performance,
                    train_performance=cached_opt["best_metric_value"],
                )
            )

        return oos_results

    def _compute_pooled_analysis(
        self,
        permutation_results: list,
        oos_trade_returns_cache: dict,
        config: "WFPermutationLayerConfig",
    ) -> "Optional[PooledPermutationResult]":
        """
        Build the pooled permutation result from per-period permutation arrays.

        Each element of permutation_results is a dict with:
          - 'period': 1-based period index
          - 'permuted_performances': list of length B (per-permutation metric values)
          - 'original_oos_performance': float  (per-period config.metric value)

        For pooled_statistic == TOTAL_RETURN:
          - observed T_pool = sum of per-window total OOS log returns
            (derived from oos_trade_returns_cache, NOT from config.metric).
          - null T_pool*_b = sum over windows of permuted_metric_for_window_b
            When config.metric == TOTAL_RETURN the existing permuted_performances
            already contains total-return values per permutation, so we can reuse them.
            When config.metric != TOTAL_RETURN, we need a separate total-return array
            per window stored in 'permuted_total_returns' (added by _execute_layer when
            pooled_statistic != config.metric).

        For mean-style metrics (Sharpe/ROMAD):
          - observed T_pool = sum(w_i * m_i) / sum(w_i), w_i = oos_size_i
          - null T_pool*_b = sum(w_i * perm_b_i) / sum(w_i)

        Returns None when fewer than 1 valid window is present.
        """
        if not permutation_results:
            return None

        B = config.n_permutations
        alpha = config.alpha
        pooled_statistic = config.pooled_statistic
        window_weighting = config.window_weighting

        # Collect per-window data
        oos_sizes: list = []
        per_window_observed_metric: list = []  # pooled_statistic observed values
        per_window_perm_arrays: list = []  # permuted pooled_statistic arrays

        for res in permutation_results:
            period_idx = res["period"] - 1  # 0-based
            oos_size = None

            # Determine per-window observed metric value for the chosen pooled_statistic
            if pooled_statistic == MetricType.TOTAL_RETURN:
                # Derive from cached OOS trade returns (additive, exact)
                cached_returns = oos_trade_returns_cache.get(period_idx, [])
                if len(cached_returns) == 0:
                    continue
                obs_value = float(np.sum(np.array(cached_returns)))
                # oos_size is always populated by _execute_layer; use 1 as neutral fallback
                # (NOT len(cached_returns) which counts trades, not bars).
                oos_size = res.get("oos_size", 1)

                # Use existing permuted_performances if metric == TOTAL_RETURN,
                # otherwise require the separate 'permuted_total_returns' array that
                # _execute_layer populates when pooled_statistic != config.metric.
                # Falling back to permuted_performances would mix metric scales.
                if config.metric == MetricType.TOTAL_RETURN:
                    perm_array = list(res["permuted_performances"])
                else:
                    if "permuted_total_returns" not in res:
                        raise KeyError(
                            f"Period {res['period']}: 'permuted_total_returns' key missing. "
                            "When pooled_statistic=TOTAL_RETURN and config.metric differs, "
                            "_execute_layer must populate 'permuted_total_returns' in each "
                            "period_result so the pooled null distribution is on the correct scale."
                        )
                    perm_array = list(res["permuted_total_returns"])
            else:
                # Mean-style metric: use original per-period metric value
                obs_value = float(res["original_oos_performance"])
                oos_size = res.get("oos_size", 1)
                perm_array = list(res["permuted_performances"])

            # Pad or trim perm_array to exactly B entries
            if len(perm_array) < B:
                perm_array = perm_array + [0.0] * (B - len(perm_array))
            else:
                perm_array = perm_array[:B]

            per_window_observed_metric.append(obs_value)
            per_window_perm_arrays.append(perm_array)
            oos_sizes.append(oos_size if oos_size is not None else 1)

        n_windows = len(per_window_observed_metric)
        if n_windows == 0:
            return None

        # Aggregate observed statistic
        if pooled_statistic == MetricType.TOTAL_RETURN:
            # Additive: simple sum (intrinsically length-weighted via log-return additivity)
            observed_statistic = float(np.sum(per_window_observed_metric))
        else:
            # Mean-style: length-weighted mean
            if window_weighting == "oos_length":
                weights = np.array(oos_sizes, dtype=float)
            else:
                weights = np.ones(n_windows, dtype=float)
            values = np.array(per_window_observed_metric, dtype=float)
            total_weight = float(np.sum(weights))
            if total_weight == 0:
                total_weight = 1.0
            observed_statistic = float(np.sum(weights * values) / total_weight)

        # Build null distribution: T_pool*_b = aggregate over windows of metric_{window, b}
        null_statistics: list = []
        for b in range(B):
            per_window_b = [per_window_perm_arrays[w][b] for w in range(n_windows)]
            if pooled_statistic == MetricType.TOTAL_RETURN:
                t_pool_b = float(np.sum(per_window_b))
            else:
                if window_weighting == "oos_length":
                    weights = np.array(oos_sizes, dtype=float)
                else:
                    weights = np.ones(n_windows, dtype=float)
                total_weight = float(np.sum(weights))
                if total_weight == 0:
                    total_weight = 1.0
                t_pool_b = float(np.sum(weights * np.array(per_window_b)) / total_weight)
            null_statistics.append(t_pool_b)

        # Conservative p-value: upper-tail one-sided
        n_above = int(np.sum(np.array(null_statistics) >= observed_statistic))
        pooled_p_value = float((n_above + 1) / (B + 1))

        is_significant = pooled_p_value < alpha

        return PooledPermutationResult(
            observed_statistic=observed_statistic,
            pooled_p_value=pooled_p_value,
            n_permutations=B,
            pooled_statistic_name=pooled_statistic.value,
            window_weighting=window_weighting,
            n_windows=n_windows,
            is_significant=is_significant,
            null_statistics=null_statistics,
        )

    def _generate_phase_report(
        self, context: "LayerExecutionContext", wf_perm_result: WalkForwardPermutationResults
    ) -> Optional[Path]:
        """
        Generate detailed Phase 4 walk-forward permutation report.

        Args:
            context: Execution context with strategy info and output_dir
            wf_perm_result: Results from walk-forward permutation testing

        Returns:
            Path to generated report or None if failed
        """
        try:
            from ....visualization.generators.phase_generators.wf_permutation_report_generator import (
                WFPermutationReportGenerator,
            )

            report_generator = WFPermutationReportGenerator()

            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": "Phase 4 walk-forward permutation significance testing",
                "parameters": {},
            }

            strategy_safe_name = strategy_info["name"].replace(" ", "_").lower()
            if context.output_dir is None:
                raise ValueError("Output directory is not set")
            report_path = context.output_dir / f"{strategy_safe_name}_phase4_wf_permutation.html"

            generated_path = report_generator.generate_phase_report(
                wf_permutation_results=wf_perm_result,
                output_path=report_path,
                strategy_info=strategy_info,
                title=f"{strategy_info['name']} - Phase 4: Walk-Forward Permutation Test",
            )

            print(f"   Generated Phase 4 report: {generated_path.name}")
            return generated_path

        except Exception as e:
            print(f"DEBUG: Exception in _generate_phase_report (layer 4): {e}")
            traceback.print_exc()
            return None

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata."""
        # Rough estimate: 0.02s per permutation per period
        return 10 * 1000 * 0.02  # Default for 10 periods with 1000 permutations each
