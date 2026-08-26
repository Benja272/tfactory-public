"""
Layer 4: Walk-Forward Permutation Test

Every OOS window is re-scored under a null in which the window's own bar
movements are permuted while its parameters stay fixed. P4a made the null
replicates and the observed run share one set of mechanics:

* the permutation basis sits on the LAST TRAINING bar, so the train->OOS
  transition is itself permuted and the boundary bar is scored on both sides
  (registry item 19, `DG5`);
* every replicate is prepended REAL, unpermuted warm-up bars as indicator
  context — never scored, never permuted — so a null trades the same bars the
  observed run traded instead of starting cold (registry item 11, `DG4`);
* each `(window, replicate)` pair draws its own permutation from a seed
  DERIVED statelessly from `(random_state, period_idx, perm_idx)`, so two
  equal-length windows no longer share one index array (registry item 17,
  `DG6`);
* both p-values come from the single `resampling_p_value` primitive over the
  VALID replicate count; a replicate that fails is excluded and never filled
  with 0.0 (`DG1`, `DG2`, follow-up F6).

Scoring is on `ALL_BARS` throughout (registry item 20/RS4): the observed side
is Layer 3's cached `Backtester.net_bar_returns()` output (C2/D2) and the null
side is the same accessor on a PRIVATE `Backtester`, so the pipeline's shared
matrix cache is never replaced. The autocorrelation pre-flight ladder runs on
the observed `IN_MARKET_BARS` series (RS6) before any permutation is drawn.
"""

import traceback
import warnings
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ....preprocessing import MetricType, OHLCData
from ....simulation import BenjaminiHochbergFDR, MonteCarloEngine
from ....simulation.autocorr_detection import AutocorrelationGate, AutocorrLadderDecision, AutocorrTier
from ....simulation.resampling import Alternative, resampling_p_value
from ...backtest import Backtester
from ...metrics import calculate_performance_metrics
from ...result_types.tester_results import (
    AggregateAnalysis,
    OOSPeriodResult,
    PermutationInterpretation,
    WalkForwardPermutationResults,
    WalkForwardResults,
    WalkForwardStatisticalTests,
    WalkForwardSummaryStats,
)
from ...return_series import ReturnSeriesKind, ReturnSeriesProducer
from ..base.config_classes import WalkForwardLayerConfig, WFPermutationLayerConfig
from ..base.execution_context import LayerExecutionContext
from ..base.layer_base import BaseValidationLayer
from ..results.wf_permutation_results import (
    OOSWindowArtifact,
    PooledOOSPermutationResult,
    WindowNullResult,
    WindowRefusalReason,
)

COMPOSITE_NULL_DECLARATION = "edge OR intra-window non-exchangeability"
"""What rejecting the Layer 4 null actually licenses. Permuting bar movements
within a window breaks edge AND any serial structure the window carried, so a
rejection is evidence for the disjunction, not for edge alone."""

MAX_INVALID_REPLICATE_FRACTION = 0.5
"""Attrition floor: ONE half of the Layer 2 analog of
`MAX_INVALID_PERMUTATION_FRACTION` (the other is `MIN_NULL_STATISTIC_STD`,
Layer 2's zero-variance half — a null can lose no draws at all and still be
unusable).

When more than this fraction of a window's ATTEMPTED replicates fail, the
surviving null is too thin to place the observation in, and the window is
reported NOT_VALIDATABLE instead of carrying a confident-looking p-value. The
Phipson-Smyth denominator already widens `p_min` as replicates fail, but it
cannot say that the null it widened is no longer a usable reference
distribution — that is what this floor is for."""

MIN_NULL_STATISTIC_STD = 1e-12
"""Degenerate-null tolerance, the other half of the Layer 2 analog.

`permutation_layer.py` refuses a null whose replicate statistics have
effectively no spread, because `p = (n_better + 1) / (n_valid + 1)` then looks
arbitrarily significant for ANY observed value while the null carries no
information at all. An exact `== 0` test would miss floating-point noise like
1e-15, so the comparison is against this tolerance."""

LOWER_IS_BETTER_METRICS = frozenset({MetricType.MAX_DRAWDOWN})
"""Metrics whose GOOD direction is down. The Layer 4 permutation test counts
`null >= observed` (`Alternative.GREATER`), so one of these would invert the
test: a strategy with the deepest drawdown in the family would score the
smallest p-value. Refused explicitly rather than silently reported inverted."""

UNREPRODUCIBLE_METRICS = {
    MetricType.ROMAD_CAR: (
        "calculate_performance_metrics does not forward use_permutations to the romad_car branch, so the metric "
        "re-enters the UNSEEDED Vince Monte Carlo drawdown: the observed statistic and every replicate would each "
        "be scored against a different random sample, and no p-value derived from them is reproducible from this "
        "layer's seed. It also inherits the open F7-c CAGR-horizon defect. metrics.py is outside this change's "
        "manifest, so the metric is refused rather than silently scored"
    )
}
"""Metrics this layer refuses because scoring them is not reproducible.

Rejected here, on the CONFIGURATION the layer runs with, rather than in
`WFPermutationLayerConfig` itself: the config is a plain dataclass whose fields
`_execute_layer` also overwrites from `**layer_params`, so a `__post_init__`
guard would be bypassed by exactly the path a caller is most likely to use.
The Monkey layer refuses the same metric for the same reason (P5, Benjamin
2026-08-25); this is that precedent applied to Layer 4."""


class ReplicateAlignmentError(RuntimeError):
    """A window's scored slice does not match its declared shape.

    This is a Layer 4 invariant violation — a bug in the slicing arithmetic,
    never a property of the data — so it must escape the replicate loop's
    failure accounting instead of being tallied as one more failed replicate.
    """


def _allowed_metric_names() -> List[str]:
    """Metric names a Layer 4 guard may legitimately recommend.

    Both refusals print this list, so neither can suggest a metric the other
    one rejects — the lower-is-better guard used to recommend ROMAD_CAR."""
    return sorted(m.name for m in MetricType if m not in LOWER_IS_BETTER_METRICS and m not in UNREPRODUCIBLE_METRICS)


def derive_permutation_seed(random_state: int, period_idx: int, perm_idx: int) -> int:
    """Seed for one `(window, replicate)` permutation draw — pure and stateless.

    `SeedSequence.spawn()` MUTATES its parent's `n_children_spawned`, so seeds
    derived lazily through it become a function of CALL ORDER (the P5 lesson:
    running a subset of replicates then produced a different null than running
    all of them). Passing `spawn_key` to the constructor derives the same child
    without touching any shared state, so `derive(root, w, b)` replays exactly
    however it is reached.

    Args:
        random_state: The run's root seed.
        period_idx: 0-based walk-forward window index.
        perm_idx: 0-based replicate index within that window.

    Returns:
        A seed in `[0, 2**32)`, the domain `np.random.seed` accepts.
    """
    sequence = np.random.SeedSequence(entropy=int(random_state), spawn_key=(int(period_idx), int(perm_idx)))
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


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

        self._reject_unreproducible_metric(config.metric, "WFPermutationLayerConfig.metric")
        self._reject_unreproducible_metric(config.pooled_statistic, "WFPermutationLayerConfig.pooled_statistic")
        self._reject_lower_is_better(config.metric, "WFPermutationLayerConfig.metric")
        if config.aggregation_method in ("pooled", "both"):
            self._reject_lower_is_better(config.pooled_statistic, "WFPermutationLayerConfig.pooled_statistic")

        print("Running walk-forward permutation test with cached data...")

        # Ensure base walk-forward has been run to populate caches
        memory_cache = context.get_memory_cache()
        if not memory_cache.get("_base_walk_forward_complete", False):
            raise RuntimeError("Layer 4 requires Layer 3 results. Run Layer 3 (walk-forward) first.")

        print("   Using cached walk-forward results...")

        # C2/RS4: the observed side is Layer 3's ALL_BARS bar-return cache, not
        # the PER_TRADE cache Layer 4 used to score against.
        artifacts = self.build_window_artifacts(context)
        optimization_cache = memory_cache.get("_optimization_cache", {})
        observed_bar_returns_cache = {a.period - 1: a.observed_bar_returns for a in artifacts}
        oos_results = self._build_oos_results_from_cache(optimization_cache, observed_bar_returns_cache, config)

        # W6: this embedded copy is a Layer 4 VIEW of Layer 3's windows, not
        # Layer 3's own result. Its `oos_performance` values are recomputed
        # under `WFPermutationLayerConfig.metric` — the metric this layer's
        # p-values are about — so they will differ from the numbers Layer 3
        # reported whenever the two layers are configured with different
        # metrics (the defaults are ROMAD in both, so they usually agree).
        # Comparing them across layers is only meaningful metric-for-metric.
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

        # When pooled_statistic=TOTAL_RETURN but config.metric differs (e.g. ROMAD),
        # a separate per-replicate total-log-return accumulator keeps the pooled
        # null distribution on the same scale as the observed T_pool.
        needs_separate_total_return = (
            config.aggregation_method in ("pooled", "both")
            and config.pooled_statistic == MetricType.TOTAL_RETURN
            and config.metric != MetricType.TOTAL_RETURN
        )
        root_seed = self._resolve_seed(context)
        oos_data = context.get_oos_data()
        # P5's `_matrix_cache` lesson: replicate scoring must NOT run on the
        # pipeline's own backtester — every other layer and the report still
        # read the single-strategy cache Layer 3 left there.
        backtester = self.private_backtester(context)
        engine = MonteCarloEngine(use_gpu=False)

        for artifact in artifacts:
            print(f"   Processing period {artifact.period}...")
            window_result = self._run_window(
                context=context,
                config=config,
                artifact=artifact,
                oos_data=oos_data,
                backtester=backtester,
                engine=engine,
                root_seed=root_seed,
                needs_separate_total_return=needs_separate_total_return,
            )
            if window_result is None:
                print(f"   Period {artifact.period}: No valid original performance, skipping...")
                continue

            permutation_results.append(self._period_report(window_result, config))
            if window_result.p_value is not None:
                all_p_values.append(window_result.p_value.p_value)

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
        pooled_analysis: Optional[PooledOOSPermutationResult] = None
        aggregation_method = config.aggregation_method

        if aggregation_method in ("pooled", "both"):
            pooled_analysis = self._compute_pooled_analysis(
                permutation_results=permutation_results,
                observed_bar_returns_cache=observed_bar_returns_cache,
                config=config,
            )
            if pooled_analysis is not None:
                print(
                    f"   Pooled permutation: p_pool={pooled_analysis.pooled_p_value:.4f} "
                    f"({'significant' if pooled_analysis.is_significant else 'not significant'})"
                )

        # Multiple testing correction (FDR-BH per-period path)
        # Always compute for 'fdr_bh' and 'both'; skip for 'pooled'-only mode
        # Whether a multiplicity correction was actually RUN. Only the FDR-BH
        # path applies one; the pooled path reuses the raw p-values under a
        # variable that merely happens to be named `corrected_p_values`.
        correction_applied = False
        if aggregation_method in ("fdr_bh", "both") and all_p_values:
            rejected, corrected_p_values, _, _ = multipletests(
                all_p_values,
                alpha=config.alpha,
                method="fdr_bh",  # Benjamini-Hochberg FDR
            )
            n_significant_periods = sum(rejected)
            mean_p_value = float(np.mean(all_p_values))
            correction_applied = True
        elif aggregation_method == "pooled" and all_p_values:
            # pooled-only: compute raw stats but do NOT run FDR-BH multipletests
            corrected_p_values = all_p_values  # uncorrected — FDR not applied
            n_significant_periods = sum(1 for p in all_p_values if p <= config.alpha)
            mean_p_value = float(np.mean(all_p_values))
        elif all_p_values:
            corrected_p_values = []
            n_significant_periods = 0
            mean_p_value = float(np.mean(all_p_values))
        else:
            corrected_p_values = []
            n_significant_periods = 0
            mean_p_value = 1.0

        # Every corrected value travels on the window it belongs to. The
        # correction runs over the VALIDATABLE windows only, so indexing the
        # corrected list positionally against `permutation_results` hands a
        # refused window the next window's corrected p-value.
        self._attach_corrected_p_values(permutation_results, corrected_p_values, correction_applied)

        # Overall interpretation. A window that reports no p-value carries no
        # evidence either way, so it never divides into the significance rate —
        # counts are over the windows in each tier, and the refused ones are
        # reported separately instead of inflating a denominator.
        total_periods = len(permutation_results)
        n_validatable = len(all_p_values)
        n_refused = total_periods - n_validatable
        significance_rate = n_significant_periods / n_validatable if n_validatable > 0 else 0.0

        if n_validatable == 0 and pooled_analysis is None:
            overall_recommendation = "NOT_VALIDATABLE"
            interpretation_text = (
                f"No OOS window could be tested: all {total_periods} windows were refused "
                "(autocorrelation pre-flight ladder, DG8, or replicate attrition)"
            )
        # When pooled mode is active, use pooled verdict for PASS/FAIL
        elif aggregation_method in ("pooled", "both") and pooled_analysis is not None:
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
                f"Strategy shows robust performance: {n_significant_periods}/{n_validatable} "
                f"validatable windows significant ({n_refused} of {total_periods} windows refused, untested)"
            )
        else:
            overall_recommendation = "FAIL"
            interpretation_text = (
                f"Strategy lacks robustness: only {n_significant_periods}/{n_validatable} "
                f"validatable windows significant ({n_refused} of {total_periods} windows refused, untested)"
            )

        aggregate_analysis = AggregateAnalysis(
            # Windows that actually ran the test. A refused window was never
            # tested, so counting it here would make `significant_periods /
            # total_periods_tested` disagree with `significance_rate`. The
            # sentinel keeps the dataclass's positivity invariant when nothing
            # was testable at all (the recommendation is NOT_VALIDATABLE then).
            total_periods_tested=n_validatable if n_validatable > 0 else 1,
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
        print(f"   Significant periods: {n_significant_periods}/{n_validatable} validatable ({n_refused} refused)")
        print(f"   Mean p-value: {mean_p_value:.4f}")

        result = WalkForwardPermutationResults(
            original_walk_forward=original_walk_forward,
            permutation_results=permutation_results,
            aggregate_analysis=aggregate_analysis,
            interpretation=interpretation,
            pooled_analysis=pooled_analysis,
            # RS3/RS5 (registry item 20): Layer 4 scores calendar-time bars now,
            # not per-trade returns, and the report must say so.
            series_kind=ReturnSeriesKind.ALL_BARS,
            series_label="all-bars (calendar time, flat bars included)",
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

    # ------------------------------------------------------------------
    # Window artifacts (4a.5) and the shared scoring path (4a.1/4a.7/4a.8)
    # ------------------------------------------------------------------

    @staticmethod
    def _reject_lower_is_better(metric: MetricType, field_name: str) -> None:
        """Refuse a metric whose good direction is DOWN.

        The window and pooled nulls are both scored with `Alternative.GREATER`.
        Handed a lower-is-better metric, that comparison does not weaken — it
        REVERSES, so the worst window in the family collects the smallest
        p-value. There is no honest number to report here, only a raise.
        """
        if metric in LOWER_IS_BETTER_METRICS:
            raise ValueError(
                f"{field_name}={metric.name} is a lower-is-better metric, but the Layer 4 "
                f"permutation test counts null >= observed (upper tail). Using it would "
                f"INVERT the test: the deepest-drawdown window would look the most "
                f"significant. Choose an upper-tail metric "
                f"({', '.join(_allowed_metric_names())}) "
                f"or add an explicit lower-tail path before testing {metric.name}."
            )

    @staticmethod
    def _reject_unreproducible_metric(metric: MetricType, field_name: str) -> None:
        """Refuse a metric whose value is not reproducible from the layer's seed.

        A permutation test's whole claim is that the observed statistic and its
        null draws were scored the same way. A criterion that re-enters an
        unseeded Monte Carlo breaks that at the root: rerunning the layer with
        the identical seed produces a different p-value.

        Both configured metrics are checked, whatever `aggregation_method` is
        set to. `pooled_statistic` is consumed by this layer alone, so a value
        that could only ever produce an irreproducible number is refused at
        configuration time rather than when the aggregation mode happens to
        reach it.
        """
        if metric in UNREPRODUCIBLE_METRICS:
            raise ValueError(
                f"{field_name}={metric.name} ({metric.value}) is not an allowed Layer 4 metric: "
                f"{UNREPRODUCIBLE_METRICS[metric]}. Use one of {_allowed_metric_names()}."
            )

    @staticmethod
    def _attach_corrected_p_values(permutation_results: list, corrected_p_values, correction_applied: bool) -> None:
        """Write each corrected p-value onto the window record it belongs to.

        The multiplicity correction is computed over the windows that produced
        a p-value, so its output is SHORTER than the window list whenever a
        window was refused. Zipping it positionally against the full list was
        off by one from the first refusal onwards, which showed the refused
        window the NEXT window's corrected value and left the last window with
        none. The record carries its own value instead, and a refused window
        carries `None` — there is nothing to correct.

        `correction_applied` decides whether ANYTHING is stamped at all.
        `WindowNullResult.corrected_p_value` documents itself as the
        multiplicity-corrected p-value, and in pooled mode no correction is
        run: the layer reuses the raw values, so publishing them on that field
        would put an uncorrected number under a corrected name. Pooled mode
        leaves every window's field `None`.
        """
        if not correction_applied:
            for res in permutation_results:
                res["corrected_p_value"] = None
                res["window_result"] = replace(res["window_result"], corrected_p_value=None)
            return

        validatable = [res for res in permutation_results if res["p_value"] is not None]
        corrected = [float(value) for value in corrected_p_values]
        if corrected and len(corrected) != len(validatable):
            raise ValueError(
                f"multiple-testing correction returned {len(corrected)} values for "
                f"{len(validatable)} windows carrying a p-value — the correction and the "
                "window list have drifted apart"
            )

        for res in permutation_results:
            res["corrected_p_value"] = None
        for res, value in zip(validatable, corrected):
            res["corrected_p_value"] = value
        for res in permutation_results:
            res["window_result"] = replace(res["window_result"], corrected_p_value=res["corrected_p_value"])

    @staticmethod
    def _resolve_walk_forward_config(context: LayerExecutionContext) -> WalkForwardLayerConfig:
        """The Layer 3 configuration whose warm-up and direction flags produced
        the cached windows.

        `_optimization_cache` carries neither `warmup_bars` nor the direction
        flags, and `walk_forward_layer.py` is outside this phase's manifest, so
        it cannot be made to. `LayerExecutionContext.walk_forward_config` is
        the carrier: the orchestrator publishes the instance it runs Layer 3
        with, and that instance is authoritative here. It is still `None` when
        Layer 3 was driven directly rather than through the orchestrator, and
        the orchestrator's own default is then reconstructed — which is exactly
        what a default pipeline run used. `_run_window` verifies the choice by
        replaying the observed window and comparing it against Layer 3's cache,
        so a wrong warm-up fails loudly instead of quietly desynchronising the
        null from the observation.
        """
        carried = context.walk_forward_config
        if carried is None:
            return WalkForwardLayerConfig()
        if not isinstance(carried, WalkForwardLayerConfig):
            raise TypeError(
                f"context.walk_forward_config must be a WalkForwardLayerConfig, got {type(carried).__name__}"
            )
        return carried

    @staticmethod
    def _resolve_seed(context: LayerExecutionContext) -> int:
        """The root seed every permutation is derived from, always a real number.

        When the context carries no `random_state`, one is drawn ONCE from OS
        entropy so the derivation stays reproducible WITHIN the run (P5's
        lesson: a `None` root made two windows silently share a stream).
        """
        if context.random_state is not None:
            return int(context.random_state)
        return int(np.random.SeedSequence().entropy) % (2**32)

    @staticmethod
    def private_backtester(context: LayerExecutionContext) -> Backtester:
        """A PRIVATE backtester carrying the pipeline's exact cost configuration.

        Replicates must be charged the same costs as the observed run, so the
        cost fields are cloned from the pipeline's own OOS backtester. It must
        NOT be that object: every replicate replaces the instance's matrix
        cache, and the report plus Layer 5 still read the single-strategy cache
        Layer 3 left there.
        """
        source = context.backtester_oos if context.backtester_oos is not None else context.backtester_insample
        if source is None:
            raise ValueError(
                "WFPermutationLayer needs a Backtester on the execution context "
                "(backtester_oos or backtester_insample); both are None"
            )
        return Backtester(
            initial_capital=source.initial_capital,
            estimated_trade_size_pct=source.estimated_trade_size_pct,
            slippage=source.slippage,
            commission=source.commission,
            commission_type=source.commission_type,
            fixed_cost_per_trade=source.fixed_cost_per_trade,
            dynamic_stepping=source.dynamic_stepping,
        )

    def build_window_artifacts(self, context: LayerExecutionContext) -> List[OOSWindowArtifact]:
        """Turn Layer 3's caches into typed `OOSWindowArtifact`s (4a.5)."""
        memory_cache = context.get_memory_cache()
        optimization_cache = memory_cache.get("_optimization_cache", {})
        bar_returns_cache = memory_cache.get("_oos_bar_returns_cache")
        if not bar_returns_cache:
            raise RuntimeError(
                "Layer 4 scores ALL_BARS and needs Layer 3's `_oos_bar_returns_cache` "
                "(C2/D2: Backtester.net_bar_returns output). Run Layer 3 with "
                "WalkForwardLayerConfig.cache_oos_bar_returns=True."
            )
        wf_config = self._resolve_walk_forward_config(context)
        # Layer 3 signals "this window is not validatable" (below
        # `min_trades_per_oos_period`, or no trades at all) by caching an EMPTY
        # trade-return list for it — its own comment calls that the marker
        # downstream layers skip on. Layer 4 scores ALL_BARS now, and the
        # bar-return cache is written for those windows too, so the marker has
        # to be read explicitly or Layer 3's filter would stop reaching here.
        trade_returns_cache = memory_cache.get("_oos_trade_returns_cache", {})

        artifacts: List[OOSWindowArtifact] = []
        for period_idx in sorted(optimization_cache.keys()):
            if len(trade_returns_cache.get(period_idx, [])) == 0:
                continue
            cached = optimization_cache[period_idx]
            best_params = cached["best_params"]
            strategy = context.strategy_class(best_params)
            oos_start = cached["oos_start"]
            artifacts.append(
                OOSWindowArtifact(
                    period=period_idx + 1,
                    train_start=cached["train_start"],
                    train_end=cached["train_end"],
                    oos_start=oos_start,
                    oos_end=cached["oos_end"],
                    # Same clamp Layer 3 applies: a window near the series origin
                    # cannot be given more context than exists before it.
                    warmup_bars=min(oos_start, wf_config.warmup_bars),
                    best_params=best_params,
                    allow_long=(wf_config.allow_long if wf_config.allow_long is not None else strategy.ALLOW_LONG),
                    allow_short=(wf_config.allow_short if wf_config.allow_short is not None else strategy.ALLOW_SHORT),
                    observed_bar_returns=np.asarray(bar_returns_cache.get(period_idx, []), dtype=np.float64),
                )
            )
        return artifacts

    @staticmethod
    def observed_frame(oos_data: OHLCData, artifact: OOSWindowArtifact) -> OHLCData:
        """The real, unpermuted bars the observed run was scored over."""
        lead = 1 if artifact.has_boundary_carry else 0
        return oos_data.slice_by_index(artifact.oos_start - artifact.warmup_bars - lead, artifact.oos_end)

    @staticmethod
    def replicate_frame(
        oos_data: OHLCData,
        artifact: OOSWindowArtifact,
        engine: MonteCarloEngine,
        period_idx: int,
        perm_idx: int,
        random_state: int,
        preserve_trend: bool = False,
        autocorr_decision: Optional[AutocorrLadderDecision] = None,
    ) -> OHLCData:
        """One null replicate's bars: REAL warm-up ++ permuted window.

        The permutation source starts at the BASIS bar — the last training bar
        `oos_start - 1` whenever the window has one (`DG5`). `OHLCData`'s
        permutation keeps bar 0 of its input fixed and permutes the movements
        after it, so putting the basis there makes the change INTO `oos_start`
        the first permuted change, exactly as registry item 19 requires. Bars
        before the basis are spliced back in verbatim: they are indicator
        context, never evidence (`DG4`).
        """
        carry = artifact.has_boundary_carry
        basis = artifact.oos_start - 1 if carry else artifact.oos_start
        prefix_start = artifact.oos_start - artifact.warmup_bars - (1 if carry else 0)

        permuted = engine.generate_permutation_batch(
            ohlc_data=oos_data.slice_by_index(basis, artifact.oos_end),
            n_permutations=1,
            preserve_trend=preserve_trend,
            seed=derive_permutation_seed(random_state, period_idx, perm_idx),
            autocorr_decision=autocorr_decision,
        )
        if not permuted:
            raise RuntimeError(f"Permutation generation returned nothing for period {artifact.period}")
        # The engine always emits log space; bring it back to the space the
        # strategy is fed everywhere else in the pipeline.
        window = permuted[0] if oos_data.is_log_space else permuted[0].to_price_space()

        prefix = oos_data.slice_by_index(prefix_start, basis).data
        frame = pd.concat([prefix, window.data]) if len(prefix) else window.data
        return OHLCData(frame, oos_data.symbol, oos_data.timeframe, is_log_space=oos_data.is_log_space)

    @staticmethod
    def score_frame(
        strategy_class: type,
        artifact: OOSWindowArtifact,
        window: OHLCData,
        backtester: Backtester,
    ) -> NDArray[np.float64]:
        """Score one window (observed or null) and return its ALL_BARS returns.

        Mirrors Layer 3's own OOS scoring bar for bar: positions are resolved
        over the warm-up plus window range, the scored slice is extended back by
        the one decided-position bar Contract A executes at `oos_start` (P1's
        boundary carry), and the bar returns come from the D2 accessor — never
        from a second copy of `position * log_return - cost` (C2).
        """
        lead = 1 if artifact.has_boundary_carry else 0
        strategy = strategy_class(artifact.best_params)
        positions = strategy.resolve_positions(window.data.iloc[lead:], artifact.allow_long, artifact.allow_short)
        scored_positions = positions.iloc[artifact.warmup_bars - lead :]

        n_returns = artifact.oos_size + 1 if lead else artifact.oos_size - 1
        if n_returns <= 0:
            # `iloc[-0:]` is the WHOLE series, not an empty one, so a one-bar
            # window with no boundary carry would silently score its warm-up
            # prefix as if it were the window. There is no scorable bar here:
            # without a carry, bar `oos_start` has no decided position, which
            # leaves nothing at all in a one-bar window.
            raise ReplicateAlignmentError(
                f"Period {artifact.period}: oos_size={artifact.oos_size} with no boundary carry leaves "
                f"{n_returns} scorable bars — the window is too short to score on either side"
            )
        scored_returns = window.compute_log_returns().iloc[-n_returns:]
        if len(scored_positions) != artifact.oos_size + lead:
            raise ReplicateAlignmentError(
                f"Period {artifact.period}: scored {len(scored_positions)} positions, "
                f"expected {artifact.oos_size + lead} — window slicing is out of alignment"
            )

        backtester.run_backtest(scored_positions, scored_returns, signals_are_events=False)
        # Drop the leading (always-flat, unscored) boundary bar so the series
        # covers exactly [oos_start, oos_end) with bar oos_start's return kept.
        return backtester.net_bar_returns(0)[lead:]

    def _run_window(
        self,
        context: LayerExecutionContext,
        config: WFPermutationLayerConfig,
        artifact: OOSWindowArtifact,
        oos_data: OHLCData,
        backtester: Backtester,
        engine: MonteCarloEngine,
        root_seed: int,
        needs_separate_total_return: bool,
    ) -> Optional[WindowNullResult]:
        """Build one window's null distribution and its p-value.

        Returns None when the window carries no valid observed statistic (Layer 3
        already marked it not validatable).
        """
        self._reject_unreproducible_metric(config.metric, "WFPermutationLayerConfig.metric")
        self._reject_lower_is_better(config.metric, "WFPermutationLayerConfig.metric")
        period_idx = artifact.period - 1
        n_attempted = config.n_permutations
        if artifact.observed_bar_returns.size == 0:
            return None
        # `use_permutations=False` on EVERY metric evaluation in this layer.
        # The permutation-based branch routes the drawdown of ROMAD and
        # MAX_DRAWDOWN through `vince_drawdown_risk`, which draws from the
        # UNSEEDED global RNG: the criterion of a seeded permutation test would
        # then be a random variable of its own, and the observed statistic and
        # its null draws would each be scored against a different sample.
        observed_statistic = float(
            calculate_performance_metrics(artifact.observed_bar_returns, config.metric, "log", use_permutations=False)
        )
        if not np.isfinite(observed_statistic):
            return None

        # Replay the OBSERVED window through the very path the replicates take.
        # This is the symmetry guarantee (DG4): if the two disagree, the null is
        # being compared against a differently-scored observation.
        replayed = self.score_frame(
            context.strategy_class, artifact, self.observed_frame(oos_data, artifact), backtester
        )
        self._verify_observed_symmetry(artifact, replayed)

        # RS6/DG8: the pre-flight ladder is defined on IN_MARKET_BARS, and the
        # observed run is the series whose serial structure decides whether a
        # plain permutation is legal at all.
        decision = AutocorrelationGate.evaluate(
            ReturnSeriesProducer.from_backtest(backtester, 0, ReturnSeriesKind.IN_MARKET_BARS),
            significance_level=config.alpha,
        )

        null_statistics = np.full(n_attempted, np.nan, dtype=np.float64)
        null_total_returns = np.full(n_attempted, np.nan, dtype=np.float64) if needs_separate_total_return else None

        if decision.tier is AutocorrTier.NOT_VALIDATABLE:
            print(
                f"   Period {artifact.period}: autocorrelation pre-flight refused the window "
                f"(NOT_VALIDATABLE) — no permutation run, no p-value reported"
            )
            return WindowNullResult(
                artifact=artifact,
                observed_statistic=observed_statistic,
                null_statistics=null_statistics,
                null_total_returns=null_total_returns,
                p_value=None,
                autocorr_decision=decision,
                series_kind=ReturnSeriesKind.ALL_BARS,
                failed_replicates=0,
                degenerate_replicates=0,
                refusal_reason=WindowRefusalReason.AUTOCORRELATION_PREFLIGHT,
            )

        failed = 0
        degenerate = 0
        for perm_idx in range(n_attempted):
            try:
                replicate = self.replicate_frame(
                    oos_data,
                    artifact,
                    engine,
                    period_idx=period_idx,
                    perm_idx=perm_idx,
                    random_state=root_seed,
                    preserve_trend=config.preserve_trend,
                    autocorr_decision=decision,
                )
                bar_returns = self.score_frame(context.strategy_class, artifact, replicate, backtester)
            except ReplicateAlignmentError:
                # A broken window shape is a bug in THIS layer, not a replicate
                # the data refused. Counting it as one more failure would turn
                # a systematic defect into a silently thinner null.
                raise
            except Exception as error:
                failed += 1
                if perm_idx < 5:  # Only warn for the first few failures
                    warnings.warn(f"Permutation {perm_idx} failed for period {artifact.period}: {error}")
                continue

            statistic = float(calculate_performance_metrics(bar_returns, config.metric, "log", use_permutations=False))
            if np.isfinite(statistic):
                null_statistics[perm_idx] = statistic
            else:
                degenerate += 1
            if null_total_returns is not None:
                null_total_returns[perm_idx] = float(np.sum(bar_returns))

        # Attrition floor (the Layer 2 analog): a null that lost more than half
        # its draws is no longer a usable reference distribution, whatever the
        # Phipson-Smyth denominator would print.
        n_valid = int(np.sum(np.isfinite(null_statistics)))
        invalid_fraction = 1.0 - (n_valid / n_attempted) if n_attempted else 1.0
        if invalid_fraction > MAX_INVALID_REPLICATE_FRACTION:
            print(
                f"   Period {artifact.period}: only {n_valid}/{n_attempted} replicates survived "
                f"({invalid_fraction:.0%} lost, floor is {MAX_INVALID_REPLICATE_FRACTION:.0%}) — "
                f"NOT_VALIDATABLE, no p-value reported"
            )
            return WindowNullResult(
                artifact=artifact,
                observed_statistic=observed_statistic,
                null_statistics=null_statistics,
                null_total_returns=null_total_returns,
                p_value=None,
                autocorr_decision=decision,
                series_kind=ReturnSeriesKind.ALL_BARS,
                failed_replicates=failed,
                degenerate_replicates=degenerate,
                refusal_reason=WindowRefusalReason.REPLICATE_ATTRITION,
            )

        # The OTHER half of the Layer 2 analog (`permutation_layer.py`'s
        # `degenerate_null`): replicates can all survive, all be finite, and
        # still carry no information — every one of them landing on the same
        # value. `p = (n_better + 1) / (n_valid + 1)` then reports `p_min` for
        # any observation above that value, which reads as a strong rejection
        # off a null that could not have distinguished anything.
        null_std = float(np.std(null_statistics[np.isfinite(null_statistics)])) if n_valid else 0.0
        if null_std < MIN_NULL_STATISTIC_STD:
            print(
                f"   Period {artifact.period}: the {n_valid} surviving replicates have no spread "
                f"(std={null_std:.3e} < {MIN_NULL_STATISTIC_STD:.0e}) — the null carries no information, "
                f"NOT_VALIDATABLE, no p-value reported"
            )
            return WindowNullResult(
                artifact=artifact,
                observed_statistic=observed_statistic,
                null_statistics=null_statistics,
                null_total_returns=null_total_returns,
                p_value=None,
                autocorr_decision=decision,
                series_kind=ReturnSeriesKind.ALL_BARS,
                failed_replicates=failed,
                degenerate_replicates=degenerate,
                refusal_reason=WindowRefusalReason.DEGENERATE_NULL,
            )

        p_value = resampling_p_value(observed_statistic, null_statistics, Alternative.GREATER, n_attempted=n_attempted)
        print(
            f"   Period {artifact.period}: p-value = {p_value.p_value:.4f} "
            f"(p_min={p_value.p_min:.4f}, {p_value.n_valid}/{n_attempted} valid, "
            f"ladder={decision.tier.value})"
        )
        return WindowNullResult(
            artifact=artifact,
            observed_statistic=observed_statistic,
            null_statistics=null_statistics,
            null_total_returns=null_total_returns,
            p_value=p_value,
            autocorr_decision=decision,
            series_kind=ReturnSeriesKind.ALL_BARS,
            failed_replicates=failed,
            degenerate_replicates=degenerate,
        )

    @staticmethod
    def _verify_observed_symmetry(artifact: OOSWindowArtifact, replayed: NDArray[np.float64]) -> None:
        """Fail loudly when the replicate scoring path does not reproduce Layer 3."""
        cached = artifact.observed_bar_returns
        if replayed.shape == cached.shape and np.allclose(replayed, cached, rtol=0.0, atol=1e-10):
            return
        detail = (
            f"max abs diff {float(np.max(np.abs(replayed - cached))):.3e}"
            if replayed.shape == cached.shape
            else f"length {replayed.shape} vs cached {cached.shape}"
        )
        raise RuntimeError(
            f"Period {artifact.period}: replaying the OBSERVED window through Layer 4's "
            f"replicate scoring path did not reproduce Layer 3's cached ALL_BARS series "
            f"({detail}). The null would then be compared against a differently-scored "
            f"observation, which is exactly the asymmetry DG4 forbids. The usual cause is "
            f"a warm-up mismatch: Layer 4 resolved warmup_bars={artifact.warmup_bars}; attach "
            f"the WalkForwardLayerConfig Layer 3 actually ran with to the execution context "
            f"as `walk_forward_config`."
        )

    @staticmethod
    def _period_report(window: WindowNullResult, config: WFPermutationLayerConfig) -> dict:
        """The report-facing per-period record.

        The dict SHAPE is deliberately preserved (the phase-4 generator reads it
        by key and P11 will type it), but the P4a evidence travels inside it as
        typed objects, not as re-derived strings.
        """
        valid = window.null_statistics[np.isfinite(window.null_statistics)]
        p_value = window.p_value
        effect_size = 0.0
        if valid.size and float(np.std(valid)) > 0:
            effect_size = float((window.observed_statistic - float(np.mean(valid))) / float(np.std(valid)))

        report = {
            "period": window.artifact.period,
            "original_oos_performance": window.observed_statistic,
            "permuted_performances": list(window.null_statistics),
            "permuted_mean": float(np.mean(valid)) if valid.size else float("nan"),
            "permuted_std": float(np.std(valid)) if valid.size else float("nan"),
            "p_value": p_value.p_value if p_value is not None else None,
            "p_min": p_value.p_min if p_value is not None else None,
            # Filled in by `_attach_corrected_p_values` once the family of
            # windows is known; None for a window that reports no p-value.
            "corrected_p_value": None,
            "refusal_reason": window.refusal_reason,
            "effect_size": effect_size,
            # `p <= alpha`, not `<`. A `(b+1)/(B+1)` p-value lives on a lattice,
            # and `src/simulation/calibration/tiers.py` certifies an EXACT attained
            # level only when `alpha*(B+1)` is an integer — i.e. only when the
            # lattice point sitting ON alpha rejects. Discarding it attained one
            # step below nominal and disagreed with the FDR path, which already
            # rejects at `<=` (`romano_wolf.py`).
            "is_significant": bool(p_value is not None and p_value.p_value <= config.alpha),
            "n_permutations": len(window.null_statistics),
            "n_valid_permutations": p_value.n_valid if p_value is not None else 0,
            "failed_permutations": window.failed_replicates,
            "degenerate_permutations": window.degenerate_replicates,
            # Carry OOS size for pooled weighting
            "oos_size": window.artifact.oos_size,
            "series_kind": window.series_kind,
            "autocorr_decision": window.autocorr_decision,
            "autocorr_tier": window.autocorr_decision.tier.value,
            "composite_null_declaration": COMPOSITE_NULL_DECLARATION,
            "window_result": window,
        }
        if window.null_total_returns is not None:
            report["permuted_total_returns"] = list(window.null_total_returns)
        return report

    def _build_oos_results_from_cache(
        self,
        optimization_cache: dict,
        oos_returns_cache: dict,
        config: WFPermutationLayerConfig,
    ) -> list:
        """Rebuild per-period OOS results from Layer 3's in-memory cache.

        `oos_returns_cache` maps `period_idx` to the window's observed return
        series. Layer 4 feeds it the ALL_BARS bar-return cache (C2/registry item
        20); an empty entry still means "not validatable" and yields NaN.

        W6: `oos_performance` is recomputed under `WFPermutationLayerConfig`'s
        metric, NOT under the metric Layer 3 reported with. These rows are the
        comparison basis for THIS layer's p-values, so they must be on this
        layer's scale; read them alongside Layer 3's own result metric-for-
        metric rather than as the same number.

        Returns real ``OOSPeriodResult`` instances (NOT an anonymous ``type()``
        class). The list is embedded in ``WalkForwardResults`` which the persistent
        cache pickles; pickle serializes by class reference, so every element must
        be an importable, module-level type or the cache write/read crashes.
        """
        oos_results = []
        for period_idx in sorted(optimization_cache.keys()):
            cached_opt = optimization_cache[period_idx]

            cached_oos_returns = oos_returns_cache.get(period_idx, [])
            if len(cached_oos_returns) > 0:
                oos_performance = calculate_performance_metrics(
                    np.array(cached_oos_returns), config.metric, "log", use_permutations=False
                )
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
        observed_bar_returns_cache: dict,
        config: "WFPermutationLayerConfig",
    ) -> "Optional[PooledOOSPermutationResult]":
        """
        Build the pooled permutation result from per-period permutation arrays.

        Each element of permutation_results is a dict with:
          - 'period': 1-based period index
          - 'permuted_performances': list of length B (per-permutation metric values;
            a non-finite entry is a FAILED replicate, never a fabricated 0.0)
          - 'original_oos_performance': float  (per-period config.metric value)

        For pooled_statistic == TOTAL_RETURN:
          - observed T_pool = sum of per-window total OOS log returns
            (derived from observed_bar_returns_cache — ALL_BARS, C2 — NOT from config.metric).
          - null T_pool*_b = sum over windows of permuted_metric_for_window_b
            When config.metric == TOTAL_RETURN the existing permuted_performances
            already contains total-return values per permutation, so we can reuse them.
            When config.metric != TOTAL_RETURN, we need a separate total-return array
            per window stored in 'permuted_total_returns' (added by _execute_layer when
            pooled_statistic != config.metric).

        For mean-style metrics (Sharpe/ROMAD):
          - observed T_pool = sum(w_i * m_i) / sum(w_i), w_i = oos_size_i
          - null T_pool*_b = sum(w_i * perm_b_i) / sum(w_i)

        A pooled replicate is valid only when EVERY window contributed a finite
        statistic at that index: the pooled statistic is a sum across windows, so
        one failed window makes that whole replicate unusable. The p-value comes
        from `resampling_p_value` over the VALID count (DG1/DG2/F6) — the inline
        `(n_above + 1) / (B + 1)` this replaced used the ATTEMPTED count and so
        understated the p-value whenever replicates failed.

        Returns None when fewer than 1 valid window is present.
        """
        if not permutation_results:
            return None

        self._reject_unreproducible_metric(config.pooled_statistic, "WFPermutationLayerConfig.pooled_statistic")
        self._reject_lower_is_better(config.pooled_statistic, "WFPermutationLayerConfig.pooled_statistic")
        B = config.n_permutations
        alpha = config.alpha
        pooled_statistic = config.pooled_statistic
        window_weighting = config.window_weighting

        # Collect per-window data
        oos_sizes: list = []
        per_window_observed_metric: list = []  # pooled_statistic observed values
        per_window_perm_arrays: list = []  # permuted pooled_statistic arrays
        pooled_decisions: list = []

        for res in permutation_results:
            period_idx = res["period"] - 1  # 0-based
            oos_size = None

            # A window the autocorrelation pre-flight refused contributes no
            # null draws at all; pooling its all-NaN array would void every
            # pooled replicate.
            if res.get("p_value", 0.0) is None:
                continue

            # Determine per-window observed metric value for the chosen pooled_statistic
            if pooled_statistic == MetricType.TOTAL_RETURN:
                # Derive from the cached ALL_BARS OOS returns (additive, exact)
                cached_returns = observed_bar_returns_cache.get(period_idx, [])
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

            # DG2: a short array used to be padded with 0.0, inventing replicates
            # that were never run and pulling the null towards zero. Every window
            # must present exactly one entry per ATTEMPTED replicate — a failure
            # is a non-finite entry, not a missing one.
            if len(perm_array) != B:
                raise ValueError(
                    f"Period {res['period']}: {len(perm_array)} replicate statistics for "
                    f"B={B} attempted replicates. Failed replicates must be carried as "
                    "non-finite entries so they can be excluded, never dropped or padded."
                )

            per_window_observed_metric.append(obs_value)
            per_window_perm_arrays.append(perm_array)
            oos_sizes.append(oos_size if oos_size is not None else 1)
            if isinstance(res.get("autocorr_decision"), AutocorrLadderDecision):
                pooled_decisions.append(res["autocorr_decision"])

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

        # Build null distribution: T_pool*_b = aggregate over windows of metric_{window, b}.
        # A non-finite contribution from ANY window propagates through the sum, so
        # replicate b is excluded wholesale rather than partially counted.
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

        # DG1/F6: the single resampling primitive, over the VALID replicate count.
        pooled = resampling_p_value(
            observed_statistic,
            np.asarray(null_statistics, dtype=np.float64),
            Alternative.GREATER,
            n_attempted=B,
        )

        return PooledOOSPermutationResult(
            observed_statistic=observed_statistic,
            pooled_p_value=pooled.p_value,
            n_permutations=B,
            pooled_statistic_name=pooled_statistic.value,
            window_weighting=window_weighting,
            n_windows=n_windows,
            # Same inclusive rule as the per-window verdict (see `_period_report`).
            is_significant=pooled.p_value <= alpha,
            null_statistics=null_statistics,
            n_valid_permutations=pooled.n_valid,
            n_attempted_permutations=pooled.n_attempted,
            p_min=pooled.p_min,
            series_kind=ReturnSeriesKind.ALL_BARS,
            autocorr_decisions=pooled_decisions,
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
