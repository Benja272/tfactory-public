"""
Layer 2: In-Sample Permutation Test

This layer performs bar permutation testing to detect overfitting in in-sample optimization.
Extracted from TesterCore.run_bar_permutation_test() lines 900-1049.
"""

import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.optimization import compute_adaptive_min_trades
from src.core.panel_grid_evaluator import (
    PanelGridEvaluation,
    PanelGridEvaluator,
    PanelParameterGrid,
    score_replicate_batch,
)
from src.core.panel_kernel import (
    PARITY_RELATIVE_TOLERANCE,
    device_free_bytes,
    replicate_chunk_size,
    select_array_module,
)
from src.core.result_types.optimization_results import OptimizationResult, PanelOptimizationLayerResult
from src.core.return_series import ReturnSeriesKind
from src.core.validation.base.config_classes import PermutationLayerConfig, PortfolioValidationConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.base.layer_base import BaseValidationLayer
from src.core.validation.base.optimizer_compat import resolve_optimizer_kwargs
from src.core.validation.layers.wf_permutation_layer import WFPermutationLayer, derive_panel_l2_seed
from src.core.validation.results.permutation_results import PermutationFidelityResults, PortfolioPermutationLayerResult
from src.logger_instance import validation_logger
from src.preprocessing import MetricType, MultiMarketOHLC, OHLCData
from src.simulation import MonteCarloEngine
from src.simulation.permutation_scheme import PermutationScheme
from src.simulation.resampling import (
    Alternative,
    ResamplingPValue,
    SequentialResamplingPValue,
    besag_clifford_p_value,
    count_valid_exceedances,
    resampling_p_value,
)

# Maximum fraction of permutation iterations allowed to be invalidated by the
# min-trades gate (fully filtered, no valid metric value) before the null
# distribution is considered too degraded to trust.
MAX_INVALID_PERMUTATION_FRACTION = 0.5

DEGENERATE_NULL_STD_TOLERANCE = 1e-12
"""Below this replicate-statistic spread the null carries no information:
an exact `== 0` test would miss floating-point noise like 1e-15."""


def is_degenerate_null(null_std: float, invalid_fraction: float) -> bool:
    """The Layer 2 degenerate-null guard, shared by the single-asset and panel
    branches: a near-zero-variance null, or one where more than
    `MAX_INVALID_PERMUTATION_FRACTION` of the attempted replicates are invalid,
    makes `p = (n_better + 1) / (n_valid + 1)` meaningless, so the layer is
    forced to NOT_VALIDATABLE with p = NaN."""
    return bool((null_std < DEGENERATE_NULL_STD_TOLERANCE) or (invalid_fraction > MAX_INVALID_PERMUTATION_FRACTION))


# P9: replicates now mirror the original run's search procedure and budget
# (DG17) and the result carries the M5 trend/training_bias/skill decomposition
# (DG18). Both change what the layer computes for the SAME inputs whenever the
# original run used a non-grid-search optimizer or the decomposition fields
# are consumed, so both cache tokens are bumped/introduced here (EC4).
#
# v1 -> v2 (P9 judge round 1): min_trades_threshold and search_budget used to
# report a value (a threshold "enforced", a "budget=0") even when the
# adaptive filter never ran / Layer 1's cached result was unavailable — now
# they report None/unknown honestly (min_trades_filter_applied added). Same
# inputs, different output for the same result fields (EC4).
register_algo_token("l2_replicate_search", "v2")
register_algo_token("m5_decomposition", "v1")
# Slice C (design §4, §9, PEC2): panel Layer 2 re-runs the full panel Layer 1
# grid search on every joint replicate. New statistic on the panel path, so a
# cache entry computed before per-replicate re-optimization shipped misses.
register_algo_token("panel_l2_replicate_search", "v1")


class _M5DecompositionOutcome(NamedTuple):
    """DG18/M5 result, kept as a typed tuple rather than a dict — see
    ``_compute_m5_decomposition`` for the derivation."""

    trend: float
    training_bias: float
    skill: float
    metric_is_return_scale: bool
    definition: str
    trend_per_return: float
    original_long_bars: int
    original_short_bars: int


def _resolve_search_procedure_and_budget(
    optimizer: object, original_optimization_result: Optional[object]
) -> Tuple[str, Optional[int]]:
    """The optimizer class and evaluation budget the ORIGINAL run used
    (DG17), read from Layer 1's cached result rather than assumed.

    Every replicate runs through the SAME ``context.optimizer`` instance, so
    the procedure is mirrored by construction once ``_resolve_optimizer_kwargs``
    stops crashing non-grid-search optimizers. The budget is ``None`` — not
    ``0`` — when Layer 1's cached result is unavailable: the original run's
    evaluation count is genuinely UNKNOWN in that case, not zero.
    """
    search_procedure = type(optimizer).__name__
    if isinstance(original_optimization_result, OptimizationResult):
        return search_procedure, int(original_optimization_result.n_evaluations)
    return search_procedure, None


def _build_compound_null_declaration(
    config: PermutationLayerConfig,
    search_procedure: str,
    search_budget: Optional[int],
    n_permutations_attempted: int,
) -> str:
    """VT3: plain-language statement of what a rejection actually means."""
    budget_clause = (
        f"budget={search_budget} evaluations"
        if search_budget is not None
        else "budget unknown — Layer 1's cached result was unavailable"
    )
    return (
        f"Compound null: in-sample {config.metric.value} performance is no better than what the SAME search "
        f"procedure ({search_procedure}, {budget_clause}) finds when run "
        f"{n_permutations_attempted} times on permutation-shuffled (pattern-broken) versions of the same window. "
        "A significant result means EITHER the strategy found genuine in-sample structure OR an equally powerful "
        "search would have found comparable performance on random data anyway; on its own it does not certify which."
    )


def _count_long_short_bars(signals: Optional[pd.Series]) -> Tuple[Optional[int], Optional[int]]:
    """In-market bar counts by direction — the bar-level analog of
    ``MCPT_TRN.CPP``'s per-trade ``nlong``/``nshort`` (see
    ``permutation_results.py`` for why bars, not trades). ``(None, None)``
    when the run's per-bar signal series is unavailable."""
    if signals is None:
        return None, None
    values = np.asarray(signals, dtype=float)
    return int(np.sum(values > 0)), int(np.sum(values < 0))


def _trend_per_return(insample_ohlc: OHLCData) -> float:
    """Net log-price drift per bar over the in-sample window
    (``MCPT_TRN.CPP:357``), computed from the window's OWN close prices.

    Permutation INVARIANT: every null replicate this layer generates is a
    pure reordering of the same bar-to-bar movements, and summation is
    commutative, so this number is identical for the observed run and every
    replicate — exactly the property the oracle relies on ("the permutation
    preserves it, first/last prices are fixed").
    """
    log_ohlc = insample_ohlc if insample_ohlc.is_log_space else insample_ohlc.to_log_space()
    close = log_ohlc.data["Close"].to_numpy(dtype=float)
    if close.size < 2:
        return float("nan")
    return float((close[-1] - close[0]) / (close.size - 1))


def _compute_m5_decomposition(
    insample_ohlc: OHLCData,
    config: PermutationLayerConfig,
    original_performance: float,
    original_signals: Optional[pd.Series],
    replicate_metric_values: np.ndarray,
    replicate_signals: List[Optional[pd.Series]],
    degenerate_null: bool,
) -> _M5DecompositionOutcome:
    """DG18/M5: ``total = trend + training_bias + skill``, verified against
    ``MCPT_TRN.CPP:357,371,385-394``. See ``permutation_results.py`` for the
    full derivation and the bar-vs-trade adaptation this records.

    The decomposition is defined for a performance measure (higher is better), so for a
    lower-is-better metric (MAX_DRAWDOWN) it is reported as not computed rather than as a
    misleading trend/bias/skill split.
    """
    is_return_scale = config.metric is MetricType.TOTAL_RETURN

    if not config.metric.higher_is_better:
        return _M5DecompositionOutcome(
            trend=float("nan"),
            training_bias=float("nan"),
            skill=float("nan"),
            metric_is_return_scale=is_return_scale,
            definition=(
                f"Not computed: {config.metric.name} is a lower-is-better metric, and the trend/training_bias/skill "
                "decomposition is defined for a performance measure (higher is better)."
            ),
            trend_per_return=float("nan"),
            original_long_bars=0,
            original_short_bars=0,
        )

    if degenerate_null:
        return _M5DecompositionOutcome(
            trend=float("nan"),
            training_bias=float("nan"),
            skill=float("nan"),
            metric_is_return_scale=is_return_scale,
            definition="Not computed: the permutation null is degenerate (see the layer's degenerate-null guard).",
            trend_per_return=float("nan"),
            original_long_bars=0,
            original_short_bars=0,
        )

    trend_rate = _trend_per_return(insample_ohlc)
    original_long, original_short = _count_long_short_bars(original_signals)
    if original_long is None or not np.isfinite(trend_rate):
        return _M5DecompositionOutcome(
            trend=float("nan"),
            training_bias=float("nan"),
            skill=float("nan"),
            metric_is_return_scale=is_return_scale,
            definition=(
                "Not computed: the original in-sample run's per-bar signal series is unavailable "
                "(Layer 1's cached optimization result was not found, or carries no best_signals)."
            ),
            trend_per_return=trend_rate,
            original_long_bars=0,
            original_short_bars=0,
        )

    original_trend_component = (original_long - original_short) * trend_rate

    replicate_training_biases: List[float] = []
    for metric_value, signals in zip(replicate_metric_values, replicate_signals):
        if not np.isfinite(metric_value):
            continue
        long_bars, short_bars = _count_long_short_bars(signals)
        if long_bars is None:
            continue
        replicate_trend_component = (long_bars - short_bars) * trend_rate
        replicate_training_biases.append(float(metric_value) - replicate_trend_component)

    if not replicate_training_biases:
        return _M5DecompositionOutcome(
            trend=original_trend_component,
            training_bias=float("nan"),
            skill=float("nan"),
            metric_is_return_scale=is_return_scale,
            definition=(
                "trend computed; training_bias/skill not computed: no replicate carried a per-bar signal "
                "series alongside a valid metric value."
            ),
            trend_per_return=trend_rate,
            original_long_bars=original_long,
            original_short_bars=original_short,
        )

    mean_training_bias = float(np.mean(replicate_training_biases))
    unbiased_performance = original_performance - mean_training_bias
    skill = unbiased_performance - original_trend_component

    scale_note = (
        "the configured metric is a return, so all three terms share total's scale."
        if is_return_scale
        else (
            "the configured metric is NOT a return (Sharpe/ROMAD/etc.); trend and training_bias are return-scale "
            "quantities, so skill absorbs the scale mismatch and should be read as a diagnostic residual, not a "
            "metric-scale skill estimate."
        )
    )
    definition = (
        "MCPT_TRN.CPP:357,371,385-394 (Masters, Testing and Tuning Market Trading Systems), adapted to Layer 2's "
        "per-bar position series: trend_per_return=(close[-1]-close[0])/(n_bars-1) over the in-sample window; "
        f"trend=(n_long_bars-n_short_bars)*trend_per_return, {original_long} long / {original_short} short bars "
        f"on the original run; training_bias=mean over {len(replicate_training_biases)} valid replicates of "
        "(replicate_metric-replicate_trend_component); skill=(total-training_bias)-trend. " + scale_note
    )
    return _M5DecompositionOutcome(
        trend=original_trend_component,
        training_bias=mean_training_bias,
        skill=skill,
        metric_is_return_scale=is_return_scale,
        definition=definition,
        trend_per_return=trend_rate,
        original_long_bars=original_long,
        original_short_bars=original_short,
    )


@dataclass(frozen=True)
class _PermutedOptimizationOutcome:
    """Per-replicate metrics and attrition counters of the single-asset Layer 2 null."""

    metric_values: np.ndarray
    replicate_signals: List[Optional[pd.Series]]
    failed_permutations: int
    n_results: int
    invalid_fraction: float
    min_trades_filter_applied: bool
    n_filtered_param_sets: int
    iterations_fully_filtered: int


@dataclass(frozen=True)
class _PermutationNullAssessment:
    """Inference computed from the single-asset Layer 2 null distribution."""

    resampling_result: ResamplingPValue
    p_value: float
    effect_size: float
    ci_lower: float
    ci_upper: float
    degenerate_null: bool
    is_significant: bool


@dataclass(frozen=True)
class _PanelNullDraws:
    """Raw output of the panel Layer 2 replicate loop."""

    null_statistics: np.ndarray
    n_attempted: int
    selected_indices: List[Optional[int]]
    shared_index_digests: List[str]
    block_size: Optional[int]


@dataclass(frozen=True)
class _PanelNullAssessment:
    """Inference computed from the panel Layer 2 null distribution."""

    resampling_result: Union[ResamplingPValue, SequentialResamplingPValue]
    sequential_stop_reached: bool
    n_valid: int
    n_invalid: int
    invalid_fraction: float
    degenerate_null: bool
    p_value: float
    is_significant: bool
    recommendation: str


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
    ) -> PermutationFidelityResults:
        """
        Execute in-sample permutation test.

        Args:
            context: Shared execution context
            config: Permutation configuration
            in_sample_performance: Performance from Layer 1 optimization
            **layer_params: Additional layer parameters

        Returns:
            PermutationFidelityResults with overfitting analysis, the DG17
            replicate-fidelity fields and the DG18/M5 decomposition.
        """
        config = self._resolve_config(context, config, layer_params)

        # Panel dispatch lock (design §1, §4): entered ONLY when a universe
        # is declared. The single-asset body below is unchanged.
        if context.universe is not None:
            return self._execute_panel_layer(context, config)

        in_sample_performance = self._resolve_in_sample_performance(context, in_sample_performance)

        # Compute adaptive minimum trades threshold for permutation Sharpe filtering.
        # Uses max(adaptive_threshold, 50% of Phase 1 best trade count) where
        # adaptive_threshold scales with data period (MIN_TRADES_PER_YEAR × years).
        insample_ohlc = context.get_insample_data()
        adaptive_threshold = compute_adaptive_min_trades(insample_ohlc)

        layer1_result = context.get_memory_cache().get("layer_1_optimization")
        phase1_best_n_trades = self._phase1_best_n_trades(layer1_result)

        original_optimization_result = self._original_optimization_result(layer1_result)
        original_signals = (
            original_optimization_result.best_signals if original_optimization_result is not None else None
        )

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

        permuted_datasets = self._generate_permuted_datasets(context, config, insample_ohlc)
        outcome = self._optimize_permuted_datasets(context, config, permuted_datasets, min_trades_threshold)
        permuted_results = outcome.metric_values

        assessment = self._assess_permutation_null(config, original_performance, outcome)
        resampling_result = assessment.resampling_result

        search_procedure, search_budget = _resolve_search_procedure_and_budget(
            context.optimizer, original_optimization_result
        )
        compound_null_declaration = _build_compound_null_declaration(
            config, search_procedure, search_budget, resampling_result.n_attempted
        )
        decomposition = _compute_m5_decomposition(
            insample_ohlc=insample_ohlc,
            config=config,
            original_performance=original_performance,
            original_signals=original_signals,
            replicate_metric_values=permuted_results,
            replicate_signals=outcome.replicate_signals,
            degenerate_null=assessment.degenerate_null,
        )

        result = self._build_fidelity_result(
            config=config,
            original_performance=original_performance,
            min_trades_threshold=min_trades_threshold,
            outcome=outcome,
            assessment=assessment,
            search_procedure=search_procedure,
            search_budget=search_budget,
            compound_null_declaration=compound_null_declaration,
            decomposition=decomposition,
        )
        self._attach_phase_report(context, result)
        return result

    @staticmethod
    def _resolve_config(
        context: LayerExecutionContext,
        config: Optional[PermutationLayerConfig],
        layer_params: Dict[str, object],
    ) -> PermutationLayerConfig:
        """Default the config, apply ``layer_params`` overrides and validate the
        sequential-stop setting."""
        # Use provided config or create default
        if config is None:
            config = PermutationLayerConfig()

        # Override config with any provided layer_params
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        if config.sequential_stop_h is not None:
            if config.sequential_stop_h < 1:
                raise ValueError(f"sequential_stop_h must be >= 1 or None; got {config.sequential_stop_h}.")
            if context.universe is None:
                raise ValueError(
                    "sequential_stop_h (Besag-Clifford stopping) is implemented for panel Layer 2 only; "
                    "the single-asset Layer 2 always runs all n_permutations replicates."
                )
        return config

    @staticmethod
    def _resolve_in_sample_performance(
        context: LayerExecutionContext, in_sample_performance: Optional[float]
    ) -> Optional[float]:
        """Layer 1's best performance when the caller did not provide one."""
        if in_sample_performance is None:
            memory_cache = context.get_memory_cache()
            if "layer_1_optimization" not in memory_cache:
                raise RuntimeError(
                    "Layer 2 requires Layer 1 results. Run Layer 1 first or provide in_sample_performance."
                )

            layer1_result = memory_cache["layer_1_optimization"]
            in_sample_performance = layer1_result.best_performance
        return in_sample_performance

    @staticmethod
    def _phase1_best_n_trades(layer1_result: Optional[object]) -> int:
        """Trade count of Layer 1's best parameter set (0 when unavailable)."""
        phase1_best_n_trades = 0
        if layer1_result is not None:
            # Try direct fields first (set by updated optimization_layer)
            if hasattr(layer1_result, "best_n_trades") and layer1_result.best_n_trades > 0:
                phase1_best_n_trades = layer1_result.best_n_trades
            else:
                # Fallback: extract from all_results DataFrame
                opt_result = layer1_result.optimization_result
                if opt_result.all_results is not None and "n_trades" in opt_result.all_results.columns:
                    best_idx = MetricType(opt_result.objective_metric).best_index(
                        opt_result.all_results[opt_result.objective_metric]
                    )
                    phase1_best_n_trades = int(opt_result.all_results.loc[best_idx, "n_trades"])
        return phase1_best_n_trades

    @staticmethod
    def _original_optimization_result(layer1_result: Optional[object]) -> Optional[OptimizationResult]:
        """Layer 1's own cached optimization result, or None when it is not a real one."""
        # DG17: the ORIGINAL run's own cached optimization result, when it is
        # a real `OptimizationResult` (never a stand-in), is what tells
        # replicates what search procedure/budget to mirror and gives M5's
        # `trend`/`training_bias` the original per-bar signal series to work
        # from. `isinstance` (not `hasattr`) so a test double or an absent
        # cache entry degrades cleanly instead of computing on garbage.
        original_optimization_result = getattr(layer1_result, "optimization_result", None)
        if not isinstance(original_optimization_result, OptimizationResult):
            return None
        return original_optimization_result

    @staticmethod
    def _generate_permuted_datasets(
        context: LayerExecutionContext, config: PermutationLayerConfig, insample_ohlc: OHLCData
    ) -> List[OHLCData]:
        """All in-sample permutations at once, vectorized in one batch."""
        # Use in-sample data (already fetched for the adaptive threshold)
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
        return permuted_datasets

    @staticmethod
    def _optimize_permuted_datasets(
        context: LayerExecutionContext,
        config: PermutationLayerConfig,
        permuted_datasets: List[OHLCData],
        min_trades_threshold: int,
    ) -> _PermutedOptimizationOutcome:
        """Optimize on every permuted dataset and collect the null metric values."""
        permuted_results = []
        replicate_signals: List[Optional[pd.Series]] = []
        failed_permutations = 0

        # Use optimizer interface for permutation testing
        try:
            validation_logger.log_progress(f"Running optimization on {len(permuted_datasets)} permuted datasets")

            # DG17: only pass min_trades_for_metric to optimizers that accept
            # it. A grid-search optimizer always does; a Bayesian-shaped one
            # (optimize(self, data), no extra kwargs) does not, and passing it
            # unconditionally used to crash every replicate silently — see
            # `resolve_optimizer_kwargs`.
            optimizer_kwargs = resolve_optimizer_kwargs(context.optimizer, min_trades_threshold)
            min_trades_filter_applied = "min_trades_for_metric" in optimizer_kwargs
            optimization_results = context.optimizer.optimize_multiple(permuted_datasets, **optimizer_kwargs)
            # Extract metric values, filtering for successful optimizations
            for result in optimization_results:
                replicate_signals.append(getattr(result, "best_signals", None))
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
                1
                for r in optimization_results
                if r.optimization_success and r.best_metric_value == config.metric.worst_value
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
            raise RuntimeError("Multiple optimization failed") from e

        return _PermutedOptimizationOutcome(
            metric_values=np.array(permuted_results),
            replicate_signals=replicate_signals,
            failed_permutations=failed_permutations,
            n_results=len(optimization_results),
            invalid_fraction=invalid_fraction,
            min_trades_filter_applied=min_trades_filter_applied,
            n_filtered_param_sets=total_filtered_param_sets,
            iterations_fully_filtered=iterations_fully_filtered,
        )

    @staticmethod
    def _assess_permutation_null(
        config: PermutationLayerConfig, original_performance: float, outcome: _PermutedOptimizationOutcome
    ) -> _PermutationNullAssessment:
        """p-value, effect size, CI and interpretation of the permutation null,
        with the degenerate-null guard applied."""
        permuted_results = outcome.metric_values
        invalid_fraction = outcome.invalid_fraction

        # Calculate statistics via the single resampling p-value primitive (DG1).
        # Failed replicates (np.nan above) are excluded from n_valid and the
        # denominator, never counted as "better" — p_value can never be 0.0.
        resampling_result = resampling_p_value(
            original_performance,
            permuted_results,
            Alternative.GREATER if config.metric.higher_is_better else Alternative.LESS,
            n_attempted=len(permuted_results),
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
        degenerate_null = is_degenerate_null(permuted_std, invalid_fraction)

        if degenerate_null:
            # A garbage ratio divided by a ~zero std is not a real effect size —
            # it is not computable when the null is degenerate.
            effect_size = float("nan")
        elif permuted_std > 0:
            effect_size = float(
                config.metric.improvement(original_performance, np.nanmean(permuted_results)) / permuted_std
            )
        else:
            effect_size = 0.0

        # Confidence interval (nan-aware: failed replicates excluded)
        ci_lower = float(np.nanpercentile(permuted_results, 2.5))
        ci_upper = float(np.nanpercentile(permuted_results, 97.5))

        if degenerate_null:
            # stacklevel=3: this helper is called directly by `_execute_layer`, so the
            # warning is still attributed to `_execute_layer`'s caller.
            warnings.warn(
                f"Degenerate permutation null distribution (invalid_fraction={invalid_fraction:.1%}, "
                f"permuted_std={permuted_std:.6f}): Layer 2 recommendation forced to NOT_VALIDATABLE.",
                UserWarning,
                stacklevel=3,
            )
            is_significant = False
            p_value = float("nan")
            interpretation = (
                f"⚠️ NOT VALIDATABLE: Permutation null distribution is degenerate "
                f"(permuted_std={permuted_std:.6f}, {outcome.failed_permutations}/{outcome.n_results} iterations "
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

        return _PermutationNullAssessment(
            resampling_result=resampling_result,
            p_value=p_value,
            effect_size=effect_size,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            degenerate_null=degenerate_null,
            is_significant=is_significant,
        )

    @staticmethod
    def _build_fidelity_result(
        config: PermutationLayerConfig,
        original_performance: float,
        min_trades_threshold: int,
        outcome: _PermutedOptimizationOutcome,
        assessment: _PermutationNullAssessment,
        search_procedure: str,
        search_budget: Optional[int],
        compound_null_declaration: str,
        decomposition: _M5DecompositionOutcome,
    ) -> PermutationFidelityResults:
        """Assemble the single-asset Layer 2 result from its computed parts."""
        resampling_result = assessment.resampling_result
        return PermutationFidelityResults(
            test_statistic=original_performance,
            p_value=assessment.p_value,
            confidence_interval=(assessment.ci_lower, assessment.ci_upper),
            effect_size=assessment.effect_size,
            is_significant=assessment.is_significant,
            # VALID replicate count (nan-aware effect_size/CI basis); see
            # n_permutations_attempted below for the separate attempted total.
            n_samples=resampling_result.n_valid,
            method=f"in_sample_overfitting_test_{'trend_preserving' if config.preserve_trend else 'full_shuffle'}",
            observed_metric_name=config.metric.value,
            # P9 fix (a): a threshold is only "enforced" when it was actually
            # passed to the optimizer (`min_trades_filter_applied`). When the
            # optimizer's signature doesn't accept it (DG17), the filter never
            # ran, so the threshold must read as absent (None), never as "ran
            # and filtered 0".
            min_trades_threshold=min_trades_threshold if outcome.min_trades_filter_applied else None,
            min_trades_filter_applied=outcome.min_trades_filter_applied,
            n_filtered_param_sets=outcome.n_filtered_param_sets,
            iterations_fully_filtered=outcome.iterations_fully_filtered,
            recommendation=(
                "NOT_VALIDATABLE" if assessment.degenerate_null else ("PASS" if assessment.is_significant else "FAIL")
            ),
            alpha=config.alpha,
            # RS3/RS4/RS5: best_metric_value is computed by optimization.py from
            # trade_returns_array (optimization.py:404-447) — PER_TRADE today, not
            # IN_MARKET_BARS. Migrating the statistic basis is future scope.
            series_kind=ReturnSeriesKind.PER_TRADE,
            series_label=f"per-trade {config.metric.value}",
            n_permutations_attempted=resampling_result.n_attempted,
            search_procedure=search_procedure,
            search_budget=search_budget,
            compound_null_declaration=compound_null_declaration,
            trend=decomposition.trend,
            training_bias=decomposition.training_bias,
            skill=decomposition.skill,
            decomposition_metric_is_return_scale=decomposition.metric_is_return_scale,
            decomposition_definition=decomposition.definition,
            trend_per_return=decomposition.trend_per_return,
            original_long_bars=decomposition.original_long_bars,
            original_short_bars=decomposition.original_short_bars,
        )

    def _attach_phase_report(self, context: LayerExecutionContext, result: PermutationFidelityResults) -> None:
        """Generate the Phase 2 detailed report if enabled and an output directory exists."""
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

    def _execute_panel_layer(
        self, context: LayerExecutionContext, config: PermutationLayerConfig
    ) -> PortfolioPermutationLayerResult:
        """Panel Layer 2 (design §4, VDG1 — the panel analogue of DG17).

        Each replicate r draws ONE `TIME_ALIGNED_JOINT` permutation of the
        in-sample universe from `derive_panel_l2_seed(root, r)`, shared by
        every asset, and re-runs panel Layer 1's FULL grid on it through the
        same `PanelGridEvaluator` (same strategy, weights, costs and DG22
        threshold), so the null searches exactly as the observed run did.
        Replicates are generated one at a time: memory stays O(N·T·P).

        `PermutationLayerConfig.metric` is NOT read here: the objective is
        `portfolio_config.objective` (v1: TOTAL_RETURN over ALL_BARS), the
        one panel Layer 1 maximized, because DG17 forbids the null from
        searching under a different criterion. `n_permutations`,
        `preserve_trend` and `alpha` are honored.
        """
        pconfig, layer_1 = self._validate_panel_inputs(context, config)

        insample_universe = context.get_insample_universe()
        root_seed = WFPermutationLayer._resolve_seed(context)
        draws = self._draw_panel_null(context, config, pconfig, layer_1, insample_universe, root_seed)
        assessment = self._assess_panel_null(config, layer_1, draws)

        return PortfolioPermutationLayerResult(
            observed_statistic=float(layer_1.best_objective),
            p_value=assessment.p_value,
            p_min=float(assessment.resampling_result.p_min),
            alpha=config.alpha,
            is_significant=assessment.is_significant,
            recommendation=assessment.recommendation,
            n_valid=assessment.n_valid,
            n_invalid=assessment.n_invalid,
            invalid_fraction=assessment.invalid_fraction,
            degenerate_null=assessment.degenerate_null,
            null_statistics=tuple(float(value) for value in draws.null_statistics),
            selected_indices=tuple(draws.selected_indices),
            grid_size=len(layer_1.grid.combos),
            min_trades_threshold=layer_1.min_trades_threshold,
            scheme=PermutationScheme.TIME_ALIGNED_JOINT,
            root_seed=root_seed,
            shared_index_digests=tuple(draws.shared_index_digests),
            n_assets=len(insample_universe),
            preserve_trend=config.preserve_trend,
            block_size=draws.block_size,
            n_permutations_attempted=draws.n_attempted,
            n_permutations_planned=config.n_permutations,
            sequential_stop_h=config.sequential_stop_h,
            sequential_stop_reached=assessment.sequential_stop_reached,
            compound_null_declaration=(
                "Compound null: the panel's in-sample portfolio total return is no better than what the SAME "
                f"grid search ({len(layer_1.grid.combos)} grid combinations, max over the DG22-admissible ones) "
                f"finds on {draws.n_attempted} replicates of the in-sample universe, each ONE TIME_ALIGNED_JOINT "
                "permutation shared by every asset. A significant result means EITHER the grid found genuine "
                "joint structure OR an equally broad search would have found comparable performance on "
                "pattern-broken data anyway; on its own it does not certify which."
            ),
        )

    @staticmethod
    def _validate_panel_inputs(
        context: LayerExecutionContext, config: PermutationLayerConfig
    ) -> Tuple[PortfolioValidationConfig, PanelOptimizationLayerResult]:
        """The declared portfolio config and the panel Layer 1 result this run must mirror."""
        pconfig = context.portfolio_config
        if pconfig is None:
            raise RuntimeError("Panel Layer 2 requires context.portfolio_config with a declared param_grid.")
        if pconfig.scheme is not PermutationScheme.TIME_ALIGNED_JOINT:
            raise ValueError(
                "Panel Layer 2 requires PermutationScheme.TIME_ALIGNED_JOINT (VDG1: one draw shared across "
                f"every asset); got {pconfig.scheme.name}."
            )
        layer_1 = context.get_memory_cache().get("layer_1_optimization")
        if not isinstance(layer_1, PanelOptimizationLayerResult):
            raise RuntimeError(
                "Panel Layer 2 requires the panel Layer 1 result (PanelOptimizationLayerResult) in "
                f"memory_cache['layer_1_optimization']; found {type(layer_1).__name__}. Run Layer 1 first."
            )
        if layer_1.grid.param_grid != pconfig.param_grid:
            raise ValueError(
                "Panel Layer 2 must re-run the grid panel Layer 1 searched (DG17): Layer 1 searched "
                f"param_grid={layer_1.grid.param_grid!r}, portfolio_config declares {pconfig.param_grid!r}."
            )

        if config.n_permutations < 1:
            raise ValueError(f"Panel Layer 2 needs n_permutations >= 1; got {config.n_permutations}.")
        return pconfig, layer_1

    def _draw_panel_null(
        self,
        context: LayerExecutionContext,
        config: PermutationLayerConfig,
        pconfig: PortfolioValidationConfig,
        layer_1: PanelOptimizationLayerResult,
        insample_universe: MultiMarketOHLC,
        root_seed: int,
    ) -> _PanelNullDraws:
        """Re-run the full panel Layer 1 grid on every joint replicate, in passes
        of `chunk_size` replicates, until the planned count or the Besag-Clifford
        stop point is reached."""
        engine = MonteCarloEngine(use_gpu=False)
        backtester = Backtester(commission_type="percentage")
        grid = layer_1.grid
        observed_statistic = float(layer_1.best_objective)
        n_planned = config.n_permutations
        stop_h = config.sequential_stop_h

        # Design §7: randomness stays host-side numpy (the engine above is pinned to
        # CPU); only the deterministic scoring may run on a device, chunked to VRAM.
        xp = select_array_module()
        chunk_size = (
            1
            if xp is np
            else replicate_chunk_size(
                len(insample_universe), len(insample_universe.index), len(grid.combos), device_free_bytes(xp)
            )
        )

        replicate_statistics: List[float] = []
        selected_indices: List[Optional[int]] = []
        shared_index_digests: List[str] = []
        block_sizes: set[Optional[int]] = set()

        validation_logger.log_progress(
            f"Panel Layer 2: up to {n_planned} joint replicates x {len(grid.combos)} grid columns "
            f"x {len(insample_universe)} assets on {xp.__name__} (chunk {chunk_size}, sequential_stop_h={stop_h})"
        )
        while len(replicate_statistics) < n_planned:
            pass_size = min(chunk_size, n_planned - len(replicate_statistics))
            if stop_h is not None:
                # Besag-Clifford (GP4): the rule cannot stop before `missing` more
                # replicates, so a pass never scores one past the stop point.
                missing = stop_h - count_valid_exceedances(
                    observed_statistic, np.asarray(replicate_statistics), Alternative.GREATER
                )
                if missing <= 0:
                    break
                pass_size = min(pass_size, missing)
            chunk = range(len(replicate_statistics), len(replicate_statistics) + pass_size)
            evaluators: List[PanelGridEvaluator] = []
            positions: List[List[pd.DataFrame]] = []
            for replicate_idx in chunk:
                evaluator, digest, block_size = self._build_joint_replicate_evaluator(
                    context, config, pconfig, engine, backtester, insample_universe, root_seed, replicate_idx
                )
                shared_index_digests.append(digest)
                block_sizes.add(block_size)
                evaluators.append(evaluator)
                # The FULL Layer 1 grid on every replicate: never a reduced one (GP4).
                positions.append(evaluator.resolve_grid_positions(grid))

            evaluations = score_replicate_batch(grid, evaluators, positions, xp)
            if xp is not np:
                evaluations = self._cpu_rescored_near_observed(
                    grid, evaluators, positions, evaluations, observed_statistic
                )
            for replicate_idx, evaluation in zip(chunk, evaluations):
                if evaluation.min_trades_threshold != layer_1.min_trades_threshold:
                    raise RuntimeError(
                        f"Panel Layer 2 replicate {replicate_idx} gated at {evaluation.min_trades_threshold} "
                        f"trades, Layer 1 at {layer_1.min_trades_threshold}: the null must apply the observed "
                        "run's DG22 gate."
                    )
                # Same tie rule as panel Layer 1 (C.11); no admissible column
                # leaves the replicate NaN (invalid), never 0 or -inf (C.6).
                best_index = evaluation.best_index()
                selected_indices.append(best_index)
                replicate_statistics.append(
                    float("nan") if best_index is None else float(evaluation.objective_values[best_index])
                )

        # Every replicate permutes the SAME observed movements, so the block
        # length is one per run by construction; disagreement is a defect.
        if len(block_sizes) != 1:
            raise RuntimeError(f"Panel Layer 2 replicates disagree on the permutation block length: {block_sizes}.")
        return _PanelNullDraws(
            null_statistics=np.asarray(replicate_statistics, dtype=np.float64),
            n_attempted=len(replicate_statistics),
            selected_indices=selected_indices,
            shared_index_digests=shared_index_digests,
            block_size=block_sizes.pop(),
        )

    def _build_joint_replicate_evaluator(
        self,
        context: LayerExecutionContext,
        config: PermutationLayerConfig,
        pconfig: PortfolioValidationConfig,
        engine: MonteCarloEngine,
        backtester: Backtester,
        insample_universe: MultiMarketOHLC,
        root_seed: int,
        replicate_idx: int,
    ) -> Tuple[PanelGridEvaluator, str, Optional[int]]:
        """One TIME_ALIGNED_JOINT replicate's evaluator, shared-index digest and block size."""
        batch = engine.generate_portfolio_permutation_batch(
            insample_universe,
            n_permutations=1,
            scheme=PermutationScheme.TIME_ALIGNED_JOINT,
            preserve_trend=config.preserve_trend,
            seed=derive_panel_l2_seed(root_seed, replicate_idx),
        )
        evidence = batch.evidence
        if evidence.scheme is not PermutationScheme.TIME_ALIGNED_JOINT or evidence.shared_index_digest is None:
            raise RuntimeError(
                f"Panel Layer 2 replicate {replicate_idx} carries no shared joint draw "
                f"(scheme={evidence.scheme.name}, digest={evidence.shared_index_digest!r})."
            )
        evaluator = PanelGridEvaluator(
            strategy_class=context.strategy_class,
            markets=self._in_observed_space(batch.replicates[0], insample_universe),
            backtester=backtester,
            weights=pconfig.weights,
        )
        return evaluator, evidence.shared_index_digest, evidence.block_size

    @staticmethod
    def _assess_panel_null(
        config: PermutationLayerConfig, layer_1: PanelOptimizationLayerResult, draws: _PanelNullDraws
    ) -> _PanelNullAssessment:
        """Attrition, p-value, degenerate-null guard and recommendation for the panel null."""
        null_statistics = draws.null_statistics
        n_attempted = draws.n_attempted
        n_planned = config.n_permutations
        stop_h = config.sequential_stop_h
        observed_statistic = float(layer_1.best_objective)

        # Attrition (C.5-C.7): a gate-invalidated replicate is NaN and counts
        # against the attempted total exactly like any other invalid draw.
        n_valid = int(np.sum(np.isfinite(null_statistics)))
        n_invalid = n_attempted - n_valid
        invalid_fraction = n_invalid / n_attempted
        finite_null = null_statistics[np.isfinite(null_statistics)]
        null_std = float(np.std(finite_null)) if finite_null.size else float("nan")

        # DG1: the single resampling primitive, unmodified; NaN replicates
        # leave the denominator (n_valid), the attempted count is R.
        if stop_h is None:
            resampling_result = resampling_p_value(
                observed_statistic, null_statistics, Alternative.GREATER, n_attempted=n_attempted
            )
            sequential_stop_reached = False
        else:
            resampling_result = besag_clifford_p_value(
                observed_statistic, null_statistics, Alternative.GREATER, stop_h=stop_h, n_planned=n_planned
            )
            sequential_stop_reached = resampling_result.stop_reached
        if sequential_stop_reached:
            # An early stop by construction observed `stop_h` exceedances, which already
            # proves the null is not collapsed; the near-zero-std test is made for a
            # full-R sample (a broken resampler) and would misfire on a short stopped
            # prefix (h=1, L=1 gives std 0). Only the invalid-attrition half applies,
            # over the replicates attempted up to the stop point L.
            prefix_invalid = resampling_result.n_attempted - resampling_result.n_valid
            degenerate_null = is_degenerate_null(float("inf"), prefix_invalid / resampling_result.n_attempted)
        else:
            degenerate_null = is_degenerate_null(null_std, invalid_fraction)
        if degenerate_null:
            p_value = float("nan")
            is_significant = False
            recommendation = "NOT_VALIDATABLE"
            validation_logger.log_operation(
                "Panel Layer 2 null distribution DEGENERATE",
                f"invalid_fraction={invalid_fraction:.1%}, null_std={null_std:.3e} — forced to NOT_VALIDATABLE",
                show_in_normal=True,
            )
        else:
            p_value = float(resampling_result.p_value)
            # Same decision rule as the single-asset Layer 2 this ports.
            is_significant = p_value < config.alpha
            recommendation = "PASS" if is_significant else "FAIL"
        validation_logger.log_result(
            "Panel Layer 2",
            f"{recommendation}: observed={layer_1.best_objective:.6f}, p={p_value:.4f}, "
            f"n_valid={n_valid}/{n_attempted}",
            is_significant,
            warning=degenerate_null,
        )
        return _PanelNullAssessment(
            resampling_result=resampling_result,
            sequential_stop_reached=sequential_stop_reached,
            n_valid=n_valid,
            n_invalid=n_invalid,
            invalid_fraction=invalid_fraction,
            degenerate_null=degenerate_null,
            p_value=p_value,
            is_significant=is_significant,
            recommendation=recommendation,
        )

    @staticmethod
    def _cpu_rescored_near_observed(
        grid: PanelParameterGrid,
        evaluators: List[PanelGridEvaluator],
        positions: List[List[pd.DataFrame]],
        evaluations: List[PanelGridEvaluation],
        observed_statistic: float,
    ) -> List[PanelGridEvaluation]:
        """Device sums may differ from the CPU by up to the GP2 tolerance, which could
        flip `null >= observed` only for a replicate whose max sits within that
        tolerance of the observed statistic. Those replicates are re-scored on the CPU,
        so every exceedance decision, and therefore the p-value, is the CPU-only
        host's (E.10)."""
        tolerance = PARITY_RELATIVE_TOLERANCE * max(1.0, abs(observed_statistic))
        rescored: List[PanelGridEvaluation] = []
        for evaluator, replicate_positions, evaluation in zip(evaluators, positions, evaluations):
            best_index = evaluation.best_index()
            if (
                best_index is not None
                and abs(evaluation.objective_values[best_index] - observed_statistic) <= tolerance
            ):
                [evaluation] = score_replicate_batch(grid, [evaluator], [replicate_positions], np)
            rescored.append(evaluation)
        return rescored

    @staticmethod
    def _in_observed_space(replicate: MultiMarketOHLC, observed: MultiMarketOHLC) -> List[OHLCData]:
        """A permuted replicate is always log space (project convention); it is
        handed to the evaluator in the space the observed Layer 1 run saw."""
        return [
            market.to_price_space() if market.is_log_space and not observed_market.is_log_space else market
            for market, observed_market in zip(replicate.markets, observed.markets)
        ]

    def _generate_phase_report(
        self, context: LayerExecutionContext, permutation_result: PermutationFidelityResults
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
            from src.visualization.generators.phase_generators.permutation_report_generator import (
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
