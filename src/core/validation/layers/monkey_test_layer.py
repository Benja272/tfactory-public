"""Monkey Test Layer (Optional) — structure-preserving block re-placement null.

The monkey test asks "is there edge in general?". Answering that requires a
null that keeps what the strategy actually DID and randomizes only WHEN it did
it. D4 (revised 2026-08-21) therefore makes **block re-placement** the null:
the empirical multiset of trade blocks `(direction, duration)` and of gap
durations is kept intact, and only their order and placement are randomized.
Every monkey replicate carries the observed run's n_trades, full duration
multiset, long/short mix and time in market — exactly (DG11).

Two properties of that choice matter statistically:

* The permutation space has `n_blocks! * (n_blocks+1)!` members, which is
  astronomically large for any realistic run. The Phipson-Smyth (2010) gap
  between the exact permutation p-value and the leading term `(b+1)/(m+1)` is
  bounded by `1/(m_t+1)`, so it falls below one float64 ulp of the reported
  p-value and NO correction term is reported (T45 evidence, DG1).
* Circular rotation — the superseded default — exposes only `T` placements, so
  its gap bound `0.5/T` is material (2e-3 at T=250) and a block that wraps the
  series boundary is split in two. It ships as an explicit opt-in variant and
  is never the default.

There is no granularity-escalation ladder: granularity is MEASURED and RECORDED
on the result (SC9) and never changes a verdict. `NOT_VALIDATABLE` survives
only for degenerate inputs — fewer than `MIN_BLOCKS_FOR_PLACEMENT` blocks.

Observed and null statistics are columns of ONE scored matrix: a single
`Backtester.run_backtest()` call plus one `extract_trades()` call, with the same
costs, alignment and return-series definition for every column. That removes the
pre-P5 second scoring path, whose inline `signal * log_return` bar loop scored
monkeys without costs and at bar granularity while the observed run went through
the engine at trade granularity (registry item 12, measured 2.89x scale
mismatch).
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from ....preprocessing import MetricType
from ....simulation.calibration.granularity import measure_granularity
from ....simulation.resampling import Alternative, resampling_p_value
from ...backtest import Backtester
from ...cache.algo_registry import register_algo_token
from ...metrics import calculate_performance_metrics
from ...result_types.tester_results import RandomDistributionStats
from ...return_series import ReturnSeriesKind, ReturnSeriesProducer
from ..base.config_classes import MonkeyTestLayerConfig
from ..base.execution_context import LayerExecutionContext
from ..base.layer_base import BaseValidationLayer
from ..results.monkey_test_results import (
    BlockDecomposition,
    MonkeyPlacementResults,
    PlacementAlgorithm,
    PositionBlock,
    ScoredColumns,
    ScoringProvenance,
)

# D3: P5's cache token. Any persistently-cached monkey statistic invalidates
# when the placement null changes, because the token folds into config_hash.
register_algo_token("monkey_placement", "block_replacement_v1")

MIN_BLOCKS_FOR_PLACEMENT = 2
"""Fewer than two trade blocks leaves nothing to re-place: the only honest
verdict is NOT_VALIDATABLE, reported together with the measured block count.
This is the ONLY surviving NOT_VALIDATABLE trigger (D4 revised 2026-08-21)."""

SCORING_FUNCTION_NAME = "monkey_test_layer.score_position_matrix"
"""The single scoring path. Recorded as provenance on every result so a second
path cannot be reintroduced without the DG11 assertions noticing."""

_GRANULARITY_GENERATOR_ID = "monkey_block_replacement"

# Metrics where a LOWER value is better need the lower-tail alternative; using
# GREATER for all of them would silently invert the test for drawdown.
_LOWER_IS_BETTER_METRICS = frozenset({MetricType.MAX_DRAWDOWN})


def alternative_for_metric(metric: MetricType) -> Alternative:
    """Tail direction the criterion metric implies (DG1)."""
    return Alternative.LESS if metric in _LOWER_IS_BETTER_METRICS else Alternative.GREATER


def extract_position_blocks(positions: NDArray[np.float64]) -> BlockDecomposition:
    """Decompose a REAL held-position series into trade blocks and gap durations.

    Args:
        positions: Held positions per bar, values in {-1, 0, 1}.

    Returns:
        A ``BlockDecomposition`` whose blocks and gaps reconstruct the series
        exactly. Leading and trailing flat segments are included as gaps (both
        possibly 0), which is what makes total length invariant under a
        re-placement.

    Raises:
        ValueError: if any bar carries a position outside {-1, 0, 1}.
    """
    values = np.asarray(positions, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"positions must be 1-D, got shape {values.shape}")
    signs = np.sign(values).astype(int)
    if not np.all(np.isin(values, (-1.0, 0.0, 1.0))):
        offending = np.unique(values[~np.isin(values, (-1.0, 0.0, 1.0))])
        raise ValueError(f"positions must hold only -1, 0 or 1; found {offending}")

    total_bars = int(values.size)
    blocks: list[PositionBlock] = []
    gap_durations: list[int] = []

    index = 0
    gap_run = 0
    while index < total_bars:
        if signs[index] == 0:
            gap_run += 1
            index += 1
            continue
        direction = int(signs[index])
        start = index
        while index < total_bars and signs[index] == direction:
            index += 1
        blocks.append(PositionBlock(direction=direction, start=start, duration=index - start))
        gap_durations.append(gap_run)
        gap_run = 0
    gap_durations.append(gap_run)

    return BlockDecomposition(blocks=tuple(blocks), gap_durations=tuple(gap_durations), total_bars=total_bars)


def place_blocks(
    block_profile: Tuple[Tuple[int, int], ...],
    gap_durations: Tuple[int, ...],
    total_bars: int,
) -> NDArray[np.float64]:
    """Lay an ordered block profile and gap sequence out into a position series.

    Args:
        block_profile: ordered ``(direction, duration)`` pairs.
        gap_durations: ordered gap lengths, one more than the number of blocks.
        total_bars: expected length of the produced series.

    Returns:
        A position array of length ``total_bars``: gap, block, gap, block, ...,
        gap. Because the block and gap multisets are unchanged, so are
        n_trades, the duration multiset, the long/short mix and time in market.
    """
    if len(gap_durations) != len(block_profile) + 1:
        raise ValueError(f"expected {len(block_profile) + 1} gaps for {len(block_profile)} blocks")

    positions = np.zeros(total_bars, dtype=float)
    cursor = gap_durations[0]
    for (direction, duration), gap in zip(block_profile, gap_durations[1:]):
        positions[cursor : cursor + duration] = float(direction)
        cursor += duration + gap
    if cursor != total_bars:
        raise ValueError(f"layout consumed {cursor} bars but the window has {total_bars}")
    return positions


def placement_null_cardinality(decomposition: BlockDecomposition, algorithm: PlacementAlgorithm) -> float:
    """Number of distinct placements the null can reach (`m_t`).

    Block re-placement permutes the block order and, independently, the gap
    order: `n_blocks! * (n_blocks+1)!`. Circular rotation reaches exactly `T`.
    The value is what makes the Phipson-Smyth gap bound `1/(m_t+1)` auditable
    instead of merely asserted (T45 evidence).
    """
    if algorithm is PlacementAlgorithm.CIRCULAR_ROTATION:
        return float(decomposition.total_bars)
    if algorithm is PlacementAlgorithm.BLOCK_REPLACEMENT:
        n = decomposition.n_blocks
        # Computed in log space first: 170! already overflows float64.
        log_cardinality = math.lgamma(n + 1) + math.lgamma(n + 2)
        if log_cardinality > math.log(np.finfo(np.float64).max):
            return float("inf")
        return math.exp(log_cardinality)
    raise ValueError(f"Unknown placement algorithm: {algorithm}")


def generate_placement_null(
    observed_positions: NDArray[np.float64],
    decomposition: BlockDecomposition,
    n_monkeys: int,
    rng: np.random.Generator,
    algorithm: PlacementAlgorithm = PlacementAlgorithm.BLOCK_REPLACEMENT,
) -> NDArray[np.float64]:
    """Build ``n_monkeys`` null position series as COLUMNS of one matrix.

    Args:
        observed_positions: the real held-position series.
        decomposition: its block/gap decomposition.
        n_monkeys: number of replicates (B).
        rng: seeded generator — the whole null is reproducible from it.
        algorithm: BLOCK_REPLACEMENT (default) or the optional
            CIRCULAR_ROTATION variant.

    Returns:
        Array of shape ``(total_bars, n_monkeys)``.
    """
    if n_monkeys < 1:
        raise ValueError(f"n_monkeys must be positive, got {n_monkeys}")

    total_bars = decomposition.total_bars
    monkeys = np.zeros((total_bars, n_monkeys), dtype=float)

    if algorithm is PlacementAlgorithm.CIRCULAR_ROTATION:
        # The full rotation group, drawn with replacement: m_t + 1 = T.
        offsets = rng.integers(0, total_bars, size=n_monkeys)
        for column, offset in enumerate(offsets):
            monkeys[:, column] = np.roll(observed_positions, int(offset))
        return monkeys

    if algorithm is not PlacementAlgorithm.BLOCK_REPLACEMENT:
        raise ValueError(f"Unknown placement algorithm: {algorithm}")

    profile = tuple((block.direction, block.duration) for block in decomposition.blocks)
    gaps = np.asarray(decomposition.gap_durations, dtype=int)
    for column in range(n_monkeys):
        block_order = rng.permutation(len(profile))
        gap_order = rng.permutation(len(gaps))
        permuted_profile = tuple(profile[i] for i in block_order)
        permuted_gaps = tuple(int(gaps[i]) for i in gap_order)
        monkeys[:, column] = place_blocks(permuted_profile, permuted_gaps, total_bars)
    return monkeys


def score_position_matrix(
    backtester: Backtester,
    positions: NDArray[np.float64],
    index: pd.Index,
    log_returns: pd.Series,
    metric: MetricType,
    series_kind: ReturnSeriesKind = ReturnSeriesKind.IN_MARKET_BARS,
) -> ScoredColumns:
    """Score every column of a positions matrix through ONE backtest call.

    This is the single scoring path (DG11 "One scoring path"): the observed run
    is column 0 of the same matrix as the monkeys, so both are produced by this
    function, with the same costs, the same Contract A alignment and the same
    declared return series, by construction rather than by convention.

    ``IN_MARKET_BARS`` is the declared series: RS4 assigns resampling
    procedures the exposure-time series, and because block re-placement keeps
    the transition count identical across every column, the cost bars that
    series excludes are identical in number for the observed run and every
    monkey — the comparison stays like for like.

    Args:
        backtester: the pipeline backtester whose cost configuration defines
            the scoring. Its matrix cache is replaced by this call.
        positions: held positions, shape ``(n_bars, n_columns)``, column 0 the
            observed run.
        index: bar index the positions are aligned to.
        log_returns: the asset's log return series.
        metric: criterion metric.
        series_kind: return series each column's criterion is computed on.

    Returns:
        ``ScoredColumns`` with one criterion value and one trade count per
        column. A column whose declared series is empty scores ``np.nan`` — a
        failed replicate, which `resampling_p_value` excludes from the null and
        from the denominator rather than filling with 0.0 (DG2).
    """
    if positions.ndim != 2:
        raise ValueError(f"positions must be 2-D (bars x columns), got shape {positions.shape}")

    n_columns = positions.shape[1]
    positions_df = pd.DataFrame(
        positions,
        index=index,
        columns=[f"monkey_{i}" if i else "observed" for i in range(n_columns)],
    )
    backtester.run_backtest(positions_df, log_returns, signals_are_events=False)
    detailed_by_column = backtester.extract_trades(list(range(n_columns)))

    criterion_values = np.empty(n_columns, dtype=float)
    trade_counts = np.empty(n_columns, dtype=np.int64)
    for column in range(n_columns):
        series = ReturnSeriesProducer.from_backtest(backtester, column, series_kind)
        criterion_values[column] = (
            calculate_performance_metrics(series.values, metric, "log") if series.values.size else np.nan
        )
        trade_counts[column] = detailed_by_column[column].num_trades

    return ScoredColumns(
        criterion_values=criterion_values,
        trade_counts=trade_counts,
        series_kind=series_kind,
        scoring_function=SCORING_FUNCTION_NAME,
    )


def build_compound_null_declaration(
    decomposition: BlockDecomposition,
    algorithm: PlacementAlgorithm,
    n_monkeys: int,
) -> str:
    """Plain-language compound-null statement for the monkey test (VT3).

    A rejection means "there is edge" OR "the bars are not exchangeable within
    the window" — the report must state both branches, never just the first.
    """
    n_long, n_short = decomposition.long_short_mix
    return (
        f"Compound null: a significant monkey-test result means EITHER the strategy has genuine edge "
        f"OR the bar returns are not exchangeable within this window (trend, volatility clustering or "
        f"serial dependence). The null re-places the strategy's own {decomposition.n_blocks} trade blocks "
        f"({n_long} long, {n_short} short) and their {len(decomposition.gap_durations)} gap segments using "
        f"{algorithm.value} over {n_monkeys} replicates, holding n_trades, the full trade-duration multiset "
        f"and time in market ({decomposition.time_in_market:.1%}) fixed, and randomizing only the ORDER and "
        f"PLACEMENT of those blocks. It therefore does NOT certify entry/exit timing skill."
    )


def _duration_summary(decomposition: BlockDecomposition) -> Tuple[int, int, int]:
    """``(min, median, max)`` trade duration; all zeros when there are no trades."""
    durations = decomposition.duration_multiset
    if not durations:
        return 0, 0, 0
    return int(durations[0]), int(np.median(durations)), int(durations[-1])


def _empty_distribution() -> RandomDistributionStats:
    """Placeholder stats for a run where NO null distribution was drawn.

    Only reachable on the NOT_VALIDATABLE path, where `n_random_strategies` is
    0, `p_value` is NaN and `null_statistics` is empty — the zeros describe an
    absent distribution, they are never mistaken for a measured one.
    """
    return RandomDistributionStats(mean=0.0, std=0.0, min=0.0, max=0.0, p5=0.0, p95=0.0, skewness=0.0, kurtosis=0.0)


class MonkeyTestLayer(BaseValidationLayer):
    """Optional Monkey Test Layer — structure-preserving placement null (D4).

    Evaluates the real strategy and its null replicates over the same window
    (OOS only by default) and through the same single scoring call, so the
    comparison is between one strategy and re-placements of its own trades
    rather than between two differently-measured quantities.
    """

    def __init__(self):
        super().__init__("Monkey Test Layer (Optional)", "layer_6_monkey_test")

    def _execute_layer(
        self, context: LayerExecutionContext, config: Optional[MonkeyTestLayerConfig] = None, **layer_params
    ) -> MonkeyPlacementResults:
        """Run the block-re-placement monkey test.

        Args:
            context: Shared execution context.
            config: Monkey test configuration.
            **layer_params: Overrides applied onto ``config``.

        Returns:
            ``MonkeyPlacementResults`` carrying the verdict and the typed P5
            evidence (placement algorithm, block structure, measured
            granularity, compound-null declaration, scoring provenance).
        """
        if config is None:
            config = MonkeyTestLayerConfig()
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)

        print("Running monkey test with a structure-preserving block re-placement null...")

        best_params = self._resolve_best_params(context)
        eval_data = context.get_oos_data() if config.use_oos_only else context.data
        backtester = self._resolve_backtester(context, config)

        log_returns = eval_data.compute_log_returns()
        strategy = context.strategy_class(best_params)
        resolved = strategy.resolve_positions(eval_data.data, strategy.ALLOW_LONG, strategy.ALLOW_SHORT)
        observed_positions = resolved.reindex(log_returns.index).to_numpy(dtype=float)
        decomposition = extract_position_blocks(observed_positions)

        if decomposition.n_blocks < MIN_BLOCKS_FOR_PLACEMENT:
            return self._not_validatable_result(decomposition, config)

        rng = np.random.default_rng(context.random_state)
        monkeys = generate_placement_null(
            observed_positions=observed_positions,
            decomposition=decomposition,
            n_monkeys=config.n_monkey_strategies,
            rng=rng,
            algorithm=config.placement,
        )
        scored = score_position_matrix(
            backtester=backtester,
            positions=np.column_stack([observed_positions, monkeys]),
            index=log_returns.index,
            log_returns=log_returns,
            metric=config.metric,
            series_kind=ReturnSeriesKind.IN_MARKET_BARS,
        )

        observed_statistic = float(scored.criterion_values[0])
        null_statistics = scored.criterion_values[1:]
        resampling_result = resampling_p_value(
            observed_statistic,
            null_statistics,
            alternative_for_metric(config.metric),
            n_attempted=config.n_monkey_strategies,
        )

        valid_null = null_statistics[np.isfinite(null_statistics)]
        granularity = measure_granularity(
            criterion_values=null_statistics,
            window_bars=decomposition.total_bars,
            b=config.n_monkey_strategies,
            alpha=config.alpha,
            generator_id=_GRANULARITY_GENERATOR_ID,
            seed=int(context.random_state) if context.random_state is not None else 0,
        )

        is_significant = bool(resampling_result.p_value < config.alpha)
        result = MonkeyPlacementResults(
            original_performance=observed_statistic,
            percentile_rank=float(stats.percentileofscore(valid_null, observed_statistic)),
            p_value=resampling_result.p_value,
            is_significant=is_significant,
            random_distribution=self._distribution_stats(valid_null),
            n_random_strategies=resampling_result.n_valid,
            recommendation="PASS" if is_significant else "FAIL",
            oos_only=config.use_oos_only,
            series_kind=scored.series_kind,
            series_label=f"in-market {config.metric.value}",
            placement_algorithm=config.placement,
            n_blocks=decomposition.n_blocks,
            duration_multiset=decomposition.duration_multiset,
            long_short_mix=decomposition.long_short_mix,
            time_in_market=decomposition.time_in_market,
            placement_cardinality=placement_null_cardinality(decomposition, config.placement),
            null_statistics=tuple(float(value) for value in null_statistics),
            granularity=granularity,
            compound_null_declaration=build_compound_null_declaration(
                decomposition, config.placement, config.n_monkey_strategies
            ),
            scoring_provenance=ScoringProvenance(
                scoring_function=scored.scoring_function,
                series_kind=scored.series_kind,
                n_scored_columns=int(scored.criterion_values.size),
                observed_column=0,
            ),
            p_min=resampling_result.p_min,
            n_valid=resampling_result.n_valid,
            n_attempted=resampling_result.n_attempted,
            block_durations_summary=_duration_summary(decomposition),
        )

        print(f"   Monkey test complete: {result.recommendation}")
        print(f"   Blocks re-placed: {result.n_blocks}  |  time in market: {result.time_in_market:.1%}")
        print(f"   P-value: {result.p_value:.4f} (p_min={result.p_min:.4f}, n_valid={result.n_valid})")
        print(f"   Null granularity: {granularity.distinct_count} distinct values (recorded, not a gate)")

        return result

    @staticmethod
    def _resolve_best_params(context: LayerExecutionContext) -> Dict:
        """Best parameters from the shared optimization cache, or a fresh run."""
        optimization_cache = context.get_memory_cache().get("_optimization_cache", {})
        if optimization_cache:
            return optimization_cache[0]["best_params"]
        return context.optimizer.optimize(context.get_insample_data()).best_params

    @staticmethod
    def _resolve_backtester(context: LayerExecutionContext, config: MonkeyTestLayerConfig) -> Backtester:
        """The pipeline backtester whose costs define the scoring.

        Scoring reuses the pipeline's own backtester so the monkey statistics
        carry the same costs as every other layer's. Its matrix cache is
        replaced by the monkey run — safe because this layer is optional and
        runs last.
        """
        preferred = context.backtester_oos if config.use_oos_only else context.backtester_insample
        fallback = context.backtester_insample if config.use_oos_only else context.backtester_oos
        backtester = preferred if preferred is not None else fallback
        if backtester is None:
            raise ValueError(
                "MonkeyTestLayer needs a Backtester on the execution context "
                "(backtester_oos or backtester_insample); both are None"
            )
        return backtester

    @staticmethod
    def _distribution_stats(valid_null: NDArray[np.float64]) -> RandomDistributionStats:
        """Summary statistics of the VALID null draws (failed replicates excluded)."""
        return RandomDistributionStats(
            mean=float(np.mean(valid_null)),
            std=float(np.std(valid_null)),
            min=float(np.min(valid_null)),
            max=float(np.max(valid_null)),
            p5=float(np.percentile(valid_null, 5)),
            p95=float(np.percentile(valid_null, 95)),
            skewness=float(stats.skew(valid_null)),
            kurtosis=float(stats.kurtosis(valid_null)),
        )

    def _not_validatable_result(
        self, decomposition: BlockDecomposition, config: MonkeyTestLayerConfig
    ) -> MonkeyPlacementResults:
        """Degenerate input: fewer than two blocks leaves nothing to re-place."""
        print(
            f"   Monkey test NOT_VALIDATABLE: the observed run has {decomposition.n_blocks} trade block(s), "
            f"fewer than the {MIN_BLOCKS_FOR_PLACEMENT} needed to re-place anything."
        )
        return MonkeyPlacementResults(
            original_performance=float("nan"),
            percentile_rank=float("nan"),
            p_value=float("nan"),
            is_significant=False,
            random_distribution=_empty_distribution(),
            n_random_strategies=0,
            recommendation="NOT_VALIDATABLE",
            oos_only=config.use_oos_only,
            series_kind=ReturnSeriesKind.IN_MARKET_BARS,
            series_label=f"in-market {config.metric.value}",
            placement_algorithm=config.placement,
            n_blocks=decomposition.n_blocks,
            duration_multiset=decomposition.duration_multiset,
            long_short_mix=decomposition.long_short_mix,
            time_in_market=decomposition.time_in_market,
            placement_cardinality=placement_null_cardinality(decomposition, config.placement),
            compound_null_declaration=(
                f"NOT VALIDATABLE: the observed run has {decomposition.n_blocks} trade block(s), fewer than the "
                f"{MIN_BLOCKS_FOR_PLACEMENT} required to build a placement null. No p-value is reported; the "
                "compound null (edge OR non-exchangeable bars) was never tested."
            ),
            p_min=float("nan"),
            n_valid=0,
            n_attempted=config.n_monkey_strategies,
            block_durations_summary=_duration_summary(decomposition),
        )

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata.

        One matrix backtest is effectively free; the cost is the O(B*n) Python
        trade-extraction loop (~1s at B=1000, n=500).
        """
        return 1.0
