"""Monkey Test Layer (Optional) — structure-preserving exposure-segment null.

The monkey test asks "is there edge in general?". Answering that requires a
null that keeps what the strategy actually DID and randomizes only WHEN it did
it. D4 (revised 2026-08-24, superseding the 2026-08-21 *block* formulation)
makes the **exposure segment** the exchangeable unit: a maximal run of NON-ZERO
positions, carried VERBATIM including any direct reversal inside it. A segment
`(+1, +1, -1)` is ONE unit holding two trades and one two-cost reversal
junction; the null moves it, never takes it apart.

H0, restated: **the timing of exposure has no selectivity, conditional on the
full structure of the operative including reversals.**

Why the unit had to become the segment rather than the trade block:

* Gaps BETWEEN segments are flat runs, so they are `>= 1` bar by definition.
  Two segments can therefore never land adjacent, and the same-direction MERGE
  that silently destroyed `n_trades` and the duration multiset under the block
  formulation is impossible **by construction** — no rejection, no repair, no
  loss of uniformity over the group action.
* Every transition cost travels WITH its segment: 1 unit per entry, 2 per
  internal reversal, 1 per exit. Total cost is `2 * n_trades` in the observed
  column and in every replicate alike, so the columns are cost-exchangeable and
  the permutation p-value is exact for order-invariant criteria (TOTAL_RETURN, SHARPE_RATIO) and empirically calibrated for the path-dependent drawdown family (ROMAD, MAX_DRAWDOWN) — see the default-criterion N1 size study. Under the block formulation the in-market
  cost depended on how many zero-length gaps happened to fall between
  same-direction blocks, which made the test direction-mix dependent
  (conservative for long-only, ANTI-conservative for reversal-heavy runs).

Two window conventions keep every column comparable bar for bar:

* Contract A (D1) executes a position decided at bar `t` from bar `t+1`, so the
  engine DISCARDS the last decided bar. That bar is forced flat for every
  column including the observed, so no replicate can smuggle exposure into a
  bar the engine throws away.
* One further trailing bar is RESERVED flat, so the held series always ends
  flat and every trade pays its exit. Without it a layout that spends its whole
  end budget on the leading side escapes one exit charge, which is exactly the
  cost asymmetry above in a different disguise.

The sampler draws from `n_seg! * (n_seg-1)! * (end_budget + 1)` ASSIGNMENTS.
That number over-counts LAYOUTS whenever a segment value or a gap length
repeats, so it is an upper bound on distinct layouts — and therefore
`1/(assignments+1)` is a LOWER bound on the Phipson-Smyth (2010) gap between
the exact permutation p-value and the leading term `(b+1)/(m+1)`. Bounding a
gap from below proves nothing, so the reportability argument runs on the
DISTINCT-layout count instead, with the multiplicity factorials divided out
(`placement_distinct_layout_lower_bound`). Both numbers travel on the result.

Even on the smaller, honest count the correction is unreportable: the 12-segment
reference profile has 4.40e17 assignments but 7.63e12 distinct layouts, giving a
gap of 1.3e-13 — about 11 orders of magnitude below the resampling standard
error `sqrt(p(1-p)/B)` (~2.2e-2 at B=99) that actually limits the reported
p-value. So NO correction term is reported (T45 evidence, DG1).

The group is smaller than the block formulation's `n! * (n+1)!` by a factor
`n_seg * (n_seg+1) / (end_budget+1)`, so the stricter T45 phrasing — the gap
below one float64 ulp of a p=0.01 verdict — crosses over at 13 segments instead
of 12. The verdict is unchanged (the correction is unreportable either way),
but the numeric boundary moved and is asserted at its measured value. Circular
rotation — the superseded default — exposes at most `T` placements, so its gap
bound `0.5/T` is material (2e-3 at T=250) and a segment that wraps the series
boundary is split in two. It ships as an explicit opt-in variant, is never the
default, and is NOT structure-preserving.

There is no granularity-escalation ladder: granularity is MEASURED and RECORDED
on the result (SC9) and never changes a verdict. `NOT_VALIDATABLE` survives
only for degenerate inputs — fewer than `MIN_SEGMENTS_FOR_PLACEMENT` segments.

Within THIS LAYER, observed and null statistics are columns of ONE scored
matrix: a single `Backtester.run_backtest()` call plus one `extract_trades()`
call, with the same costs, alignment and return-series definition for every
column. That removes the pre-P5 second scoring path, whose inline
`signal * log_return` bar loop scored monkeys without costs and at bar
granularity while the observed run went through the engine at trade granularity
(registry item 12, measured 2.89x scale mismatch). The claim is scoped to the
layer on purpose: `TesterCore.run_monkey_test` in `tester.py` is a separate
legacy entry point with its own scoring, out of P5's manifest and untouched
here. The scoring runs on a PRIVATE `Backtester` cloned from the pipeline's
cost configuration, so the shared backtester's matrix cache — which other layers
and the report still read — is never replaced by the monkey run.

`MetricType.ROMAD_CAR` is REJECTED as a criterion (Benjamin, 2026-08-25); see
`_REJECTED_CRITERION_METRICS`.
"""

import math
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from src.core.backtest import Backtester
from src.core.cache.algo_registry import register_algo_token
from src.core.metrics import calculate_performance_metrics
from src.core.result_types.tester_results import RandomDistributionStats
from src.core.return_series import ReturnSeriesKind, ReturnSeriesProducer
from src.core.validation.base.config_classes import MonkeyTestLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.base.layer_base import BaseValidationLayer
from src.core.validation.results.monkey_test_results import (
    ExposureSegment,
    MonkeyPlacementResults,
    PlacementAlgorithm,
    ScoredColumns,
    ScoringProvenance,
    SegmentDecomposition,
)
from src.logger_instance import validation_logger
from src.preprocessing import MetricType
from src.simulation.calibration.granularity import GranularityResult, measure_granularity
from src.simulation.resampling import Alternative, ResamplingPValue, resampling_p_value

# D3: P5's cache token. Any persistently-cached monkey statistic invalidates
# when the placement null changes, because the token folds into config_hash.
# Bumped from `block_replacement_v1` when the exchangeable unit became the
# exposure segment (D4 revised 2026-08-24): the statistics are not comparable.
register_algo_token("monkey_placement", "segment_replacement_v1")

MIN_SEGMENTS_FOR_PLACEMENT = 2
"""Below two exposure segments the permutation group is too small for a
meaningful null.

Not "nothing to re-place": a lone segment can still slide over the pooled end
budget, so the group has `end_budget + 1` members. But with no second segment
there is no ORDER to permute and no interior gap to move, which is the
selectivity the test is asking about — the group collapses to a translation,
and a p-value read off `end_budget + 1` translations answers a different
question. The only honest verdict is NOT_VALIDATABLE, reported together with
the measured segment count. This is the ONLY surviving NOT_VALIDATABLE trigger
(D4 revised 2026-08-21)."""

RESERVED_TRAILING_FLAT_BARS = 2
"""Decided bars at the end of the window that carry no layout, for every column.

One is the bar Contract A discards outright (a position decided at the last bar
never executes). The second is a RESERVED flat bar that guarantees the held
series ends flat, so every trade pays its exit and the transition-cost count is
identical across columns. Both are forced flat for the OBSERVED column too, so
the columns stay comparable bar for bar."""

SCORING_FUNCTION_NAME = "monkey_test_layer.score_position_matrix"
"""The single scoring path. Recorded as provenance on every result so a second
path cannot be reintroduced without the DG11 assertions noticing."""

_GRANULARITY_GENERATOR_ID = "monkey_segment_replacement"

# Metrics where a LOWER value is better need the lower-tail alternative; using
# GREATER for all of them would silently invert the test for drawdown.
_LOWER_IS_BETTER_METRICS = frozenset({MetricType.MAX_DRAWDOWN})

# RS4 assigns equity-curve / drawdown / time-under-water criteria the CALENDAR
# series: a drawdown computed on in-market bars only would splice away the flat
# stretches the drawdown actually ran through. Everything else here is a
# resampling-family statistic and takes exposure time.
#
# ROMAD_CAR belongs to this family too and must be added back here the day it
# becomes an allowed criterion again (see _REJECTED_CRITERION_METRICS). It is
# left OUT while it is rejected so that no code path can obtain a series kind
# for a metric this layer refuses to score.
_DRAWDOWN_FAMILY_METRICS = frozenset({MetricType.ROMAD, MetricType.MAX_DRAWDOWN})

_REJECTED_CRITERION_METRICS = {
    MetricType.ROMAD_CAR: (
        "calculate_performance_metrics does not forward use_permutations to the romad_car branch, so the criterion "
        "re-enters the UNSEEDED Vince Monte Carlo (~9.6k simulated paths per scored column, B+1 columns per run): "
        "the p-value is neither reproducible from the layer seed nor affordable. It also inherits the open F7-c "
        "CAGR-horizon defect. metrics.py is outside this change's manifest, so the metric is refused rather than "
        "silently scored"
    )
}
"""Criteria the monkey test refuses, with the reason it reports (2026-08-25).

Rejected here rather than in ``MonkeyTestLayerConfig`` because the config is a
plain dataclass shared with callers that never reach this layer."""


def alternative_for_metric(metric: MetricType) -> Alternative:
    """Tail direction the criterion metric implies (DG1)."""
    return Alternative.LESS if metric in _LOWER_IS_BETTER_METRICS else Alternative.GREATER


def series_kind_for_metric(metric: MetricType) -> ReturnSeriesKind:
    """Return series RS4 assigns this criterion's family (W1).

    Drawdown and equity-curve criteria consume ``ALL_BARS``; resampling-family
    criteria consume ``IN_MARKET_BARS``. The choice is a pure function of the
    metric, so the observed column and every replicate are scored on the same
    series by construction.

    This is also the layer's single criterion GATE: it is called before any
    null is generated, and a rejected metric raises here rather than reaching
    the scoring path.

    Raises:
        ValueError: if ``metric`` is in ``_REJECTED_CRITERION_METRICS``.
    """
    if metric in _REJECTED_CRITERION_METRICS:
        raise ValueError(
            f"{metric.value} is not an allowed monkey-test criterion: {_REJECTED_CRITERION_METRICS[metric]}. "
            f"Use one of {sorted(m.value for m in MetricType if m not in _REJECTED_CRITERION_METRICS)}."
        )
    return ReturnSeriesKind.ALL_BARS if metric in _DRAWDOWN_FAMILY_METRICS else ReturnSeriesKind.IN_MARKET_BARS


def extract_exposure_segments(layout: NDArray[np.float64]) -> SegmentDecomposition:
    """Decompose a layout window into exposure segments and gaps.

    Args:
        layout: held positions over the LAYOUT window, values in {-1, 0, 1}.

    Returns:
        A ``SegmentDecomposition`` whose segments, interior gaps and pooled end
        budget reconstruct the window exactly. Each segment carries its internal
        position sequence verbatim, so a direct reversal stays inside the unit
        that is re-placed rather than becoming a zero-length gap between two
        units.

    Raises:
        ValueError: if any bar carries a position outside {-1, 0, 1}.
    """
    values = np.asarray(layout, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"layout must be 1-D, got shape {values.shape}")
    if not np.all(np.isin(values, (-1.0, 0.0, 1.0))):
        offending = np.unique(values[~np.isin(values, (-1.0, 0.0, 1.0))])
        raise ValueError(f"layout must hold only -1, 0 or 1; found {offending}")

    signs = np.sign(values).astype(int)
    layout_bars = int(signs.size)
    segments: List[ExposureSegment] = []
    interior_gaps: List[int] = []

    index = 0
    leading_flat = 0
    pending_gap = 0
    while index < layout_bars:
        if signs[index] == 0:
            if segments:
                pending_gap += 1
            else:
                leading_flat += 1
            index += 1
            continue
        if segments:
            interior_gaps.append(pending_gap)
            pending_gap = 0
        start = index
        while index < layout_bars and signs[index] != 0:
            index += 1
        segments.append(ExposureSegment(values=tuple(int(sign) for sign in signs[start:index])))
    trailing_flat = pending_gap

    return SegmentDecomposition(
        segments=tuple(segments),
        interior_gaps=tuple(interior_gaps),
        end_budget=leading_flat + trailing_flat,
        layout_bars=layout_bars,
    )


def place_segments(
    segments: Tuple[ExposureSegment, ...],
    interior_gaps: Tuple[int, ...],
    leading_flat: int,
    layout_bars: int,
) -> NDArray[np.float64]:
    """Lay an ordered segment sequence and gap sequence out into a layout window.

    Args:
        segments: ordered exposure segments, each laid out verbatim.
        interior_gaps: ordered gap lengths, one FEWER than the segments.
        leading_flat: flat bars before the first segment; the rest of the end
            budget becomes the trailing flat run.
        layout_bars: expected length of the produced window.

    Returns:
        A position array of length ``layout_bars``: leading flat, segment, gap,
        segment, ..., segment, trailing flat. Because the segment and gap
        multisets are unchanged and every interior gap is at least 1, so are
        n_trades, the trade-duration multiset, the long/short bar mix, time in
        market and the transition-cost count.
    """
    if len(interior_gaps) != max(len(segments) - 1, 0):
        raise ValueError(f"expected {max(len(segments) - 1, 0)} interior gaps for {len(segments)} segments")
    if leading_flat < 0:
        raise ValueError(f"leading_flat must be non-negative, got {leading_flat}")

    positions = np.zeros(layout_bars, dtype=float)
    cursor = leading_flat
    for position, segment in enumerate(segments):
        end = cursor + segment.duration
        if end > layout_bars:
            raise ValueError(f"layout overflowed: segment {position} would end at bar {end} of {layout_bars}")
        positions[cursor:end] = np.asarray(segment.values, dtype=float)
        cursor = end
        if position < len(interior_gaps):
            cursor += interior_gaps[position]
    return positions


def _exp_or_inf(log_value: float) -> float:
    """``exp`` in float64, saturating to +inf instead of raising (170! overflows)."""
    if log_value > math.log(np.finfo(np.float64).max):
        return float("inf")
    return math.exp(log_value)


def placement_assignment_count(decomposition: SegmentDecomposition, algorithm: PlacementAlgorithm) -> float:
    """Size of the group action the sampler draws from.

    Segment re-placement draws a segment order, an independent interior-gap
    order and an end split: `n_seg! * (n_seg-1)! * (end_budget + 1)`. Circular
    rotation draws one of `T` offsets.

    This is what the SAMPLER sees, not what the Phipson-Smyth argument may use:
    repeated segment values or repeated gap lengths map several assignments
    onto ONE layout, so this is an upper bound on distinct layouts and
    `1/(count+1)` computed from it is a LOWER bound on the gap — the unsafe
    direction. Use ``placement_distinct_layout_lower_bound`` for that argument.
    """
    if algorithm is PlacementAlgorithm.CIRCULAR_ROTATION:
        return float(decomposition.layout_bars)
    if algorithm is PlacementAlgorithm.SEGMENT_REPLACEMENT:
        n = decomposition.n_segments
        # Computed in log space first: 170! already overflows float64.
        return _exp_or_inf(math.lgamma(n + 1) + math.lgamma(max(n - 1, 0) + 1) + math.log(decomposition.end_budget + 1))
    raise ValueError(f"Unknown placement algorithm: {algorithm}")


def placement_distinct_layout_lower_bound(decomposition: SegmentDecomposition, algorithm: PlacementAlgorithm) -> float:
    """Lower bound on the number of DISTINCT layouts the null can reach (`m_t`).

    This is the count the Phipson-Smyth gap bound `1/(m_t+1)` must be computed
    from. A smaller group means a WIDER gap, so the bound has to be approached
    from below; the assignment count approaches it from above and would flatter
    the argument.

    For segment re-placement the multiplicity factorials are divided out:
    `n_seg!/prod(segment multiplicities)! * (n_seg-1)!/prod(gap
    multiplicities)! * (end_budget + 1)`. Each distinct (segment sequence, gap
    sequence, end split) triple lays out to a distinct window — interior gaps
    are `>= 1`, so a layout decomposes back uniquely — which makes this the
    exact distinct-layout count for this algorithm, and therefore a valid
    lower bound.

    For circular rotation the orbit of a layout under the `T` rotations has
    size `T/k` for some `k`, and a layout invariant under a rotation of period
    `p` repeats its cyclic run pattern `T/p` times, so `T/p <= n_seg`. Hence
    at least `T / n_seg` distinct rotations — the honest floor for a variant
    whose gap is material anyway.
    """
    if algorithm is PlacementAlgorithm.CIRCULAR_ROTATION:
        if decomposition.n_segments == 0:
            return 1.0
        return float(decomposition.layout_bars) / decomposition.n_segments
    if algorithm is PlacementAlgorithm.SEGMENT_REPLACEMENT:
        n = decomposition.n_segments
        segment_multiplicities = Counter(segment.values for segment in decomposition.segments)
        gap_multiplicities = Counter(decomposition.interior_gaps)
        log_distinct = math.lgamma(n + 1) - sum(math.lgamma(m + 1) for m in segment_multiplicities.values())
        log_distinct += math.lgamma(max(n - 1, 0) + 1) - sum(math.lgamma(k + 1) for k in gap_multiplicities.values())
        log_distinct += math.log(decomposition.end_budget + 1)
        return _exp_or_inf(log_distinct)
    raise ValueError(f"Unknown placement algorithm: {algorithm}")


def generate_placement_null(
    observed_layout: NDArray[np.float64],
    decomposition: SegmentDecomposition,
    n_monkeys: int,
    rng: np.random.Generator,
    algorithm: PlacementAlgorithm = PlacementAlgorithm.SEGMENT_REPLACEMENT,
) -> NDArray[np.float64]:
    """Build ``n_monkeys`` null layout windows as COLUMNS of one matrix.

    Every SEGMENT_REPLACEMENT column is validated by RE-EXTRACTING it and
    comparing its ``LayoutInvariants`` against the observed decomposition's.
    The construction already makes a mismatch impossible, so the guard is a
    standing proof rather than a repair step — it raises on any divergence and
    never patches a column (a silently repaired replicate would break the
    uniformity the exactness argument rests on).

    Args:
        observed_layout: the real held-position series over the layout window.
        decomposition: its segment/gap decomposition.
        n_monkeys: number of replicates (B).
        rng: seeded generator — the whole null is reproducible from it.
        algorithm: SEGMENT_REPLACEMENT (default) or the optional
            CIRCULAR_ROTATION variant, which is NOT structure-preserving and
            is therefore excluded from the round-trip guard.

    Returns:
        Array of shape ``(layout_bars, n_monkeys)``.

    Raises:
        ValueError: if ``n_monkeys`` is not positive, or if a generated column
            fails the round-trip guard.
    """
    if n_monkeys < 1:
        raise ValueError(f"n_monkeys must be positive, got {n_monkeys}")

    layout_bars = decomposition.layout_bars
    monkeys = np.zeros((layout_bars, n_monkeys), dtype=float)

    if algorithm is PlacementAlgorithm.CIRCULAR_ROTATION:
        # The full rotation group, drawn with replacement: it has exactly T
        # members, so m_t = T (T45). Rotation splits a segment that wraps the
        # boundary, so no round-trip guard applies to it.
        offsets = rng.integers(0, layout_bars, size=n_monkeys)
        for column, offset in enumerate(offsets):
            monkeys[:, column] = np.roll(observed_layout, int(offset))
        return monkeys

    if algorithm is not PlacementAlgorithm.SEGMENT_REPLACEMENT:
        raise ValueError(f"Unknown placement algorithm: {algorithm}")

    expected = decomposition.invariants
    segments = decomposition.segments
    gaps = np.asarray(decomposition.interior_gaps, dtype=int)
    for column in range(n_monkeys):
        segment_order = rng.permutation(len(segments))
        gap_order = rng.permutation(len(gaps))
        # The pooled end budget is split uniformly at random over its
        # `end_budget + 1` splits; either end may receive 0 bars.
        leading_flat = int(rng.integers(0, decomposition.end_budget + 1))
        layout = place_segments(
            segments=tuple(segments[i] for i in segment_order),
            interior_gaps=tuple(int(gaps[i]) for i in gap_order),
            leading_flat=leading_flat,
            layout_bars=layout_bars,
        )
        actual = extract_exposure_segments(layout).invariants
        if actual != expected:
            raise ValueError(
                f"placement round-trip guard failed on replicate {column}: the laid-out column re-extracts to "
                f"{actual}, which is not exchangeable with the observed layout {expected}"
            )
        monkeys[:, column] = layout
    return monkeys


def build_position_matrix(
    observed_layout: NDArray[np.float64],
    monkeys: NDArray[np.float64],
    total_bars: int,
) -> NDArray[np.float64]:
    """Assemble the decided-position matrix scored in one backtest call.

    Column 0 is the observed layout, columns 1.. are the replicates, and the
    final ``RESERVED_TRAILING_FLAT_BARS`` decided bars are flat for EVERY
    column: one because Contract A discards it, one so the held series ends
    flat and every trade pays its exit (F3). Forcing them identically is what
    makes time in market and the transition-cost count identical across columns
    by construction rather than by fixture design.
    """
    layout_bars = observed_layout.size
    if monkeys.shape[0] != layout_bars:
        raise ValueError(f"monkeys cover {monkeys.shape[0]} bars but the observed layout covers {layout_bars}")
    if total_bars != layout_bars + RESERVED_TRAILING_FLAT_BARS:
        raise ValueError(
            f"total_bars must be layout_bars + {RESERVED_TRAILING_FLAT_BARS} = "
            f"{layout_bars + RESERVED_TRAILING_FLAT_BARS}, got {total_bars}"
        )
    positions = np.zeros((total_bars, monkeys.shape[1] + 1), dtype=float)
    positions[:layout_bars, 0] = observed_layout
    positions[:layout_bars, 1:] = monkeys
    return positions


def score_position_matrix(
    backtester: Backtester,
    positions: NDArray[np.float64],
    index: pd.Index,
    log_returns: pd.Series,
    metric: MetricType,
    series_kind: ReturnSeriesKind,
) -> ScoredColumns:
    """Score every column of a positions matrix through ONE backtest call.

    This is the single scoring path (DG11 "One scoring path"): the observed run
    is column 0 of the same matrix as the monkeys, so both are produced by this
    function, with the same costs, the same Contract A alignment and the same
    declared return series, by construction rather than by convention.

    The criterion is computed with ``use_permutations=False`` so it is a
    deterministic function of the column's returns. The default ROMAD path
    otherwise runs an unseeded Monte Carlo drawdown estimate per column, which
    made the p-value irreproducible from the layer's seed and cost roughly a
    thousand simulations per replicate.

    Args:
        backtester: the backtester whose cost configuration defines the
            scoring. Its matrix cache is replaced by this call, so callers pass
            a PRIVATE instance rather than a shared pipeline backtester.
        positions: decided positions, shape ``(n_bars, n_columns)``, column 0
            the observed run.
        index: bar index the positions are aligned to.
        log_returns: the asset's log return series.
        metric: criterion metric.
        series_kind: return series each column's criterion is computed on, as
            assigned by ``series_kind_for_metric`` — the same for every column.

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
            calculate_performance_metrics(series.values, metric, "log", use_permutations=False)
            if series.values.size
            else np.nan
        )
        trade_counts[column] = detailed_by_column[column].num_trades

    return ScoredColumns(
        criterion_values=criterion_values,
        trade_counts=trade_counts,
        series_kind=series_kind,
        scoring_function=SCORING_FUNCTION_NAME,
    )


def build_compound_null_declaration(
    decomposition: SegmentDecomposition,
    algorithm: PlacementAlgorithm,
    n_monkeys: int,
) -> str:
    """Plain-language compound-null statement for the monkey test (VT3).

    A rejection means "there is edge" OR "the bars are not exchangeable within
    the window" — the report must state both branches, never just the first.
    """
    n_long_bars, n_short_bars = decomposition.long_short_mix
    return (
        f"Compound null: the timing of exposure has no selectivity, conditional on the full structure of the "
        f"operative including reversals. A significant monkey-test result therefore means EITHER the strategy "
        f"has genuine edge OR the bar returns are not exchangeable within this window (trend, volatility "
        f"clustering or serial dependence). The null re-places the strategy's own {decomposition.n_segments} "
        f"exposure segments — carrying {decomposition.n_trades} trades and {decomposition.n_reversals} direct "
        f"reversals verbatim, {n_long_bars} long and {n_short_bars} short bars — together with their "
        f"{len(decomposition.interior_gaps)} interior gaps and a {decomposition.end_budget}-bar end budget, using "
        f"{algorithm.value} over {n_monkeys} replicates. n_trades, the full trade-duration multiset, time in "
        f"market ({decomposition.time_in_market_layout:.1%} of the layout window) and the transition-cost count "
        f"({decomposition.transition_cost_units} units) are held fixed; only the ORDER and PLACEMENT of the "
        f"segments vary. It therefore does NOT certify entry/exit timing skill."
    )


def _duration_summary(decomposition: SegmentDecomposition) -> Tuple[int, int, int]:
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


@dataclass(frozen=True)
class _EvaluationInputs:
    """The evaluation window's backtester, log returns and decided positions."""

    backtester: Backtester
    log_returns: pd.Series
    decided_positions: NDArray[np.float64]


class MonkeyTestLayer(BaseValidationLayer):
    """Optional Monkey Test Layer — exposure-segment placement null (D4).

    Evaluates the real strategy and its null replicates over the same window
    (OOS only by default) and through the same single scoring call, so the
    comparison is between one strategy and re-placements of its own exposure
    segments rather than between two differently-measured quantities.
    """

    def __init__(self):
        super().__init__("Monkey Test Layer (Optional)", "layer_6_monkey_test")

    def _execute_layer(
        self, context: LayerExecutionContext, config: Optional[MonkeyTestLayerConfig] = None, **layer_params
    ) -> MonkeyPlacementResults:
        """Run the exposure-segment re-placement monkey test.

        Args:
            context: Shared execution context.
            config: Monkey test configuration.
            **layer_params: Overrides applied onto ``config``.

        Returns:
            ``MonkeyPlacementResults`` carrying the verdict and the typed P5
            evidence (placement algorithm, segment structure, measured
            granularity, compound-null declaration, scoring provenance).

        Raises:
            ValueError: if the window is too short to hold a layout, or if the
                OBSERVED criterion is not finite — a non-finite observed
                statistic cannot be ranked against the null, and reporting it
                as a verdict would fabricate one.
        """
        config = self._config_with_overrides(config, layer_params)

        validation_logger.log_progress(
            "Running monkey test with a structure-preserving exposure-segment re-placement null..."
        )

        # The criterion gate runs FIRST: a rejected metric must not cost a
        # backtest, and it must not depend on the window being long enough.
        series_kind = series_kind_for_metric(config.metric)
        random_seed = self._resolve_seed(context)

        inputs = self._evaluation_inputs(context, config)
        total_bars = int(inputs.decided_positions.size)
        observed_layout = self._observed_layout(inputs.decided_positions, config)
        layout_bars = int(observed_layout.size)
        decomposition = extract_exposure_segments(observed_layout)

        if decomposition.n_segments < MIN_SEGMENTS_FOR_PLACEMENT:
            not_validatable_result = self._not_validatable_result(decomposition, config, random_seed)
            self._generate_phase_report_if_enabled(context, not_validatable_result)
            return not_validatable_result

        rng = np.random.default_rng(random_seed)
        monkeys = generate_placement_null(
            observed_layout=observed_layout,
            decomposition=decomposition,
            n_monkeys=config.n_monkey_strategies,
            rng=rng,
            algorithm=config.placement,
        )
        scored = score_position_matrix(
            backtester=inputs.backtester,
            positions=build_position_matrix(observed_layout, monkeys, total_bars),
            index=inputs.log_returns.index,
            log_returns=inputs.log_returns,
            metric=config.metric,
            series_kind=series_kind,
        )

        observed_statistic = float(scored.criterion_values[0])
        self._require_finite_observed(observed_statistic, config, series_kind)
        null_statistics = scored.criterion_values[1:]
        resampling_result = resampling_p_value(
            observed_statistic,
            null_statistics,
            alternative_for_metric(config.metric),
            n_attempted=config.n_monkey_strategies,
        )

        # Failed replicates are excluded BEFORE granularity is measured: every
        # NaN survives `measure_granularity`'s de-duplication as its own value,
        # so an unfiltered array reports failures as achievable criterion
        # values and inflates the very number that describes the null's
        # resolution. `b` follows the surviving count, as DG2 requires.
        valid_null = null_statistics[np.isfinite(null_statistics)]
        granularity = measure_granularity(
            criterion_values=valid_null,
            window_bars=layout_bars,
            b=int(valid_null.size),
            alpha=config.alpha,
            generator_id=_GRANULARITY_GENERATOR_ID,
            seed=random_seed,
        )

        result = self._build_result(
            scored,
            config,
            decomposition,
            resampling_result,
            granularity,
            observed_statistic,
            null_statistics,
            random_seed,
        )
        self._log_completion(result, granularity)

        self._generate_phase_report_if_enabled(context, result)
        return result

    @staticmethod
    def _config_with_overrides(config: Optional[MonkeyTestLayerConfig], layer_params: Dict) -> MonkeyTestLayerConfig:
        """The given config (a default one when None) with every matching ``layer_params`` key applied."""
        if config is None:
            config = MonkeyTestLayerConfig()
        for key, value in layer_params.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config

    @staticmethod
    def _require_finite_observed(
        observed_statistic: float, config: MonkeyTestLayerConfig, series_kind: ReturnSeriesKind
    ) -> None:
        """Refuse to rank a non-finite observed criterion against the null."""
        if not np.isfinite(observed_statistic):
            # W2: a NaN/Inf observed statistic compares FALSE against every null
            # draw, which would hand back p = 1/(B+1) — the strongest possible
            # rejection — from an absent statistic. Fail loudly instead.
            raise ValueError(
                f"the observed {config.metric.value} criterion on the {series_kind.value} series is "
                f"{observed_statistic}, which cannot be ranked against the null; refusing to report a verdict"
            )

    def _evaluation_inputs(self, context: LayerExecutionContext, config: MonkeyTestLayerConfig) -> _EvaluationInputs:
        """Resolve the window, backtester and the strategy's decided positions on it."""
        best_params = self._resolve_best_params(context)
        eval_data = context.get_oos_data() if config.use_oos_only else context.data
        backtester = self._private_backtester(context, config)

        log_returns = eval_data.compute_log_returns()
        strategy = context.strategy_class(best_params)
        resolved = strategy.resolve_positions(eval_data.data, strategy.ALLOW_LONG, strategy.ALLOW_SHORT)
        decided_positions = resolved.reindex(log_returns.index).to_numpy(dtype=float)
        return _EvaluationInputs(backtester=backtester, log_returns=log_returns, decided_positions=decided_positions)

    @staticmethod
    def _observed_layout(decided_positions: NDArray[np.float64], config: MonkeyTestLayerConfig) -> NDArray[np.float64]:
        """The decided positions without the reserved trailing flat bars."""
        total_bars = int(decided_positions.size)
        layout_bars = total_bars - RESERVED_TRAILING_FLAT_BARS
        if layout_bars < 1:
            raise ValueError(
                f"the monkey test needs more than {RESERVED_TRAILING_FLAT_BARS} bars to lay out a null; "
                f"the {'OOS' if config.use_oos_only else 'full'} window has {total_bars}"
            )
        # F3: the trailing decided bars are forced flat for EVERY column, the
        # observed one included, so no column can hold exposure the engine
        # discards and no column escapes an exit charge.
        return decided_positions[:layout_bars]

    @staticmethod
    def _build_result(
        scored: ScoredColumns,
        config: MonkeyTestLayerConfig,
        decomposition: SegmentDecomposition,
        resampling_result: ResamplingPValue,
        granularity: GranularityResult,
        observed_statistic: float,
        null_statistics: NDArray[np.float64],
        random_seed: int,
    ) -> MonkeyPlacementResults:
        """Assemble the typed verdict and its P5 evidence."""
        valid_null = null_statistics[np.isfinite(null_statistics)]
        is_significant = bool(resampling_result.p_value < config.alpha)
        result = MonkeyPlacementResults(
            original_performance=observed_statistic,
            percentile_rank=float(stats.percentileofscore(valid_null, observed_statistic)),
            p_value=resampling_result.p_value,
            is_significant=is_significant,
            random_distribution=MonkeyTestLayer._distribution_stats(valid_null),
            n_random_strategies=resampling_result.n_valid,
            recommendation="PASS" if is_significant else "FAIL",
            oos_only=config.use_oos_only,
            series_kind=scored.series_kind,
            series_label=f"{scored.series_kind.value} {config.metric.value}",
            placement_algorithm=config.placement,
            n_segments=decomposition.n_segments,
            n_trades=decomposition.n_trades,
            n_reversals=decomposition.n_reversals,
            duration_multiset=decomposition.duration_multiset,
            segment_multiset=decomposition.segment_multiset,
            interior_gap_multiset=tuple(sorted(decomposition.interior_gaps)),
            end_budget=decomposition.end_budget,
            long_short_mix=decomposition.long_short_mix,
            time_in_market_layout=decomposition.time_in_market_layout,
            transition_cost_units=decomposition.transition_cost_units,
            layout_bars=decomposition.layout_bars,
            placement_assignments=placement_assignment_count(decomposition, config.placement),
            placement_distinct_layouts_lower_bound=placement_distinct_layout_lower_bound(
                decomposition, config.placement
            ),
            random_seed=random_seed,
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
            trade_durations_summary=_duration_summary(decomposition),
        )
        return result

    @staticmethod
    def _log_completion(result: MonkeyPlacementResults, granularity: GranularityResult) -> None:
        """Log the verdict, the re-placed structure, the p-value and the null granularity."""
        validation_logger.log_progress(f"Monkey test complete: {result.recommendation}")
        validation_logger.log_progress(
            f"Segments re-placed: {result.n_segments} ({result.n_trades} trades, "
            f"{result.n_reversals} reversals)  |  time in market: {result.time_in_market_layout:.1%}"
        )
        validation_logger.log_progress(
            f"P-value: {result.p_value:.4f} (p_min={result.p_min:.4f}, n_valid={result.n_valid})"
        )
        validation_logger.log_progress(
            f"Null granularity: {granularity.distinct_count} distinct values (recorded, not a gate)"
        )

    def _generate_phase_report_if_enabled(self, context: LayerExecutionContext, result: MonkeyPlacementResults) -> None:
        """Generate the Phase 6 monkey-test detailed report, gated exactly like
        every other layer's `enable_phase_reports`/`output_dir` check (11.16).
        """
        if context.enable_phase_reports and context.output_dir:
            validation_logger.log_progress("Generating Phase 6 monkey-test report...")
            try:
                report_path = self._generate_phase_report(context, result)
                if report_path:
                    validation_logger.log_progress(f"Phase 6 report generated: {report_path}")
                    result.detailed_report_path = str(report_path)
                else:
                    validation_logger.log_progress("Phase 6 report generation returned None")
            except Exception as e:
                validation_logger.log_progress(f"Phase 6 report generation failed with error: {e}")
                traceback.print_exc()

    def _generate_phase_report(
        self, context: LayerExecutionContext, monkey_result: MonkeyPlacementResults
    ) -> Optional[Path]:
        """Generate the detailed Phase 6 monkey-test report.

        Args:
            context: Execution context with strategy info and output directory.
            monkey_result: Result from the exposure-segment placement test.

        Returns:
            Path to the generated report, or None on failure.
        """
        if context.output_dir is None:
            return None

        try:
            from src.visualization.generators.phase_generators.monkey_test_report_generator import (
                MonkeyTestReportGenerator,
            )

            report_generator = MonkeyTestReportGenerator()

            strategy_info = {
                "name": context.strategy_name or "Unknown Strategy",
                "description": "Phase 6 monkey test — exposure-segment placement null",
                "parameters": {},
            }

            strategy_safe_name = (context.strategy_name or "strategy").replace(" ", "_").lower()
            report_path = context.output_dir / f"{strategy_safe_name}_phase6_monkey_test.html"

            generated_path = report_generator.generate_phase_report(
                monkey_results=monkey_result,
                output_path=report_path,
                strategy_info=strategy_info,
                title=f"{strategy_info['name']} - Phase 6: Monkey Test",
            )

            validation_logger.log_progress(f"Generated Phase 6 report: {generated_path.name}")
            return generated_path

        except Exception as e:
            validation_logger.log_progress(f"Failed to generate Phase 6 report: {str(e)}")
            traceback.print_exc()
            return None

    @staticmethod
    def _resolve_seed(context: LayerExecutionContext) -> int:
        """The seed the null is drawn from, always a concrete number.

        When the context carries no ``random_state``, one is drawn ONCE from OS
        entropy and returned, so the seed recorded on the result is the seed
        the run actually used. Passing ``None`` straight to
        ``default_rng`` and recording a placeholder ``0`` alongside it — the
        pre-fix behaviour — produced a result whose recorded seed replays a
        DIFFERENT null than the one it reports.
        """
        if context.random_state is not None:
            return int(context.random_state)
        return int(np.random.SeedSequence().entropy)

    @staticmethod
    def _resolve_best_params(context: LayerExecutionContext) -> Dict:
        """Best parameters from the shared optimization cache, or a fresh run."""
        optimization_cache = context.get_memory_cache().get("_optimization_cache", {})
        if optimization_cache:
            return optimization_cache[0]["best_params"]
        return context.optimizer.optimize(context.get_insample_data()).best_params

    @staticmethod
    def _private_backtester(context: LayerExecutionContext, config: MonkeyTestLayerConfig) -> Backtester:
        """A PRIVATE backtester carrying the pipeline's exact cost configuration.

        Scoring must charge the same costs as every other layer, so the cost
        fields are cloned from the pipeline's own backtester. It must NOT be
        the same object: ``score_position_matrix`` replaces the instance's
        matrix cache with a (B+1)-column run, and other layers and the report
        still read the single-strategy cache the pipeline left there (W4).
        """
        preferred = context.backtester_oos if config.use_oos_only else context.backtester_insample
        fallback = context.backtester_insample if config.use_oos_only else context.backtester_oos
        source = preferred if preferred is not None else fallback
        if source is None:
            raise ValueError(
                "MonkeyTestLayer needs a Backtester on the execution context "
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

    @staticmethod
    def _distribution_stats(valid_null: NDArray[np.float64]) -> RandomDistributionStats:
        """Summary statistics of the VALID null draws (failed replicates excluded).

        An empty array — every replicate failed — degrades to the documented
        absent-distribution placeholder instead of raising out of ``np.min``.
        NaN would read better but ``RandomDistributionStats`` rejects it: its
        ``__post_init__`` requires ``min <= p5 <= mean <= p95 <= max``, and
        every NaN comparison is False. The placeholder is not mistakable for a
        measurement because it is only reachable when ``n_valid`` is 0, which
        the result reports alongside it.
        """
        if valid_null.size == 0:
            return _empty_distribution()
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
        self, decomposition: SegmentDecomposition, config: MonkeyTestLayerConfig, random_seed: int
    ) -> MonkeyPlacementResults:
        """Degenerate input: the permutation group is too small for a null."""
        validation_logger.log_progress(
            f"Monkey test NOT_VALIDATABLE: the observed run has {decomposition.n_segments} exposure segment(s), "
            f"fewer than the {MIN_SEGMENTS_FOR_PLACEMENT} needed for a permutation group with an order to permute."
        )
        series_kind = series_kind_for_metric(config.metric)
        return MonkeyPlacementResults(
            original_performance=float("nan"),
            percentile_rank=float("nan"),
            p_value=float("nan"),
            is_significant=False,
            random_distribution=_empty_distribution(),
            n_random_strategies=0,
            recommendation="NOT_VALIDATABLE",
            oos_only=config.use_oos_only,
            series_kind=series_kind,
            series_label=f"{series_kind.value} {config.metric.value}",
            placement_algorithm=config.placement,
            n_segments=decomposition.n_segments,
            n_trades=decomposition.n_trades,
            n_reversals=decomposition.n_reversals,
            duration_multiset=decomposition.duration_multiset,
            segment_multiset=decomposition.segment_multiset,
            interior_gap_multiset=tuple(sorted(decomposition.interior_gaps)),
            end_budget=decomposition.end_budget,
            long_short_mix=decomposition.long_short_mix,
            time_in_market_layout=decomposition.time_in_market_layout,
            transition_cost_units=decomposition.transition_cost_units,
            layout_bars=decomposition.layout_bars,
            placement_assignments=placement_assignment_count(decomposition, config.placement),
            placement_distinct_layouts_lower_bound=placement_distinct_layout_lower_bound(
                decomposition, config.placement
            ),
            random_seed=random_seed,
            compound_null_declaration=(
                f"NOT VALIDATABLE: the observed run has {decomposition.n_segments} exposure segment(s), fewer than "
                f"the {MIN_SEGMENTS_FOR_PLACEMENT} required for a permutation group that can express selectivity. "
                f"The permutation group is too small for a meaningful null: the segment(s) can still slide over the "
                f"end budget in {decomposition.end_budget + 1} ways, but with no second segment there is no order to "
                f"permute and no interior gap to move. No p-value is reported; the compound null (edge OR "
                "non-exchangeable bars) was never tested."
            ),
            p_min=float("nan"),
            n_valid=0,
            n_attempted=config.n_monkey_strategies,
            trade_durations_summary=_duration_summary(decomposition),
        )

    def _estimate_computation_time(self) -> float:
        """Estimate computation time for caching metadata.

        One matrix backtest is effectively free; the cost is the O(B*n) Python
        trade-extraction loop (~1s at B=999, n=500).
        """
        return 1.0
