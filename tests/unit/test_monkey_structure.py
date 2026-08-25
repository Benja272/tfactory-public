"""P5 structural tests for the exposure-segment monkey null.

Covers tasks 5.1, 5.2, 5.5a and 5.5b of the statistical-calibration-audit
change, against the D4 revision of 2026-08-24 that made the EXPOSURE SEGMENT
the exchangeable unit:

* 5.1 `DG11` "Structure is matched" — every monkey keeps the observed run's
  segment multiset (internal sequences verbatim), interior-gap multiset,
  n_trades, trade-duration multiset, long/short bar mix, time in market AND
  transition-cost count. The round-trip guard is asserted on every column of
  every fixture, including the ones the block formulation could not survive:
  a series starting in-market, a series ending in-market, a direct reversal, a
  single-bar segment and an always-in-market long/short series.
* 5.2 `DG11` "One scoring path" `R#12` — the observed statistic and every null
  statistic are produced by the SAME scoring function on the SAME declared
  return series, on a PRIVATE backtester that does not disturb the pipeline's.
* 5.5a `DG1` `D4` — the p-value routes through the single `resampling_p_value`
  primitive and reports the leading term `(b+1)/(m+1)` with NO Phipson-Smyth
  correction, because the segment-re-placement permutation space is large
  enough that the correction is below float64 resolution.
* 5.5b `DG11` `D4` — `NOT_VALIDATABLE` survives only for degenerate inputs
  (fewer than 2 segments); a 2+-segment input is NEVER degraded on granularity
  grounds (the granularity ladder is deleted, D4 revised 2026-08-21).
"""

import time
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from src.core.backtest import Backtester
from src.core.return_series import ReturnSeriesKind
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import MonkeyTestLayerConfig
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.monkey_test_layer import (
    MIN_SEGMENTS_FOR_PLACEMENT,
    RESERVED_TRAILING_FLAT_BARS,
    MonkeyTestLayer,
    build_position_matrix,
    extract_exposure_segments,
    generate_placement_null,
    placement_assignment_count,
    placement_distinct_layout_lower_bound,
    score_position_matrix,
    series_kind_for_metric,
)
from src.core.validation.results.monkey_test_results import (
    ExposureSegment,
    MonkeyPlacementResults,
    PlacementAlgorithm,
)
from src.preprocessing import MetricType, OHLCData
from src.simulation.calibration.report_types import GranularityResult
from src.simulation.resampling import Alternative, resampling_p_value

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

_SEED = 20260823


def _make_prices(n: int, seed: int = _SEED) -> pd.DataFrame:
    """Synthetic OHLCV frame driven by a seeded geometric random walk."""
    rng = np.random.default_rng(seed)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.full(n, 1000),
        },
        index=dates,
    )


def _lay_out(segments: List[List[int]], gaps: List[int]) -> NDArray[np.float64]:
    """Build a layout window from explicit segment sequences and gaps.

    ``gaps`` has one MORE entry than ``segments``: the leading flat run, then
    one run after each segment (the last entry is the trailing flat run).
    Interior entries must be at least 1 — that is the invariant the null keeps.
    """
    assert len(gaps) == len(segments) + 1
    pieces: List[NDArray[np.float64]] = []
    for index, segment in enumerate(segments):
        pieces.append(np.zeros(gaps[index]))
        pieces.append(np.asarray(segment, dtype=float))
    pieces.append(np.zeros(gaps[-1]))
    return np.concatenate(pieces)


def _held_series(decided: NDArray[np.float64]) -> NDArray[np.float64]:
    """Contract A: the position HELD during bar t is the one decided at t-1."""
    return np.concatenate([[0.0], decided[:-1]])


def _engine_transition_cost_units(decided: NDArray[np.float64]) -> float:
    """Cost units the engine charges: `sum |held[t] - held[t-1]|`, held[-1]=0."""
    held = _held_series(decided)
    previous = np.concatenate([[0.0], held[:-1]])
    return float(np.abs(held - previous).sum())


def _engine_in_market_bars(decided: NDArray[np.float64]) -> int:
    """Bars actually HELD non-flat once Contract A has shifted the column."""
    return int((_held_series(decided) != 0).sum())


def _decided_column(layout: NDArray[np.float64]) -> NDArray[np.float64]:
    """A layout padded with the reserved trailing flat bars, as the layer builds it."""
    return np.concatenate([layout, np.zeros(RESERVED_TRAILING_FLAT_BARS)])


# 12 trades in 12 single-trade segments, 100 in-market bars out of 250.
_PROFILE_SEGMENTS = [
    [1] * 4,
    [1] * 5,
    [-1] * 6,
    [1] * 7,
    [1] * 8,
    [-1] * 9,
    [1] * 10,
    [1] * 11,
    [-1] * 12,
    [1] * 9,
    [1] * 10,
    [-1] * 9,
]
_PROFILE_GAPS = [14, 12, 11, 13, 12, 11, 12, 11, 12, 11, 12, 11, 8]
_PROFILE_TRADE_DURATIONS = [len(segment) for segment in _PROFILE_SEGMENTS]


def _reference_layout() -> NDArray[np.float64]:
    layout = _lay_out(_PROFILE_SEGMENTS, _PROFILE_GAPS)
    assert layout.size == 250
    return layout


def _always_in_market_layout() -> NDArray[np.float64]:
    """The F1 worst case: one segment covering the whole window, all reversals.

    Under the block formulation this decomposed into blocks separated by
    ZERO-length gaps, which a permutation could drop between two same-direction
    blocks and merge. As one exposure segment it cannot be taken apart at all.
    """
    directions = [1, -1] * 6
    return np.concatenate([np.full(5, float(d)) for d in directions])


class _PreFormedPositionStrategy(Strategy):
    """Strategy whose held positions are fixed up front, independent of prices.

    Positions that do not react to the data are exactly what a monkey-test
    calibration needs: under an IID null the observed layout is independent of
    the returns, so re-placing its segments is an exact permutation null.
    """

    SIGNALS_ARE_EVENTS = False
    ALLOW_LONG = True
    ALLOW_SHORT = True
    POSITIONS: NDArray[np.float64] = np.zeros(0)

    def _validate_parameters(self) -> None:
        return None

    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        return self.generate_holding_signals(data).iloc[:, 0]

    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        frame = data.data if isinstance(data, OHLCData) else data
        positions = np.asarray(type(self).POSITIONS, dtype=float)
        if positions.size != len(frame):
            raise ValueError(f"POSITIONS has {positions.size} entries but data has {len(frame)} bars")
        return pd.DataFrame({"strategy_0": positions}, index=frame.index)


def _make_strategy_class(positions: NDArray[np.float64]) -> type:
    """A fresh subclass carrying its own frozen position series."""
    return type("_FixedPositions", (_PreFormedPositionStrategy,), {"POSITIONS": np.asarray(positions, dtype=float)})


def _make_context(positions: NDArray[np.float64], insample_bars: int = 150) -> LayerExecutionContext:
    """Real `LayerExecutionContext` whose OOS slice matches ``positions``."""
    oos_bars = len(positions)
    frame = _make_prices(insample_bars + oos_bars)
    ohlc = OHLCData(frame, symbol="TEST", timeframe="1d", is_log_space=False)
    memory_cache: Dict[str, Any] = {"_optimization_cache": {0: {"best_params": {}}}}
    return LayerExecutionContext(
        data=ohlc,
        strategy_class=_make_strategy_class(positions),
        optimizer=None,
        memory_cache=memory_cache,
        random_state=_SEED,
        data_boundaries={
            "insample_start": 0,
            "insample_end": insample_bars,
            "oos_start": insample_bars,
            "oos_end": insample_bars + oos_bars,
        },
        backtester_oos=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
        backtester_insample=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
    )


def _oos_inputs(context: LayerExecutionContext) -> "tuple[NDArray[np.float64], pd.Index, pd.Series]":
    """The exact (layout, index, log_returns) triple the layer scores on."""
    oos_data = context.get_oos_data()
    log_returns = oos_data.compute_log_returns()
    strategy = context.strategy_class({})
    resolved = strategy.resolve_positions(oos_data.data, strategy.ALLOW_LONG, strategy.ALLOW_SHORT)
    decided = resolved.reindex(log_returns.index).to_numpy(dtype=float)
    return decided[: decided.size - RESERVED_TRAILING_FLAT_BARS], log_returns.index, log_returns


def _assert_round_trip(observed_layout: NDArray[np.float64], monkeys: NDArray[np.float64]) -> None:
    """Every replicate re-extracts to the observed layout's invariants.

    This is the same certificate `generate_placement_null` enforces in
    production; asserting it here proves the guard is checking the quantities
    the exactness argument actually needs, not a weaker proxy.
    """
    expected = extract_exposure_segments(observed_layout)
    observed_decided = _decided_column(observed_layout)
    for column in range(monkeys.shape[1]):
        actual = extract_exposure_segments(monkeys[:, column])
        assert actual.invariants == expected.invariants, (
            f"monkey {column} is not exchangeable with the observed layout: {actual.invariants}"
        )
        # ... and the same quantities measured on the ENGINE's shifted column,
        # which is what the p-value is ultimately computed from.
        decided = _decided_column(monkeys[:, column])
        assert _engine_in_market_bars(decided) == _engine_in_market_bars(observed_decided)
        assert _engine_transition_cost_units(decided) == pytest.approx(_engine_transition_cost_units(observed_decided))


# ---------------------------------------------------------------------------
# 5.1 — DG11 "Structure is matched"
# ---------------------------------------------------------------------------


class TestSegmentReplacementPreservesStructure:
    """Task 5.1 — the null keeps everything the strategy actually did."""

    def test_monkeys_keep_trade_count_duration_multiset_direction_mix_and_time_in_market(self):
        observed = _reference_layout()
        decomposition = extract_exposure_segments(observed)

        assert decomposition.n_segments == 12
        assert decomposition.n_trades == 12
        assert decomposition.n_reversals == 0
        assert decomposition.duration_multiset == tuple(sorted(_PROFILE_TRADE_DURATIONS))
        assert decomposition.long_short_mix == (64, 36)
        assert decomposition.time_in_market_layout == pytest.approx(0.40, abs=1e-12)
        assert decomposition.transition_cost_units == 24
        assert all(gap >= 1 for gap in decomposition.interior_gaps)

        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=64,
            rng=np.random.default_rng(11),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        assert monkeys.shape == (250, 64)
        _assert_round_trip(observed, monkeys)

        # The null must actually MOVE the segments — a generator that returned
        # the observed series unchanged would satisfy every assertion above.
        n_identical = sum(int(np.array_equal(monkeys[:, column], observed)) for column in range(monkeys.shape[1]))
        assert n_identical <= 1, f"{n_identical}/64 monkeys are byte-identical to the observed series"

    @pytest.mark.parametrize(
        "name, segments, gaps",
        [
            # Starts in-market: the leading flat run is empty.
            ("starts_in_market", [[1] * 6, [-1] * 4, [1] * 5], [0, 3, 4, 8]),
            # Ends in-market: the trailing flat run is empty.
            ("ends_in_market", [[1] * 6, [-1] * 4, [1] * 5], [8, 3, 4, 0]),
            # Both ends in-market: the whole end budget is zero.
            ("both_ends_in_market", [[1] * 6, [-1] * 4, [1] * 5], [0, 3, 4, 0]),
            # Direct reversal INSIDE a segment: one unit, two trades, a 2c junction.
            ("direct_reversal", [[1, 1, 1, -1, -1], [1] * 4, [-1] * 3], [5, 2, 6, 4]),
            # A single-bar segment next to longer ones.
            ("single_bar_segment", [[1], [-1] * 7, [1] * 3, [-1]], [4, 2, 5, 1, 6]),
            # Several reversals in one segment, plus a plain one.
            ("multi_reversal", [[1, -1, 1, -1, 1], [-1] * 6], [3, 4, 5]),
        ],
    )
    def test_round_trip_invariants_hold_for_every_edge_shape(self, name, segments, gaps):
        """The shapes the block formulation could not survive (F1/F2/F3)."""
        observed = _lay_out(segments, gaps)
        decomposition = extract_exposure_segments(observed)

        assert decomposition.n_segments == len(segments), name
        assert decomposition.segment_multiset == tuple(sorted(tuple(segment) for segment in segments)), name

        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=96,
            rng=np.random.default_rng(abs(hash(name)) % (2**31)),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        _assert_round_trip(observed, monkeys)

    def test_always_in_market_long_short_series_is_one_indivisible_segment(self):
        """F1 worst case: 12 same-length runs with no flat bar anywhere.

        The block formulation split this into 12 blocks separated by 11
        zero-length gaps and merged them back together at random, reporting as
        few as 2 trades where the strategy took 12. As an exposure segment the
        run is a single unit that cannot be taken apart.
        """
        observed = _always_in_market_layout()
        decomposition = extract_exposure_segments(observed)

        assert decomposition.n_segments == 1
        assert decomposition.n_trades == 12
        assert decomposition.n_reversals == 11
        assert decomposition.interior_gaps == ()
        assert decomposition.end_budget == 0
        assert decomposition.time_in_market_layout == 1.0
        assert decomposition.transition_cost_units == 24

        # One segment is degenerate for the NULL — there is nothing to re-place —
        # but the structure it reports is now the TRUE one.
        assert decomposition.n_segments < MIN_SEGMENTS_FOR_PLACEMENT

    def test_always_in_market_series_with_a_flat_bar_is_re_placed_without_merging(self):
        """The same worst case plus one flat bar: two segments, still 12 trades."""
        observed = np.concatenate(
            [np.full(5, 1.0), np.full(5, -1.0), np.full(5, 1.0), [0.0], np.full(5, -1.0), np.full(5, 1.0)]
        )
        decomposition = extract_exposure_segments(observed)

        assert decomposition.n_segments == 2
        assert decomposition.n_trades == 5
        assert decomposition.n_reversals == 3
        assert decomposition.interior_gaps == (1,)
        assert decomposition.end_budget == 0

        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=64,
            rng=np.random.default_rng(21),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        _assert_round_trip(observed, monkeys)

    def test_extracted_segments_carry_their_internal_sequence_verbatim(self):
        observed = _lay_out([[1, 1, -1], [-1, -1]], [4, 5, 6])
        decomposition = extract_exposure_segments(observed)

        assert decomposition.segments == (
            ExposureSegment(values=(1, 1, -1)),
            ExposureSegment(values=(-1, -1)),
        )
        assert decomposition.segments[0].n_trades == 2
        assert decomposition.segments[0].n_reversals == 1
        assert decomposition.segments[0].trade_durations == (2, 1)
        assert decomposition.interior_gaps == (5,)
        assert decomposition.end_budget == 10
        assert decomposition.layout_bars == 20
        assert decomposition.n_trades == 3
        assert decomposition.transition_cost_units == 6

    def test_interior_gaps_are_never_zero_so_segments_can_never_merge(self):
        """The structural reason F1 is dead: adjacency is unreachable."""
        observed = _lay_out([[1] * 3, [1] * 4, [1] * 5], [0, 1, 1, 0])
        decomposition = extract_exposure_segments(observed)
        assert decomposition.interior_gaps == (1, 1)

        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=128,
            rng=np.random.default_rng(31),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        for column in range(monkeys.shape[1]):
            assert extract_exposure_segments(monkeys[:, column]).n_segments == 3

    def test_the_end_budget_reaches_both_extremes_across_replicates(self):
        """The pooled end budget is split at random, so both ends can be empty."""
        observed = _lay_out([[1] * 4, [-1] * 4, [1] * 4], [6, 2, 2, 0])
        decomposition = extract_exposure_segments(observed)
        assert decomposition.end_budget == 6

        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=200,
            rng=np.random.default_rng(41),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        leading = {int(np.argmax(monkeys[:, c] != 0)) for c in range(monkeys.shape[1])}
        assert 0 in leading, "no replicate started in-market; the end split never reached 0 leading bars"
        trailing = {int(np.argmax(monkeys[::-1, c] != 0)) for c in range(monkeys.shape[1])}
        assert 0 in trailing, "no replicate ended in-market; the end split never reached 0 trailing bars"
        _assert_round_trip(observed, monkeys)

    def test_circular_rotation_is_available_but_never_the_default(self):
        """D4: rotation ships as an explicit opt-in variant only."""
        assert MonkeyTestLayerConfig().placement is PlacementAlgorithm.SEGMENT_REPLACEMENT

        observed = _reference_layout()
        decomposition = extract_exposure_segments(observed)
        rotated = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=16,
            rng=np.random.default_rng(5),
            algorithm=PlacementAlgorithm.CIRCULAR_ROTATION,
        )
        assert rotated.shape == (250, 16)
        # Rotation preserves total exposure but is a strictly smaller null and
        # is NOT structure-preserving: it may split a wrapping segment.
        for column in range(rotated.shape[1]):
            assert (rotated[:, column] != 0).sum() == 100

    def test_config_no_longer_accepts_the_retired_random_signal_knobs(self):
        """The B5-era random-signal sampler is deleted, not merely bypassed."""
        for retired in ("sampling_method", "advanced_sampling", "match_activity"):
            with pytest.raises(TypeError):
                MonkeyTestLayerConfig(**{retired: "anything"})


# ---------------------------------------------------------------------------
# F2 / F3 — cost exchangeability and the forced-flat trailing bars
# ---------------------------------------------------------------------------


class TestColumnsAreExchangeableThroughTheEngine:
    """The two properties the p-value's exactness rests on, measured."""

    @pytest.mark.parametrize(
        "name, segments, gaps",
        [
            ("interior_only", [[1] * 5, [-1] * 5, [1] * 5], [4, 3, 3, 5]),
            ("starts_in_market", [[1] * 5, [-1] * 5, [1] * 5], [0, 3, 3, 9]),
            ("ends_in_market", [[1] * 5, [-1] * 5, [1] * 5], [9, 3, 3, 0]),
            ("with_reversal", [[1, 1, -1, -1], [1] * 5, [-1] * 3], [2, 4, 4, 3]),
        ],
    )
    def test_transition_cost_units_are_identical_in_every_column(self, name, segments, gaps):
        """F2: costs travel with the segment, so no replicate is cheaper."""
        observed = _lay_out(segments, gaps)
        decomposition = extract_exposure_segments(observed)
        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=96,
            rng=np.random.default_rng(51),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        observed_decided = _decided_column(observed)
        expected_cost = _engine_transition_cost_units(observed_decided)
        assert expected_cost == pytest.approx(float(decomposition.transition_cost_units)), (
            f"{name}: the declared cost count {decomposition.transition_cost_units} does not match the engine's "
            f"{expected_cost}"
        )
        costs = {
            round(_engine_transition_cost_units(_decided_column(monkeys[:, c])), 12) for c in range(monkeys.shape[1])
        }
        assert costs == {expected_cost}, f"{name}: replicate cost units {sorted(costs)} != observed {expected_cost}"

    def test_a_trailing_gap_of_zero_no_longer_loses_a_bar(self):
        """F3: the reserved trailing flat bars make time in market invariant."""
        observed = _lay_out([[1] * 5, [-1] * 5, [1] * 5], [6, 3, 3, 0])
        decomposition = extract_exposure_segments(observed)
        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=128,
            rng=np.random.default_rng(61),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        observed_bars = _engine_in_market_bars(_decided_column(observed))
        assert observed_bars == decomposition.bars_in_market
        counts = {_engine_in_market_bars(_decided_column(monkeys[:, c])) for c in range(monkeys.shape[1])}
        assert counts == {observed_bars}, f"replicates hold {sorted(counts)} in-market bars, observed {observed_bars}"

    def test_the_layer_forces_the_trailing_decided_bars_flat_in_every_column(self):
        """The forcing happens once, where the positions matrix is built."""
        observed = _lay_out([[1] * 5, [-1] * 5], [3, 2, 0])
        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=extract_exposure_segments(observed),
            n_monkeys=8,
            rng=np.random.default_rng(71),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        total_bars = observed.size + RESERVED_TRAILING_FLAT_BARS
        matrix = build_position_matrix(observed, monkeys, total_bars)

        assert matrix.shape == (total_bars, 9)
        np.testing.assert_array_equal(matrix[:, 0][: observed.size], observed)
        assert np.all(matrix[-RESERVED_TRAILING_FLAT_BARS:, :] == 0.0), (
            "the reserved trailing decided bars must be flat for EVERY column, the observed one included"
        )

    def test_the_engine_charges_every_exit_because_the_held_series_ends_flat(self):
        """The second reserved bar is what makes the final exit chargeable."""
        observed = _lay_out([[1] * 4, [-1] * 4], [2, 2, 0])
        decided = _decided_column(observed)
        held = _held_series(decided)
        assert held[-1] == 0.0
        # 2 segments, 2 trades, no reversal -> 2 entries + 2 exits = 4 units.
        assert _engine_transition_cost_units(decided) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 5.2 — DG11 "One scoring path"
# ---------------------------------------------------------------------------


class TestOneScoringPath:
    """Task 5.2 — observed and null share one scoring function and one series."""

    def test_observed_and_null_statistics_come_from_the_same_scoring_function(self):
        observed_positions = _reference_layout()
        context = _make_context(observed_positions)
        config = MonkeyTestLayerConfig(n_monkey_strategies=48, metric=MetricType.TOTAL_RETURN, use_oos_only=True)

        result = MonkeyTestLayer()._execute_layer(context, config)
        assert isinstance(result, MonkeyPlacementResults)
        assert len(result.null_statistics) == 48

        # Rebuild the layer's exact inputs and re-score them through the SINGLE
        # public scoring function. Under one scoring path the observed statistic
        # and every null statistic must be reproduced EXACTLY (0 tolerance);
        # the pre-P5 layer scored the observed run through the backtest engine
        # (costs, per-trade returns) and the monkeys through an inline
        # signal * log_return bar loop with no costs, which cannot agree.
        layout, index, log_returns = _oos_inputs(context)
        decomposition = extract_exposure_segments(layout)
        monkeys = generate_placement_null(
            observed_layout=layout,
            decomposition=decomposition,
            n_monkeys=48,
            rng=np.random.default_rng(_SEED),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        scored = score_position_matrix(
            backtester=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
            positions=build_position_matrix(layout, monkeys, len(index)),
            index=index,
            log_returns=log_returns,
            metric=MetricType.TOTAL_RETURN,
            series_kind=ReturnSeriesKind.IN_MARKET_BARS,
        )

        expected = np.asarray([result.original_performance, *result.null_statistics], dtype=float)
        np.testing.assert_array_equal(scored.criterion_values, expected)

        # Provenance is a typed field, not a comment: one function, one series,
        # the observed run scored as column 0 of the same matrix as the monkeys.
        assert result.scoring_provenance is not None
        assert result.scoring_provenance.scoring_function == scored.scoring_function
        assert result.scoring_provenance.series_kind is ReturnSeriesKind.IN_MARKET_BARS
        assert result.scoring_provenance.n_scored_columns == 49
        assert result.scoring_provenance.observed_column == 0
        assert result.series_kind is ReturnSeriesKind.IN_MARKET_BARS
        assert result.series_label is not None and "in_market" in result.series_label

    def test_every_scored_column_reports_the_observed_trade_count(self):
        """A shared scoring path also means a shared trade definition."""
        observed_positions = _reference_layout()
        context = _make_context(observed_positions)
        layout, index, log_returns = _oos_inputs(context)
        decomposition = extract_exposure_segments(layout)
        monkeys = generate_placement_null(
            observed_layout=layout,
            decomposition=decomposition,
            n_monkeys=16,
            rng=np.random.default_rng(2),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        scored = score_position_matrix(
            backtester=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
            positions=build_position_matrix(layout, monkeys, len(index)),
            index=index,
            log_returns=log_returns,
            metric=MetricType.TOTAL_RETURN,
            series_kind=ReturnSeriesKind.IN_MARKET_BARS,
        )

        assert scored.trade_counts.shape == (17,)
        assert np.all(scored.trade_counts == scored.trade_counts[0]), (
            f"trade counts diverge across the scored columns: {np.unique(scored.trade_counts)}"
        )
        assert scored.trade_counts[0] == decomposition.n_trades

    def test_a_segment_with_a_reversal_is_counted_as_two_trades_by_the_engine(self):
        """The declared n_trades is the engine's, not a parallel definition."""
        layout = _lay_out([[1, 1, 1, -1, -1], [1] * 4], [4, 3, 4])
        context = _make_context(_decided_column(layout))
        scored_layout, index, log_returns = _oos_inputs(context)
        decomposition = extract_exposure_segments(scored_layout)
        assert decomposition.n_segments == 2
        assert decomposition.n_trades == 3

        monkeys = generate_placement_null(
            observed_layout=scored_layout,
            decomposition=decomposition,
            n_monkeys=8,
            rng=np.random.default_rng(81),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        scored = score_position_matrix(
            backtester=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
            positions=build_position_matrix(scored_layout, monkeys, len(index)),
            index=index,
            log_returns=log_returns,
            metric=MetricType.TOTAL_RETURN,
            series_kind=ReturnSeriesKind.IN_MARKET_BARS,
        )
        assert np.all(scored.trade_counts == decomposition.n_trades)

    def test_the_layer_does_not_disturb_the_pipeline_backtester(self):
        """W4: scoring runs on a PRIVATE backtester with the same cost config."""
        observed = _reference_layout()
        context = _make_context(observed)
        oos = context.get_oos_data()
        log_returns = oos.compute_log_returns()
        strategy = context.strategy_class({})
        resolved = strategy.resolve_positions(oos.data, strategy.ALLOW_LONG, strategy.ALLOW_SHORT)
        single = resolved.reindex(log_returns.index).to_frame(name="strategy_0")
        context.backtester_oos.run_backtest(single, log_returns, signals_are_events=False)
        before = context.backtester_oos.net_bar_returns(0).copy()
        before_columns = context.backtester_oos._matrix_cache.signals_matrix.shape[1]

        MonkeyTestLayer()._execute_layer(
            context, MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)
        )

        after_columns = context.backtester_oos._matrix_cache.signals_matrix.shape[1]
        assert after_columns == before_columns, (
            f"the monkey run replaced the shared backtester's matrix cache: {before_columns} strategy column(s) "
            f"before, {after_columns} after"
        )
        np.testing.assert_array_equal(context.backtester_oos.net_bar_returns(0), before)


# ---------------------------------------------------------------------------
# C2 / W1 / W2 — a deterministic criterion, the RS4 series and a honest failure
# ---------------------------------------------------------------------------


class TestCriterionContract:
    """The criterion is a deterministic function of the column and the seed."""

    @pytest.mark.parametrize(
        "metric",
        [MetricType.ROMAD, MetricType.TOTAL_RETURN, MetricType.MAX_DRAWDOWN, MetricType.SHARPE_RATIO],
    )
    def test_every_allowed_criterion_is_reproducible_from_the_seed(self, metric):
        """C2: the criterion runs with `use_permutations=False`.

        The parametrisation is the COMPLETE list of criteria the layer accepts
        — ROMAD, TOTAL_RETURN, MAX_DRAWDOWN and SHARPE_RATIO. ROMAD_CAR is
        rejected outright (see the test below), so every metric that can reach
        the scoring path is covered here.

        ROMAD and MAX_DRAWDOWN otherwise estimate the drawdown with an UNSEEDED
        Monte Carlo, so two runs of the same seeded null returned different
        p-values and every such run was irreproducible.
        """
        observed = _reference_layout()
        config = MonkeyTestLayerConfig(n_monkey_strategies=30, metric=metric)

        start = time.perf_counter()
        first = MonkeyTestLayer()._execute_layer(_make_context(observed), config)
        elapsed = time.perf_counter() - start
        second = MonkeyTestLayer()._execute_layer(_make_context(observed), config)

        assert first.null_statistics == second.null_statistics
        assert first.original_performance == second.original_performance
        assert first.p_value == second.p_value
        assert elapsed < 10.0, (
            f"the {metric.value} config took {elapsed:.1f}s at B=30; the deterministic criterion must not "
            "re-enter the Monte Carlo drawdown path"
        )

    def test_romad_car_is_rejected_as_a_criterion_with_a_reason(self):
        """Benjamin 2026-08-25: ROMAD_CAR is not a usable monkey criterion.

        `calculate_performance_metrics` is the only dispatcher branch that does
        NOT forward `use_permutations` to its metric, so a ROMAD_CAR criterion
        re-enters the unseeded Vince Monte Carlo — roughly 9.6k simulated
        paths per scored column, i.e. B+1 times per run — and is irreproducible
        on top of being unaffordable. It also carries the F7-c CAGR-horizon
        defect that is still open. `metrics.py` is outside this change's
        manifest, so the layer refuses the metric instead of silently scoring
        a number nobody can reproduce.
        """
        observed = _reference_layout()
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=8, metric=MetricType.ROMAD_CAR)

        with pytest.raises(ValueError, match="romad_car"):
            MonkeyTestLayer()._execute_layer(context, config)

        with pytest.raises(ValueError, match="use_permutations"):
            series_kind_for_metric(MetricType.ROMAD_CAR)

    @pytest.mark.parametrize(
        "metric, expected_kind",
        [
            (MetricType.ROMAD, ReturnSeriesKind.ALL_BARS),
            (MetricType.MAX_DRAWDOWN, ReturnSeriesKind.ALL_BARS),
            (MetricType.TOTAL_RETURN, ReturnSeriesKind.IN_MARKET_BARS),
            (MetricType.SHARPE_RATIO, ReturnSeriesKind.IN_MARKET_BARS),
        ],
    )
    def test_series_follows_the_rs4_family_of_the_criterion(self, metric, expected_kind):
        """W1: drawdown/equity-curve criteria take calendar time, others exposure time.

        ROMAD_CAR is absent because it is not an allowed criterion; its RS4
        family (ALL_BARS, it is a drawdown-family ratio) is documented on
        `_DRAWDOWN_FAMILY_METRICS` for when F7-c lets it back in.
        """
        assert series_kind_for_metric(metric) is expected_kind

    @pytest.mark.parametrize(
        "metric, expected_kind",
        [
            (MetricType.MAX_DRAWDOWN, ReturnSeriesKind.ALL_BARS),
            (MetricType.TOTAL_RETURN, ReturnSeriesKind.IN_MARKET_BARS),
        ],
    )
    def test_the_layer_declares_the_family_series_it_actually_scored_on(self, metric, expected_kind):
        observed = _reference_layout()
        config = MonkeyTestLayerConfig(n_monkey_strategies=20, metric=metric)

        result = MonkeyTestLayer()._execute_layer(_make_context(observed), config)

        assert result.series_kind is expected_kind
        assert result.scoring_provenance is not None
        assert result.scoring_provenance.series_kind is expected_kind

    def test_a_non_finite_observed_statistic_would_fabricate_the_strongest_rejection(self):
        """W2, the hazard: this is what the guard exists to stop.

        A NaN observed statistic compares FALSE against every null draw, so
        `n_better` is 0 and the primitive returns `1/(B+1)` — the smallest
        p-value the tier can express, i.e. the strongest possible rejection,
        from a statistic that does not exist. No mocking: this is the shared
        primitive's real behaviour on a non-finite input.
        """
        null_stats = np.linspace(-1.0, 1.0, 99)
        poisoned = resampling_p_value(float("nan"), null_stats, Alternative.GREATER, n_attempted=99)

        assert poisoned.n_better == 0
        assert poisoned.p_value == pytest.approx(1.0 / 100.0)
        assert poisoned.p_value == pytest.approx(poisoned.p_min)

    def test_a_non_finite_observed_statistic_raises_instead_of_passing(self, monkeypatch):
        """W2, the guard: an unrankable observed statistic is never a verdict.

        Healthy inputs cannot reach this branch — `OHLCData` rejects
        non-positive prices, `compute_log_returns` drops NaNs, and both ROMAD
        and max-drawdown guard their divisions — so the criterion is forced
        non-finite directly. That is the point: the guard is a defensive
        invariant, and an invariant that is never exercised is a comment.
        """
        observed = _reference_layout()
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)
        monkeypatch.setattr(
            "src.core.validation.layers.monkey_test_layer.calculate_performance_metrics",
            lambda *args, **kwargs: float("nan"),
        )

        with pytest.raises(ValueError, match="cannot be ranked against the null"):
            MonkeyTestLayer()._execute_layer(context, config)


class TestSeedProvenanceAndDegradedNulls:
    """Round-2 findings 6 and 7: a real seed, and honest degradation."""

    def test_an_unseeded_context_records_the_seed_it_actually_drew(self):
        """`random_state=None` must not be reported as seed 0.

        The layer used to hand `np.random.default_rng(None)` a fresh OS-entropy
        stream and then RECORD `seed=0` on the granularity result, so the
        recorded seed reproduced a different run than the one reported. The
        seed is now drawn ONCE from OS entropy, used for the null, and recorded
        — and re-running with it reproduces the null exactly.
        """
        observed = _reference_layout()
        config = MonkeyTestLayerConfig(n_monkey_strategies=24, metric=MetricType.TOTAL_RETURN)
        context = _make_context(observed)
        context.random_state = None

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.random_seed != 0, "a fabricated seed=0 does not reproduce an OS-entropy run"
        assert result.granularity is not None and result.granularity.seed == result.random_seed

        replay = _make_context(observed)
        replay.random_state = result.random_seed
        replayed = MonkeyTestLayer()._execute_layer(replay, config)
        assert replayed.null_statistics == result.null_statistics
        assert replayed.p_value == result.p_value

    def test_a_seeded_context_records_that_seed_verbatim(self):
        observed = _reference_layout()
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(_make_context(observed), config)

        assert result.random_seed == _SEED

    def test_failed_replicates_are_excluded_before_granularity_is_measured(self, monkeypatch):
        """A NaN replicate is a FAILURE, not a distinct achievable value.

        `measure_granularity` rounds and de-duplicates its input; every NaN
        survives de-duplication as its own value, so unfiltered failures
        INFLATE the distinct count — the one number the result reports about
        how finely the null can resolve alpha.
        """
        observed = _reference_layout()
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=20, metric=MetricType.TOTAL_RETURN)
        calls = {"n": 0}

        def _fail_every_third(values, metric, return_type, use_permutations):
            calls["n"] += 1
            # Call 1 is the OBSERVED column and must stay finite; a non-finite
            # observed statistic is a separate, louder failure (W2).
            if calls["n"] > 1 and calls["n"] % 3 == 0:
                return float("nan")
            return float(np.sum(values))

        monkeypatch.setattr(
            "src.core.validation.layers.monkey_test_layer.calculate_performance_metrics", _fail_every_third
        )
        result = MonkeyTestLayer()._execute_layer(context, config)

        n_failed = sum(1 for value in result.null_statistics if not np.isfinite(value))
        assert n_failed > 0, "the fixture must actually fail some replicates"
        assert result.n_valid == 20 - n_failed
        assert result.granularity is not None
        assert result.granularity.b == result.n_valid, (
            "granularity must be measured over the VALID replicates, not over the attempted ones"
        )
        assert result.granularity.distinct_count <= result.n_valid

    def test_distribution_stats_degrade_cleanly_when_every_replicate_failed(self):
        """np.min on an empty array raises; the summary must not.

        Every replicate failing is a real (if pathological) outcome — the
        summary must still be constructible. It degrades to the documented
        absent-distribution placeholder rather than NaNs, because
        `RandomDistributionStats.__post_init__` requires its percentiles to be
        ordered and every NaN comparison is False.
        """
        summary = MonkeyTestLayer._distribution_stats(np.array([], dtype=float))

        for field_name in ("mean", "std", "min", "max", "p5", "p95", "skewness", "kurtosis"):
            assert getattr(summary, field_name) == 0.0, f"{field_name} should be the absent-distribution placeholder"

        # And it really is unreachable from a non-empty null, so the zeros can
        # never be confused with a measured distribution.
        measured = MonkeyTestLayer._distribution_stats(np.array([1.0, 2.0, 3.0]))
        assert measured.mean == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 5.5a — DG1 / D4: the p-value primitive and the Phipson-Smyth gap
# ---------------------------------------------------------------------------


class TestResamplingPrimitiveAndPhipsonSmythGap:
    """Task 5.5a — leading term only, and the measured reason why."""

    def test_p_value_is_the_leading_term_from_the_shared_primitive(self):
        observed_positions = _reference_layout()
        context = _make_context(observed_positions)
        config = MonkeyTestLayerConfig(n_monkey_strategies=99, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        null_stats = np.asarray(result.null_statistics, dtype=float)
        n_valid = int(np.isfinite(null_stats).sum())
        n_better = int(np.sum(null_stats[np.isfinite(null_stats)] >= result.original_performance))

        assert result.n_valid == n_valid
        assert result.n_attempted == 99
        assert result.p_value == (n_better + 1) / (n_valid + 1)
        assert result.p_min == 1.0 / (n_valid + 1)
        assert result.p_value >= result.p_min > 0.0

    def test_the_gap_argument_is_driven_by_distinct_layouts_not_by_assignments(self):
        """The direction the Phipson-Smyth bound actually needs (round-2 W3).

        Assignments over-count: repeated segments or repeated gaps map several
        assignments onto ONE layout. So the assignment count is an UPPER bound
        on distinct layouts, hence `1/(m_t+1)` computed from it is a LOWER
        bound on the gap — the unsafe direction. The reportability argument
        must run on the DISTINCT-layout lower bound instead.

        For this 12-segment / 22-bar-end-budget fixture the two differ by five
        orders of magnitude: 4.40e17 assignments against 7.63e12 distinct
        layouts, because two segment values and two gap lengths repeat.
        """
        decomposition = extract_exposure_segments(_reference_layout())
        assignments = placement_assignment_count(decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT)
        distinct_bound = placement_distinct_layout_lower_bound(decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT)

        assert decomposition.n_segments == 12
        assert assignments == pytest.approx(4.3976e17, rel=1e-4)
        assert distinct_bound == pytest.approx(7.6348e12, rel=1e-4)
        assert distinct_bound < assignments, (
            "repeated segments/gaps must make the distinct-layout count strictly smaller than the assignment count"
        )

        # The quantity that decides reportability is the resampling standard
        # error of the p-value itself, ~2.2e-2 at the fast tier's B=99. Even on
        # the SMALLER, honest count the gap is ~11 orders of magnitude below it.
        gap = 1.0 / (distinct_bound + 1.0)
        resampling_standard_error = float(np.sqrt(0.05 * 0.95 / 99.0))
        assert gap < 1e-9 * resampling_standard_error, (
            f"Phipson-Smyth gap 1/(distinct+1)={gap:.3e} is not negligible against the resampling standard error "
            f"{resampling_standard_error:.3e} at B=99; a correction term would have to be reported"
        )
        assert np.log10(resampling_standard_error / gap) == pytest.approx(11.2, abs=0.3)

    def test_the_gap_falls_below_one_float64_ulp_from_thirteen_segments_on(self):
        """Where the stricter float64 claim actually holds, measured not assumed.

        The 2026-08-21 BLOCK formulation had `n! * (n+1)!` assignments; the
        segment formulation has `n! * (n-1)! * (end_budget+1)`, i.e. smaller by
        a factor `n_seg * (n_seg+1) / (end_budget+1)` — NOT the `n_seg /
        (end_budget+1)` the first draft recorded. The T45 claim that the gap
        sits below one float64 ulp of a p=0.01 verdict therefore crosses over
        at 13 segments rather than 12.

        Both fixtures give every segment a distinct duration and every interior
        gap a distinct length, so the distinct-layout count equals the
        assignment count and the crossover is a statement about the honest
        number rather than the over-count.
        """
        p_value = 1.0 / 100.0  # the smallest p-value reachable at the fast tier's B=99

        def _distinct_shape(n_segments: int) -> NDArray[np.float64]:
            segments = [[1] * duration for duration in range(1, n_segments + 1)]
            return _lay_out(segments, [0] + list(range(1, n_segments)) + [0])

        twelve = extract_exposure_segments(_distinct_shape(12))
        thirteen = extract_exposure_segments(_distinct_shape(13))
        assert twelve.n_segments == 12 and thirteen.n_segments == 13
        for decomposition in (twelve, thirteen):
            assert placement_distinct_layout_lower_bound(
                decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT
            ) == pytest.approx(placement_assignment_count(decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT))

        twelve_gap = 1.0 / (placement_distinct_layout_lower_bound(twelve, PlacementAlgorithm.SEGMENT_REPLACEMENT) + 1.0)
        thirteen_gap = 1.0 / (
            placement_distinct_layout_lower_bound(thirteen, PlacementAlgorithm.SEGMENT_REPLACEMENT) + 1.0
        )

        assert twelve_gap > np.spacing(p_value), (
            f"12 distinct segments with no end budget give a gap of {twelve_gap:.3e}, which was expected to still "
            f"exceed one ulp of p={p_value} ({np.spacing(p_value):.3e})"
        )
        assert thirteen_gap < np.spacing(p_value), (
            f"13 segments give a gap of {thirteen_gap:.3e}, which must be below one ulp of p={p_value}"
        )

    def test_the_distinct_bound_is_exact_when_the_multisets_repeat(self):
        """S1 / round-2 W3: the reported distinct bound matches the true count.

        Three identical segments and identical interior gaps admit 3! * 2! * 1
        = 12 assignments but only ONE distinct layout. The distinct bound must
        report that 1 — dividing by the multiplicity factorials — and the
        sampler must be unable to produce a second layout.
        """
        observed = _lay_out([[1] * 3, [1] * 3, [1] * 3], [0, 2, 2, 0])
        decomposition = extract_exposure_segments(observed)

        assert placement_assignment_count(decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT) == pytest.approx(12.0)
        assert placement_distinct_layout_lower_bound(
            decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT
        ) == pytest.approx(1.0)

        monkeys = generate_placement_null(
            observed_layout=observed,
            decomposition=decomposition,
            n_monkeys=64,
            rng=np.random.default_rng(91),
            algorithm=PlacementAlgorithm.SEGMENT_REPLACEMENT,
        )
        distinct = {tuple(monkeys[:, column]) for column in range(monkeys.shape[1])}
        assert len(distinct) == 1, "identical segments and gaps admit exactly one distinct layout"

    def test_the_layer_reports_both_counts_and_the_gap_argument_uses_the_smaller(self):
        """Both numbers are typed evidence on the result, not prose."""
        observed = _reference_layout()
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)
        decomposition = extract_exposure_segments(_oos_inputs(context)[0])

        assert result.placement_assignments == pytest.approx(
            placement_assignment_count(decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT)
        )
        assert result.placement_distinct_layouts_lower_bound == pytest.approx(
            placement_distinct_layout_lower_bound(decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT)
        )
        assert result.placement_distinct_layouts_lower_bound <= result.placement_assignments

    def test_the_end_budget_widens_the_null(self):
        """The end split is a real factor of the group, not decoration."""
        no_budget = extract_exposure_segments(_lay_out([[1] * 3, [-1] * 4], [0, 2, 0]))
        with_budget = extract_exposure_segments(_lay_out([[1] * 3, [-1] * 4], [5, 2, 0]))

        assert placement_assignment_count(no_budget, PlacementAlgorithm.SEGMENT_REPLACEMENT) == pytest.approx(2.0)
        assert placement_assignment_count(with_budget, PlacementAlgorithm.SEGMENT_REPLACEMENT) == pytest.approx(12.0)

    def test_circular_rotation_gap_is_not_negligible_which_is_why_it_is_not_default(self):
        """Rotation's null has only T members, so its gap is materially large."""
        decomposition = extract_exposure_segments(_reference_layout())
        m_t = placement_assignment_count(decomposition, PlacementAlgorithm.CIRCULAR_ROTATION)

        assert m_t == 250.0, "circular rotation over T=250 bars must expose exactly T placements"
        p_min = 1.0 / 100.0  # B=99
        gap_bound = 0.5 / (m_t + 1.0)
        assert gap_bound > 0.1 * p_min, (
            f"rotation gap bound {gap_bound:.5f} would be negligible against p_min={p_min}; "
            "the D4 verdict that rotation cannot be the default rests on it being large"
        )
        # ... and it is many orders of magnitude above the segment-re-placement
        # gap, which is the whole comparison D4 turns on. Both sides use the
        # DISTINCT-layout lower bound, so neither is flattered by an over-count.
        segment_gap = 1.0 / (
            placement_distinct_layout_lower_bound(decomposition, PlacementAlgorithm.SEGMENT_REPLACEMENT) + 1.0
        )
        rotation_gap = 1.0 / (
            placement_distinct_layout_lower_bound(decomposition, PlacementAlgorithm.CIRCULAR_ROTATION) + 1.0
        )
        assert rotation_gap > 1e9 * segment_gap


# ---------------------------------------------------------------------------
# 5.5b — DG11 / D4: NOT_VALIDATABLE only for degenerate inputs
# ---------------------------------------------------------------------------


class TestDegenerateInputsOnly:
    """Task 5.5b — fewer than 2 segments, and nothing else, is NOT_VALIDATABLE."""

    def test_single_segment_is_not_validatable_and_reports_the_segment_count(self):
        observed = _lay_out([[1] * 30], [20, 200])
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.n_segments == 1
        assert result.n_segments < MIN_SEGMENTS_FOR_PLACEMENT
        assert np.isnan(result.p_value)
        assert result.is_significant is False
        assert result.null_statistics == ()

        # The rationale must be the honest one: a lone segment CAN still slide
        # over the end budget, so "nothing to re-place" was wrong — the group is
        # simply too small for a meaningful null.
        declaration = result.compound_null_declaration
        assert "too small" in declaration.lower(), declaration
        assert "nothing to re-place" not in declaration.lower(), declaration
        assert str(result.end_budget + 1) in declaration, (
            "the declaration must say how many placements the lone segment does have"
        )

    def test_zero_segments_is_not_validatable(self):
        observed = np.zeros(250)
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.n_segments == 0
        assert result.n_trades == 0

    def test_two_segments_are_graded_even_when_granularity_cannot_resolve_alpha(self):
        """The granularity ladder is DELETED: measurement is recorded, never a trigger.

        Two segments with one interior gap and no end budget admit at most
        2! * 1! * 1 = 2 distinct layouts, far under the ceil(1/alpha) = 20
        distinct criterion values needed to resolve alpha. The
        pre-D4-revision design degraded exactly this case to NOT_VALIDATABLE.
        """
        observed = _lay_out([[1] * 30, [-1] * 20], [0, 50, 0])
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=99, metric=MetricType.TOTAL_RETURN, alpha=0.05)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.n_segments == 2
        assert result.recommendation in ("PASS", "FAIL"), f"a 2-segment run must be graded, got {result.recommendation}"
        assert np.isfinite(result.p_value)

        assert isinstance(result.granularity, GranularityResult)
        assert result.granularity.b == 99
        assert result.granularity.distinct_count <= 2, (
            f"expected at most 2!*1!*1 = 2 distinct layouts, measured {result.granularity.distinct_count}"
        )
        assert result.granularity.resolves_alpha is False, (
            "this fixture is only meaningful while the null genuinely cannot resolve alpha"
        )

    def test_compound_null_declaration_is_present_and_typed(self):
        """VT3: the declaration is a typed field on the result, for P11 to render."""
        observed = _reference_layout()
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        declaration = result.compound_null_declaration
        assert isinstance(declaration, str) and len(declaration) > 0
        assert "edge" in declaration.lower()
        assert "exchangeab" in declaration.lower()
        assert "selectivity" in declaration.lower()
        assert "reversal" in declaration.lower()
        assert result.placement_algorithm is PlacementAlgorithm.SEGMENT_REPLACEMENT
        assert result.time_in_market_layout == pytest.approx(0.4, abs=0.01)
        assert result.duration_multiset == tuple(sorted(_PROFILE_TRADE_DURATIONS))
        assert result.transition_cost_units == 2 * result.n_trades
