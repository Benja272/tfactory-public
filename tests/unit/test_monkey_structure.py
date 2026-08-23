"""P5 structural tests for the block-re-placement monkey null.

Covers tasks 5.1, 5.2, 5.5a and 5.5b of the statistical-calibration-audit change:

* 5.1 `DG11` "Structure is matched" — every monkey keeps the observed run's
  n_trades, trade-duration multiset, long/short mix and time in market.
* 5.2 `DG11` "One scoring path" `R#12` — the observed statistic and every null
  statistic are produced by the SAME scoring function on the SAME declared
  return series.
* 5.5a `DG1` `D4` — the p-value routes through the single `resampling_p_value`
  primitive and reports the leading term `(b+1)/(m+1)` with NO Phipson-Smyth
  correction, because the block-re-placement permutation space is large enough
  that the correction is below float64 resolution.
* 5.5b `DG11` `D4` — `NOT_VALIDATABLE` survives only for degenerate inputs
  (fewer than 2 blocks); a 2+-block input is NEVER degraded on granularity
  grounds (the granularity ladder is deleted, D4 revised 2026-08-21).
"""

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
    MIN_BLOCKS_FOR_PLACEMENT,
    MonkeyTestLayer,
    extract_position_blocks,
    generate_placement_null,
    placement_null_cardinality,
    score_position_matrix,
)
from src.core.validation.results.monkey_test_results import (
    MonkeyPlacementResults,
    PlacementAlgorithm,
    PositionBlock,
)
from src.preprocessing import MetricType, OHLCData
from src.simulation.calibration.report_types import GranularityResult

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


def _lay_out(durations: List[int], gaps: List[int], directions: List[int]) -> NDArray[np.float64]:
    """Build a held-position series from an explicit block/gap profile.

    ``gaps`` has one more entry than ``durations``: the leading gap, then one
    gap after each block (the last entry is the trailing flat segment).
    """
    assert len(gaps) == len(durations) + 1
    assert len(directions) == len(durations)
    segments: List[NDArray[np.float64]] = []
    for i, duration in enumerate(durations):
        segments.append(np.zeros(gaps[i]))
        segments.append(np.full(duration, float(directions[i])))
    segments.append(np.zeros(gaps[-1]))
    return np.concatenate(segments)


# 12 trades, 100 in-market bars out of 250 => exactly 40% time in market.
_PROFILE_DURATIONS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 9, 10, 9]
_PROFILE_DIRECTIONS = [1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1]
_PROFILE_GAPS = [14, 12, 11, 13, 12, 11, 12, 11, 12, 11, 12, 11, 8]


def _reference_positions() -> NDArray[np.float64]:
    positions = _lay_out(_PROFILE_DURATIONS, _PROFILE_GAPS, _PROFILE_DIRECTIONS)
    assert positions.size == 250
    return positions


class _PreFormedPositionStrategy(Strategy):
    """Strategy whose held positions are fixed up front, independent of prices.

    Positions that do not react to the data are exactly what a monkey-test
    calibration needs: under an IID null the observed layout is independent of
    the returns, so re-placing its blocks is an exact permutation null.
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
    """The exact (positions, index, log_returns) triple the layer scores on."""
    oos_data = context.get_oos_data()
    log_returns = oos_data.compute_log_returns()
    strategy = context.strategy_class({})
    resolved = strategy.resolve_positions(oos_data.data, strategy.ALLOW_LONG, strategy.ALLOW_SHORT)
    positions = resolved.reindex(log_returns.index).to_numpy(dtype=float)
    return positions, log_returns.index, log_returns


# ---------------------------------------------------------------------------
# 5.1 — DG11 "Structure is matched"
# ---------------------------------------------------------------------------


class TestBlockReplacementPreservesStructure:
    """Task 5.1 — the null keeps everything the strategy actually did."""

    def test_monkeys_keep_trade_count_duration_multiset_direction_mix_and_time_in_market(self):
        observed = _reference_positions()
        decomposition = extract_position_blocks(observed)

        assert decomposition.n_blocks == 12
        assert decomposition.duration_multiset == tuple(sorted(_PROFILE_DURATIONS))
        assert decomposition.long_short_mix == (8, 4)
        assert decomposition.time_in_market == pytest.approx(0.40, abs=1e-12)

        monkeys = generate_placement_null(
            observed_positions=observed,
            decomposition=decomposition,
            n_monkeys=64,
            rng=np.random.default_rng(11),
            algorithm=PlacementAlgorithm.BLOCK_REPLACEMENT,
        )
        assert monkeys.shape == (250, 64)

        for column in range(monkeys.shape[1]):
            monkey = extract_position_blocks(monkeys[:, column])
            assert monkey.n_blocks == 12, f"monkey {column} has {monkey.n_blocks} trades, expected 12"
            assert monkey.duration_multiset == tuple(sorted(_PROFILE_DURATIONS)), (
                f"monkey {column} duration multiset {monkey.duration_multiset} differs from the observed run"
            )
            assert monkey.long_short_mix == (8, 4), f"monkey {column} long/short mix is {monkey.long_short_mix}"
            assert monkey.time_in_market == pytest.approx(0.40, abs=1e-12)
            assert monkey.total_bars == 250

        # The null must actually MOVE the blocks — a generator that returned the
        # observed series unchanged would satisfy every assertion above.
        n_identical = sum(int(np.array_equal(monkeys[:, column], observed)) for column in range(monkeys.shape[1]))
        assert n_identical <= 1, f"{n_identical}/64 monkeys are byte-identical to the observed series"

    def test_structure_is_preserved_for_a_different_long_only_profile(self):
        """Triangulation: a second profile with a different n_blocks, mix and exposure."""
        durations = [20, 15, 25, 10, 20]
        directions = [1, 1, 1, 1, 1]
        gaps = [5, 10, 8, 7, 6, 14]
        observed = _lay_out(durations, gaps, directions)
        assert observed.size == 140
        assert (observed != 0).mean() == pytest.approx(90 / 140)

        decomposition = extract_position_blocks(observed)
        assert decomposition.n_blocks == 5
        assert decomposition.long_short_mix == (5, 0)

        monkeys = generate_placement_null(
            observed_positions=observed,
            decomposition=decomposition,
            n_monkeys=32,
            rng=np.random.default_rng(3),
            algorithm=PlacementAlgorithm.BLOCK_REPLACEMENT,
        )
        for column in range(monkeys.shape[1]):
            monkey = extract_position_blocks(monkeys[:, column])
            assert monkey.n_blocks == 5
            assert monkey.duration_multiset == tuple(sorted(durations))
            assert monkey.long_short_mix == (5, 0)
            assert monkey.time_in_market == pytest.approx(90 / 140)

    def test_extracted_blocks_carry_direction_start_and_duration(self):
        observed = _lay_out([3, 2], [4, 5, 6], [1, -1])
        decomposition = extract_position_blocks(observed)

        assert decomposition.blocks == (
            PositionBlock(direction=1, start=4, duration=3),
            PositionBlock(direction=-1, start=12, duration=2),
        )
        assert decomposition.gap_durations == (4, 5, 6)
        assert decomposition.total_bars == 20

    def test_circular_rotation_is_available_but_never_the_default(self):
        """D4: rotation ships as an explicit opt-in variant only."""
        assert MonkeyTestLayerConfig().placement is PlacementAlgorithm.BLOCK_REPLACEMENT

        observed = _reference_positions()
        decomposition = extract_position_blocks(observed)
        rotated = generate_placement_null(
            observed_positions=observed,
            decomposition=decomposition,
            n_monkeys=16,
            rng=np.random.default_rng(5),
            algorithm=PlacementAlgorithm.CIRCULAR_ROTATION,
        )
        assert rotated.shape == (250, 16)
        # Rotation preserves total exposure but is a strictly smaller null.
        for column in range(rotated.shape[1]):
            assert (rotated[:, column] != 0).sum() == 100

    def test_config_no_longer_accepts_the_retired_random_signal_knobs(self):
        """The B5-era random-signal sampler is deleted, not merely bypassed."""
        for retired in ("sampling_method", "advanced_sampling", "match_activity"):
            with pytest.raises(TypeError):
                MonkeyTestLayerConfig(**{retired: "anything"})


# ---------------------------------------------------------------------------
# 5.2 — DG11 "One scoring path"
# ---------------------------------------------------------------------------


class TestOneScoringPath:
    """Task 5.2 — observed and null share one scoring function and one series."""

    def test_observed_and_null_statistics_come_from_the_same_scoring_function(self):
        observed_positions = _reference_positions()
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
        positions, index, log_returns = _oos_inputs(context)
        decomposition = extract_position_blocks(positions)
        monkeys = generate_placement_null(
            observed_positions=positions,
            decomposition=decomposition,
            n_monkeys=48,
            rng=np.random.default_rng(_SEED),
            algorithm=PlacementAlgorithm.BLOCK_REPLACEMENT,
        )
        scored = score_position_matrix(
            backtester=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
            positions=np.column_stack([positions, monkeys]),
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
        assert result.series_label is not None and "in-market" in result.series_label

    def test_every_scored_column_reports_the_observed_trade_count(self):
        """A shared scoring path also means a shared trade definition."""
        observed_positions = _reference_positions()
        context = _make_context(observed_positions)
        positions, index, log_returns = _oos_inputs(context)
        decomposition = extract_position_blocks(positions)
        monkeys = generate_placement_null(
            observed_positions=positions,
            decomposition=decomposition,
            n_monkeys=16,
            rng=np.random.default_rng(2),
            algorithm=PlacementAlgorithm.BLOCK_REPLACEMENT,
        )
        scored = score_position_matrix(
            backtester=Backtester(slippage=0.001, commission=0.001, commission_type="percentage"),
            positions=np.column_stack([positions, monkeys]),
            index=index,
            log_returns=log_returns,
            metric=MetricType.TOTAL_RETURN,
            series_kind=ReturnSeriesKind.IN_MARKET_BARS,
        )

        assert scored.trade_counts.shape == (17,)
        assert np.all(scored.trade_counts == scored.trade_counts[0]), (
            f"trade counts diverge across the scored columns: {np.unique(scored.trade_counts)}"
        )
        assert scored.trade_counts[0] == decomposition.n_blocks


# ---------------------------------------------------------------------------
# 5.5a — DG1 / D4: the p-value primitive and the Phipson-Smyth gap
# ---------------------------------------------------------------------------


class TestResamplingPrimitiveAndPhipsonSmythGap:
    """Task 5.5a — leading term only, and the measured reason why."""

    def test_p_value_is_the_leading_term_from_the_shared_primitive(self):
        observed_positions = _reference_positions()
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

    def test_block_replacement_correction_term_is_below_float64_resolution(self):
        """The documented D4/T45 rationale, as a measured inequality.

        Phipson-Smyth's exact p-value differs from the leading term by at most
        `1 / (m_t + 1)`. For block re-placement m_t = n_blocks! * (n_blocks+1)!,
        which at 12 blocks is ~3e18 — the correction is smaller than one float64
        ulp of the reported p-value, so the leading term IS the exact value in
        double precision and no correction term is reported.
        """
        decomposition = extract_position_blocks(_reference_positions())
        m_t = placement_null_cardinality(decomposition, PlacementAlgorithm.BLOCK_REPLACEMENT)

        assert m_t > 1e18, f"block re-placement cardinality {m_t:.3e} is smaller than the documented ~3e18"
        p_value = 1.0 / 100.0  # the smallest p-value reachable at the fast tier's B=99
        assert 1.0 / (m_t + 1.0) < np.spacing(p_value), (
            f"Phipson-Smyth gap 1/(m_t+1)={1.0 / (m_t + 1.0):.3e} is not below one ulp "
            f"of p={p_value} ({np.spacing(p_value):.3e}); the leading term would no longer be exact"
        )

    def test_circular_rotation_gap_is_not_negligible_which_is_why_it_is_not_default(self):
        """Rotation's null has only T members, so its gap is materially large."""
        decomposition = extract_position_blocks(_reference_positions())
        m_t = placement_null_cardinality(decomposition, PlacementAlgorithm.CIRCULAR_ROTATION)

        assert m_t == 250.0, "circular rotation over T=250 bars must expose exactly T placements"
        p_min = 1.0 / 100.0  # B=99
        gap_bound = 0.5 / (m_t + 1.0)
        assert gap_bound > 0.1 * p_min, (
            f"rotation gap bound {gap_bound:.5f} would be negligible against p_min={p_min}; "
            "the D4 verdict that rotation cannot be the default rests on it being large"
        )
        # ... and it is many orders of magnitude above the block-re-placement gap,
        # which is the whole comparison D4 turns on.
        block_gap = 1.0 / (placement_null_cardinality(decomposition, PlacementAlgorithm.BLOCK_REPLACEMENT) + 1.0)
        assert gap_bound > 1e12 * block_gap


# ---------------------------------------------------------------------------
# 5.5b — DG11 / D4: NOT_VALIDATABLE only for degenerate inputs
# ---------------------------------------------------------------------------


class TestDegenerateInputsOnly:
    """Task 5.5b — fewer than 2 blocks, and nothing else, is NOT_VALIDATABLE."""

    def test_single_block_is_not_validatable_and_reports_the_block_count(self):
        observed = _lay_out([30], [20, 200], [1])
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.n_blocks == 1
        assert result.n_blocks < MIN_BLOCKS_FOR_PLACEMENT
        assert np.isnan(result.p_value)
        assert result.is_significant is False
        assert result.null_statistics == ()

    def test_zero_blocks_is_not_validatable(self):
        observed = np.zeros(250)
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.recommendation == "NOT_VALIDATABLE"
        assert result.n_blocks == 0

    def test_two_blocks_are_graded_even_when_granularity_cannot_resolve_alpha(self):
        """The granularity ladder is DELETED: measurement is recorded, never a trigger.

        Two blocks admit at most 2! * 3! = 12 distinct layouts, well under the
        ceil(1/alpha) = 20 distinct criterion values needed to resolve alpha. The
        pre-D4-revision design degraded exactly this case to NOT_VALIDATABLE.
        """
        observed = _lay_out([30, 20], [40, 50, 110], [1, -1])
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=99, metric=MetricType.TOTAL_RETURN, alpha=0.05)

        result = MonkeyTestLayer()._execute_layer(context, config)

        assert result.n_blocks == 2
        assert result.recommendation in ("PASS", "FAIL"), f"a 2-block run must be graded, got {result.recommendation}"
        assert np.isfinite(result.p_value)

        assert isinstance(result.granularity, GranularityResult)
        assert result.granularity.b == 99
        assert result.granularity.distinct_count <= 12, (
            f"expected at most 2!*3!=12 distinct layouts, measured {result.granularity.distinct_count}"
        )
        assert result.granularity.resolves_alpha is False, (
            "this fixture is only meaningful while the null genuinely cannot resolve alpha"
        )

    def test_compound_null_declaration_is_present_and_typed(self):
        """VT3: the declaration is a typed field on the result, for P11 to render."""
        observed = _reference_positions()
        context = _make_context(observed)
        config = MonkeyTestLayerConfig(n_monkey_strategies=16, metric=MetricType.TOTAL_RETURN)

        result = MonkeyTestLayer()._execute_layer(context, config)

        declaration = result.compound_null_declaration
        assert isinstance(declaration, str) and len(declaration) > 0
        assert "edge" in declaration.lower()
        assert "exchangeab" in declaration.lower()
        assert result.placement_algorithm is PlacementAlgorithm.BLOCK_REPLACEMENT
        assert result.time_in_market == pytest.approx(0.4, abs=0.01)
        assert result.duration_multiset == tuple(sorted(_PROFILE_DURATIONS))
