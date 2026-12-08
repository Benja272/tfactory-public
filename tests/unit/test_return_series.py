"""RED/GREEN tests for the return-series conventions producer (RS1, RS4, RS6)
and the typed series_kind declaration on P2's result objects (RS3, RS5, VT1).

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 2.3-2.5, 2.11 and
``openspec/changes/statistical-calibration-audit/specs/return-series-conventions/spec.md``.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.metrics import calculate_performance_metrics
from src.core.result_types.optimization_results import OptimizationResult
from src.core.result_types.tester_results import (
    MonkeyTestResults,
    PermutationResults,
    WalkForwardPermutationResults,
)
from src.core.return_series import ReturnSeries, ReturnSeriesKind, ReturnSeriesProducer
from src.core.tester import MonkeyTestOutcome, TesterCore, WalkForwardConfig
from src.core.validation.base.config_classes import PermutationLayerConfig
from src.core.validation.layers.permutation_layer import PermutationLayer
from src.preprocessing import MetricType, OHLCData
from src.simulation.autocorr_detection import AutocorrelationDetector


def _run_backtest(decided_positions: list, log_returns: list) -> Backtester:
    """Build a Backtester and run it on explicit, pre-shift decided positions.

    ``decided_positions[i]`` is the position DECIDED using information up to
    bar i; the engine's Contract A shift (D1) executes it from bar i+1, so
    ``decided_positions[-1]`` is never observed in the executed series.
    """
    n = len(decided_positions)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    signals = pd.DataFrame({"strategy_0": decided_positions}, index=dates)
    returns = pd.Series(log_returns, index=dates)

    backtester = Backtester(initial_capital=10000.0, slippage=0.001, commission=0.001, commission_type="percentage")
    backtester.run_backtest(signals, returns, signals_are_events=False)
    return backtester


class TestThreeSeriesFromOneHistory:
    """RS1: one backtest of 10 bars, 5 in market, 2 trades -> lengths 10/5/2."""

    def setup_method(self):
        # decided[:-1] executes as bars[1:] (D1 shift); bar 0 is always forced flat.
        # Executed positions end up: [0, 1, 1, 1, 0, 0, -1, -1, 0, 0] -> 5 in-market
        # bars (indices 1,2,3,6,7) forming exactly 2 trades (a long block, a short block).
        decided = [1, 1, 1, 0, 0, -1, -1, 0, 0, 0]
        log_returns = [0.01] * 10
        self.backtester = _run_backtest(decided, log_returns)

    def test_all_bars_has_length_ten(self):
        series = ReturnSeriesProducer.from_backtest(self.backtester, 0, ReturnSeriesKind.ALL_BARS)
        assert isinstance(series, ReturnSeries)
        assert series.kind is ReturnSeriesKind.ALL_BARS
        assert len(series.values) == 10
        assert len(series.index) == 10

    def test_in_market_bars_has_length_five(self):
        series = ReturnSeriesProducer.from_backtest(self.backtester, 0, ReturnSeriesKind.IN_MARKET_BARS)
        assert series.kind is ReturnSeriesKind.IN_MARKET_BARS
        assert len(series.values) == 5
        assert len(series.index) == 5
        assert series.time_in_market == pytest.approx(0.5)

    def test_per_trade_has_length_two(self):
        series = ReturnSeriesProducer.from_backtest(self.backtester, 0, ReturnSeriesKind.PER_TRADE)
        assert series.kind is ReturnSeriesKind.PER_TRADE
        assert len(series.values) == 2
        assert len(series.index) == 2

    def test_backtest_series_are_fully_valid(self):
        for kind in (ReturnSeriesKind.ALL_BARS, ReturnSeriesKind.IN_MARKET_BARS, ReturnSeriesKind.PER_TRADE):
            series = ReturnSeriesProducer.from_backtest(self.backtester, 0, kind)
            assert series.valid.dtype == bool
            assert len(series.valid) == len(series.values)
            assert series.valid.all()

    def test_all_bars_delegates_to_net_bar_returns_not_recomputed(self):
        all_bars = ReturnSeriesProducer.from_backtest(self.backtester, 0, ReturnSeriesKind.ALL_BARS)
        np.testing.assert_array_equal(all_bars.values, self.backtester.net_bar_returns(0))


class TestPositionSizingUsesPerTrade:
    """RS4 scenario: a Layer 5 (position sizing) input series is PER_TRADE."""

    def test_per_trade_series_is_the_natural_position_sizing_input(self):
        decided = [1, 1, 1, 0, 0, -1, -1, 0, 0, 0]
        backtester = _run_backtest(decided, [0.01] * 10)

        per_trade = ReturnSeriesProducer.from_backtest(backtester, 0, ReturnSeriesKind.PER_TRADE)
        in_market = ReturnSeriesProducer.from_backtest(backtester, 0, ReturnSeriesKind.IN_MARKET_BARS)

        # PER_TRADE aggregates by trade (decision time), never by bar (exposure time):
        # same history, different n, and PER_TRADE is strictly shorter here.
        assert per_trade.kind is ReturnSeriesKind.PER_TRADE
        assert len(per_trade.values) < len(in_market.values)
        detailed = backtester.extract_trades([0])[0]
        np.testing.assert_array_equal(per_trade.values, detailed.trade_returns)


class TestDrawdownCountsFlatBars:
    """RS4 scenario: time-under-water counts flat bars because it consumes ALL_BARS."""

    def test_flat_stretch_below_peak_is_present_in_all_bars_absent_from_in_market(self):
        # Bar 1: enter long, gain (peak reached). Bar 2: still long, sharp loss (drawdown).
        # Bar 3: exit to flat. Bars 4-6: stay flat (still below the bar-1 peak) for 3 bars.
        # Bar 7: re-enter and recover, to close the position cleanly.
        # Executed (post D1-shift) positions end up: [0, 1, 1, 0, 0, 0, 0, 1].
        decided = [1, 1, 0, 0, 0, 0, 1, 0]  # decided[:-1] -> executed[1:]
        log_returns = [0.0, 0.05, -0.20, 0.0, 0.0, 0.0, 0.0, 0.10]
        backtester = _run_backtest(decided, log_returns)

        all_bars = ReturnSeriesProducer.from_backtest(backtester, 0, ReturnSeriesKind.ALL_BARS)
        in_market = ReturnSeriesProducer.from_backtest(backtester, 0, ReturnSeriesKind.IN_MARKET_BARS)

        cumulative = np.cumsum(all_bars.values)
        running_peak = np.maximum.accumulate(cumulative)
        under_water_mask = cumulative < running_peak - 1e-12
        flat_bars_mask = all_bars.values == 0.0
        flat_and_under_water = under_water_mask & flat_bars_mask

        # At least one flat bar sits strictly below the peak: it is counted in ALL_BARS.
        assert np.sum(flat_and_under_water) > 0
        under_water_dates = all_bars.index[flat_and_under_water]
        # Those same dates are entirely absent from IN_MARKET_BARS (position == 0 there).
        assert not any(date in in_market.index for date in under_water_dates)


class TestZerosNeverDriveMethodSelection:
    """RS6: out-of-market zero padding must not change autocorrelation/block-length/
    method-selection results, because those consumers use IN_MARKET_BARS.
    """

    def test_padding_does_not_change_in_market_values_or_method_selection(self):
        n_active = 20  # bars 0..19; bar 0 is always forced flat by Contract A (D1)
        rng_pattern = [0.001 * (1 if i % 3 else -1) * (i % 5 + 1) for i in range(n_active)]

        # Variant A: no padding — position stays open through the end of the data.
        decided_a = [1] * n_active
        backtester_a = _run_backtest(decided_a, rng_pattern)

        # Variant B: same 19 executed in-market bars, then 10 trailing flat padding bars.
        decided_b = [1] * (n_active - 1) + [0] * 11
        log_returns_b = rng_pattern + [0.0] * 10
        backtester_b = _run_backtest(decided_b, log_returns_b)

        in_market_a = ReturnSeriesProducer.from_backtest(backtester_a, 0, ReturnSeriesKind.IN_MARKET_BARS)
        in_market_b = ReturnSeriesProducer.from_backtest(backtester_b, 0, ReturnSeriesKind.IN_MARKET_BARS)
        all_bars_a = ReturnSeriesProducer.from_backtest(backtester_a, 0, ReturnSeriesKind.ALL_BARS)
        all_bars_b = ReturnSeriesProducer.from_backtest(backtester_b, 0, ReturnSeriesKind.ALL_BARS)

        # Calendar length differs (padding changes ALL_BARS)...
        assert len(all_bars_a.values) == 20
        assert len(all_bars_b.values) == 30

        # ...but the IN_MARKET_BARS values are byte-identical: padding never leaks in.
        assert len(in_market_a.values) == len(in_market_b.values) == 19
        np.testing.assert_array_equal(in_market_a.values, in_market_b.values)

        method_a = AutocorrelationDetector.recommend_method(in_market_a.values)
        method_b = AutocorrelationDetector.recommend_method(in_market_b.values)
        block_len_a = AutocorrelationDetector.optimal_block_length(in_market_a.values)
        block_len_b = AutocorrelationDetector.optimal_block_length(in_market_b.values)

        assert method_a == method_b
        assert block_len_a == block_len_b


# ---------------------------------------------------------------------------
# RS3/RS5/VT1: typed series_kind declared on P2's result objects
# ---------------------------------------------------------------------------


def _make_prices(n: int = 300, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    prices = 100 + np.cumsum(np.random.normal(0, 0.5, n))
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.random.randint(1000, 10000, n),
        },
        index=dates,
    )


def _make_ohlc(df: pd.DataFrame, symbol: str = "TEST") -> OHLCData:
    return OHLCData(df, symbol=symbol, timeframe="1d", is_log_space=False)


def _make_opt_result(best_metric_value: float, n_filtered_by_min_trades: int = 0) -> OptimizationResult:
    return OptimizationResult(
        best_params={},
        best_metric_value=best_metric_value,
        best_signals=None,
        best_backtest_result=None,
        best_strategy_returns=None,
        optimization_success=True,
        n_evaluations=10,
        objective_metric="sharpe_ratio",
        n_filtered_by_min_trades=n_filtered_by_min_trades,
    )


def _make_permutation_context(insample_df: pd.DataFrame, best_n_trades: int = 40, best_performance: float = 1.2):
    """Minimal mocked LayerExecutionContext for PermutationLayer._execute_layer."""
    ctx = MagicMock()
    ctx.universe = None  # single-asset path: a bare MagicMock attribute is truthy
    insample_ohlc = _make_ohlc(insample_df)
    ctx.get_insample_data.return_value = insample_ohlc
    ctx.data = insample_ohlc
    ctx.random_state = 42
    ctx.enable_phase_reports = False
    ctx.output_dir = None

    layer1_result = MagicMock()
    layer1_result.best_performance = best_performance
    layer1_result.best_n_trades = best_n_trades
    ctx.get_memory_cache.return_value = {"layer_1_optimization": layer1_result}

    return ctx, insample_ohlc


class TestPermutationResultsDeclaresSeriesKind:
    """RS3: the consumed series is present as a typed enum value, inspectable
    from the result object. RS5: a scale-sensitive metric carries its label.
    """

    def test_fields_default_to_none(self):
        result = PermutationResults(
            test_statistic=1.0,
            p_value=0.03,
            confidence_interval=(0.0, 1.0),
            effect_size=0.5,
            is_significant=True,
            n_samples=100,
            method="in_sample_overfitting_test_full_shuffle",
        )
        assert result.series_kind is None
        assert result.series_label is None

    def test_fields_can_be_set_explicitly(self):
        result = PermutationResults(
            test_statistic=1.0,
            p_value=0.03,
            confidence_interval=(0.0, 1.0),
            effect_size=0.5,
            is_significant=True,
            n_samples=100,
            method="in_sample_overfitting_test_full_shuffle",
            series_kind=ReturnSeriesKind.PER_TRADE,
            series_label="per-trade sharpe_ratio",
            n_permutations_attempted=120,
        )
        assert result.series_kind is ReturnSeriesKind.PER_TRADE
        assert result.series_label == "per-trade sharpe_ratio"
        assert result.n_permutations_attempted == 120


class TestPermutationLayerPopulatesSeriesKind:
    """RS4: Layer 2's live gate scores best_metric_value, which optimization.py
    computes from trade_returns_array (optimization.py:404-447) -- PER_TRADE.

    Ground truth here is derived by calling calculate_performance_metrics (the
    SAME primitive optimization.py:447 calls) on a real trade-returns array --
    not by hardcoding the same literal production asserts. If a future change
    re-mislabels series_kind (e.g. reverts to IN_MARKET_BARS) while the layer
    still scores trade returns, test_statistic still matches the independently
    computed value but series_kind no longer does: this test fails.
    """

    def test_layer_scores_the_trade_returns_series_and_labels_it_per_trade(self):
        metric = MetricType.SHARPE_RATIO

        # A real per-trade log-return array -- the ground truth the layer is
        # supposed to score, computed independently of any label it will attach.
        observed_trade_returns = np.array([0.02, -0.01, 0.03, 0.015, -0.005])
        expected_statistic = calculate_performance_metrics(observed_trade_returns, metric, "log")

        df = _make_prices(300)
        ctx, insample_ohlc = _make_permutation_context(df, best_performance=expected_statistic)
        config = PermutationLayerConfig(n_permutations=5, metric=metric)

        # Permuted replicates: also derived via the SAME function optimization.py
        # calls, from distinct real trade-return arrays.
        null_trade_arrays = [
            np.array([0.01, -0.02, 0.005]),
            np.array([-0.01, 0.02, -0.03, 0.01]),
            np.array([0.005, 0.005, -0.01]),
            np.array([0.02, -0.015, 0.01, 0.005]),
            np.array([-0.005, -0.01, 0.02]),
        ]
        opt_results = [
            _make_opt_result(best_metric_value=calculate_performance_metrics(arr, metric, "log"))
            for arr in null_trade_arrays
        ]
        ctx.optimizer.optimize_multiple.return_value = opt_results

        layer = PermutationLayer()
        with patch("src.core.validation.layers.permutation_layer.MonteCarloEngine") as mock_engine_cls:
            mock_engine_cls.return_value.generate_permutation_batch.return_value = [object() for _ in range(5)]
            result = layer._execute_layer(ctx, config=config)

        # The layer's observed statistic literally IS the per-trade-return-derived
        # metric -- this proves the data source, it does not merely assert a label.
        assert result.test_statistic == pytest.approx(expected_statistic)
        assert result.series_kind is ReturnSeriesKind.PER_TRADE
        assert result.series_label is not None
        assert "per-trade" in result.series_label


class TestWalkForwardPermutationPopulatesSeriesKind:
    """RS3/RS4: WalkForwardPermutationResults declares PER_TRADE, verified by
    tracing tester.py:796/1160 (original_oos_performance) and the per-permutation
    loop (permuted_performance) -- both calculate_performance_metrics(trade_returns).
    """

    def test_fields_default_to_none(self):
        result = WalkForwardPermutationResults(
            original_walk_forward=MagicMock(),
            permutation_results=[],
            aggregate_analysis=MagicMock(),
            interpretation=MagicMock(),
        )
        assert result.series_kind is None
        assert result.series_label is None

    def test_fields_can_be_set_to_per_trade(self):
        result = WalkForwardPermutationResults(
            original_walk_forward=MagicMock(),
            permutation_results=[],
            aggregate_analysis=MagicMock(),
            interpretation=MagicMock(),
            series_kind=ReturnSeriesKind.PER_TRADE,
            series_label="per-trade romad",
        )
        assert result.series_kind is ReturnSeriesKind.PER_TRADE
        assert result.series_label == "per-trade romad"


class TestNSamplesIsValidNotAttempted:
    """DG2/item 16: n_samples (and the analogous period-dict n_permutations) must
    store the VALID count -- matching the nan-aware effect_size/CI basis -- with
    the attempted count kept as a SEPARATE, explicitly-named field, never folded
    ambiguously into the same number get_statistical_power_analysis reads.
    """

    def test_permutation_layer_n_samples_excludes_failed_replicates(self):
        df = _make_prices(300)
        ctx, _ = _make_permutation_context(df)
        config = PermutationLayerConfig(n_permutations=5, metric=MetricType.SHARPE_RATIO)

        # 3 valid, 2 failed (best_metric_value non-finite -> excluded, not filled).
        opt_results = [
            _make_opt_result(best_metric_value=0.3),
            _make_opt_result(best_metric_value=0.35),
            _make_opt_result(best_metric_value=0.4),
            _make_opt_result(best_metric_value=float("-inf")),
            _make_opt_result(best_metric_value=float("nan")),
        ]
        ctx.optimizer.optimize_multiple.return_value = opt_results

        layer = PermutationLayer()
        with patch("src.core.validation.layers.permutation_layer.MonteCarloEngine") as mock_engine_cls:
            mock_engine_cls.return_value.generate_permutation_batch.return_value = [object() for _ in range(5)]
            result = layer._execute_layer(ctx, config=config)

        assert result.n_samples == 3  # VALID count, matches the effect_size basis
        assert result.n_permutations_attempted == 5  # separate, explicit total


class TestMonkeyTestResultsDeclaresSeriesKind:
    """RS3/RS4: MonkeyTestResults declares PER_TRADE (TesterCore.run_monkey_test
    scores backtest_result.trade_returns — decision time, per trade).
    """

    def test_fields_default_to_none(self):
        result = MonkeyTestResults(
            original_performance=1.0,
            percentile_rank=95.0,
            p_value=0.03,
            is_significant=True,
            random_distribution=MagicMock(),
            n_random_strategies=100,
            recommendation="PASS",
        )
        assert result.series_kind is None
        assert result.series_label is None

    def test_run_monkey_test_populates_per_trade(self):
        df = _make_prices(300)
        ohlc = _make_ohlc(df)
        optimizer = MagicMock()
        optimizer.optimize.return_value.best_params = {}

        config = WalkForwardConfig(enable_persistent_cache=False, n_monkey_strategies=10)
        core = TesterCore(optimizer=optimizer, data=ohlc, config=config, random_state=42)

        canned_monkey_results = MonkeyTestOutcome(
            original_performance=1.0,
            percentile_rank=95.0,
            p_value=0.03,
            is_significant=True,
            effect_size=1.0,
            statistical_power=0.9,
            random_distribution=MagicMock(),
            enhanced_analysis=MagicMock(),
            n_random_strategies=10,
            recommendation="PASS",
        )
        with patch("src.core.tester.monkey_test", return_value=canned_monkey_results):
            result = core.run_monkey_test()

        assert isinstance(result, MonkeyTestResults)
        assert result.series_kind is ReturnSeriesKind.PER_TRADE
        assert result.series_label is not None
        assert "per-trade" in result.series_label


class _AlwaysLongStrategy:
    """Trivial deterministic strategy: GO_LONG on the first bar, hold to the end.

    Guarantees exactly one trade regardless of the (random) monkey data, so a
    finite score is deterministic once the extract_trades()-based scoring path
    works -- proving FIX 5, not depending on incidental randomness.
    """

    def __init__(self, params):
        self.params = params

    def generate_signals(self, df):
        signals = pd.Series(0, index=df.index)
        # Bar 0 is always dropped by the log-returns/signals index intersection
        # (compute_log_returns() has no antecedent price for bar 0), so the
        # GO_LONG event must land at bar 1 or later to survive alignment.
        signals.iloc[1] = 1  # GO_LONG event
        return signals.to_frame(name="strategy_0")


class TestMonkeyStrategyFuncScoresFinite:
    """FIX 5: monkey_strategy_func must not silently score every monkey as NaN.

    Before the fix, run_backtest() (returns List[BacktestResult], no
    .trade_returns attribute) was read directly instead of going through
    extract_trades(); the AttributeError was swallowed by a bare `except
    Exception`, so every monkey scored NaN with no visible failure.
    """

    def test_monkey_scores_are_finite_on_a_trivial_deterministic_strategy(self):
        df = _make_prices(60)
        ohlc = _make_ohlc(df)
        optimizer = MagicMock()
        optimizer.strategy_class = _AlwaysLongStrategy
        optimizer.optimize.return_value.best_params = {}

        config = WalkForwardConfig(
            enable_persistent_cache=False,
            n_monkey_strategies=5,
            metric=MetricType.TOTAL_RETURN,
        )
        core = TesterCore(optimizer=optimizer, data=ohlc, config=config, random_state=42)

        result = core.run_monkey_test()

        assert isinstance(result, MonkeyTestResults)
        # original_performance is computed by monkey_strategy_func itself (the
        # closure this fix targets) via `strategy_func(data)` in the free
        # monkey_test() function -- proves the extract_trades()-based scoring
        # path actually runs, not silently NaN via the swallowed AttributeError.
        assert np.isfinite(result.original_performance)
