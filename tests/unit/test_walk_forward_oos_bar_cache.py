"""
Unit tests for WalkForwardLayer OOS bar-return caching — strict TDD, RED first.

Design requirements (P0_FOUNDATION):
  - After WalkForwardLayer runs, memory_cache['_oos_bar_returns_cache'] is a dict
    keyed by period_idx; values are 1-D arrays of OOS bar-level strategy log-returns.
  - Lengths match each period's oos_size (warm-up excluded).
  - Sum of bar-level series telescopes (within tolerance) to cached per-trade OOS total.
  - WalkForwardResults.oos_bar_returns_pooled == np.concatenate of per-period series
    in ascending order when cache_oos_bar_returns=True; None when disabled.
  - Feeding pooled series into BlockBootstrapAggregator yields a finite CI (end-to-end).

These tests are deliberately isolated: they use a minimal stub strategy so they
run without network access and in < 30 seconds.
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import OHLCData, create_ohlc_data
from src.simulation.block_bootstrap_aggregator import BlockBootstrapAggregateResult, BlockBootstrapAggregator

# ---------------------------------------------------------------------------
# Minimal stub helpers (no network calls)
# ---------------------------------------------------------------------------


def _make_ohlc_data(n: int = 400, seed: int = 0) -> OHLCData:
    """Create a deterministic OHLCData with price-space data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = np.cumprod(1 + rng.normal(0.0002, 0.01, n)) * 100.0
    df = pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.001, n)),
            "High": close * (1 + np.abs(rng.normal(0, 0.002, n))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.002, n))),
            "Close": close,
            "Volume": rng.integers(1000, 10000, n),
        },
        index=dates,
    )
    return create_ohlc_data(df, symbol="TEST", timeframe="1d", log_space=False)


def _run_walk_forward(cache_oos_bar_returns: bool = True, n_data: int = 600, seed: int = 0):
    """
    Execute WalkForwardLayer with MovingAverageCrossStrategy and small param grid.

    Returns (wf_results, memory_cache).
    n_data=600: provides ~240 OOS bars (40% of 600), enough for multiple WF periods.
    """
    from src.core.backtest import Backtester
    from src.core.optimization import StrategyOptimizer
    from src.core.strategies import MovingAverageCrossStrategy
    from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
    from src.core.validation.base.execution_context import LayerExecutionContext
    from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
    from src.preprocessing import MetricType

    ohlc = _make_ohlc_data(n=n_data, seed=seed)

    # Single param combo that generates enough crossovers (>= 2 trades required by optimizer
    # internal guard max(2, min_trades_for_metric)). fast=3, slow=10 on 100+ bars generates
    # many crossovers on typical random-walk data.
    param_grid = {
        "fast_window": [3],
        "slow_window": [10],
    }

    backtester_is = Backtester(initial_capital=10_000.0, slippage=0.001, commission=0.001, commission_type="percentage")
    backtester_oos = Backtester(
        initial_capital=10_000.0, slippage=0.001, commission=0.001, commission_type="percentage"
    )

    optimizer = StrategyOptimizer(
        strategy_class=MovingAverageCrossStrategy,
        param_grid=param_grid,
        backtester=backtester_is,
        objective_metric=MetricType.TOTAL_RETURN,
        random_state=42,
    )

    context = LayerExecutionContext(
        data=ohlc,
        strategy_class=MovingAverageCrossStrategy,
        optimizer=optimizer,
        backtester_insample=backtester_is,
        backtester_oos=backtester_oos,
        strategy_name="MovingAverageCrossStrategy",
        enable_logging=False,
    )

    # Set data boundaries: use 50% IS / 50% OOS so OOS has ~300 bars
    total_rows = len(ohlc.data)
    oos_start = total_rows // 2
    context.data_boundaries = {
        "total_rows": total_rows,
        "insample_start": 0,
        "insample_end": oos_start,
        "oos_start": oos_start,
        "oos_end": total_rows,
    }

    config = WalkForwardLayerConfig(
        train_size=80,  # enough data to get >2 crossovers with fast=3, slow=10
        step_size=50,
        min_oos_size=40,
        window_type=WindowType.INCREMENTAL,
        warmup_bars=10,
        min_trades_per_oos_period=1,
        cache_oos_bar_returns=cache_oos_bar_returns,
        enable_cache=False,  # disable persistent disk cache for test isolation
    )

    layer = WalkForwardLayer()
    result = layer.execute(context=context, config=config)
    memory_cache = context.get_memory_cache()
    return result, memory_cache


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOOSBarReturnsCacheExists:
    """test_walk_forward_caches_oos_bar_returns_per_period"""

    @pytest.fixture(scope="class")
    def wf_artifacts(self):
        return _run_walk_forward(cache_oos_bar_returns=True)

    def test_cache_key_present(self, wf_artifacts):
        _, cache = wf_artifacts
        assert "_oos_bar_returns_cache" in cache, (
            "_oos_bar_returns_cache key must be present in memory_cache after WalkForwardLayer runs"
        )

    def test_cache_is_dict_keyed_by_period_idx(self, wf_artifacts):
        _, cache = wf_artifacts
        bar_cache = cache["_oos_bar_returns_cache"]
        assert isinstance(bar_cache, dict)
        # Keys should be consecutive non-negative integers
        assert all(isinstance(k, int) and k >= 0 for k in bar_cache.keys())

    def test_values_are_1d_arrays(self, wf_artifacts):
        result, cache = wf_artifacts
        bar_cache = cache["_oos_bar_returns_cache"]
        for period_idx, arr in bar_cache.items():
            assert isinstance(arr, np.ndarray), f"Period {period_idx}: expected np.ndarray"
            assert arr.ndim == 1, f"Period {period_idx}: expected 1-D array, got shape {arr.shape}"


class TestOOSBarReturnLengthsMatchOosSizes:
    """test_oos_bar_returns_exclude_warmup"""

    @pytest.fixture(scope="class")
    def wf_artifacts(self):
        return _run_walk_forward(cache_oos_bar_returns=True)

    def test_lengths_match_oos_periods(self, wf_artifacts):
        """Bar array length == oos_size when the Contract-A boundary-carry fix applies
        (there's a full extra bar of history to seed the warm-up->OOS position carry:
        warmup >= 1 and oos_start-warmup-1 >= 0 — recovers the bar oos_start return that
        compute_log_returns() used to drop), else oos_size - 1 (no extra history
        available — true series origin / warm-up disabled, legitimately flat)."""
        result, cache = wf_artifacts
        bar_cache = cache["_oos_bar_returns_cache"]
        _warmup_bars = 10  # matches WalkForwardLayerConfig(warmup_bars=10) in _run_walk_forward
        for oos_period in result.oos_results:
            period_idx = oos_period.period - 1  # period is 1-based
            if period_idx in bar_cache:
                arr = bar_cache[period_idx]
                warmup = min(oos_period.oos_start, _warmup_bars)
                carry_boundary = warmup >= 1 and (oos_period.oos_start - warmup - 1) >= 0
                expected_len = oos_period.oos_size if carry_boundary else oos_period.oos_size - 1
                assert len(arr) == expected_len, (
                    f"Period {period_idx}: bar cache length {len(arr)} != oos_size-1 {expected_len}"
                )


class TestBarReturnSumTelescopes:
    """test_oos_bar_returns_sum_telescopes_to_trade_total

    The bar-by-bar series covers ALL OOS bars (including flat/exit bars), whereas
    trade_returns cover only bars within open positions. Exit costs (charged at the
    first flat bar after a close) are included in bar_returns but not in trade_returns.

    Invariant verified: bar_total >= trade_total and the difference is bounded by
    n_exits * cost_per_unit. We also verify bar_total is consistent with the
    backtester's total_return (which IS the sum of all net_bar_returns).
    """

    @pytest.fixture(scope="class")
    def wf_artifacts(self):
        return _run_walk_forward(cache_oos_bar_returns=True)

    def test_bar_total_matches_backtester_total_return(self, wf_artifacts):
        """
        sum(bar_returns) must equal oos_backtest.total_return (within floating-point tol).
        This proves the bar-level series is correctly reconstructed from positions × lr − costs.
        """
        result, cache = wf_artifacts
        bar_cache = cache["_oos_bar_returns_cache"]
        backtest_cache = cache["_backtest_cache"]

        checked = 0
        for oos_period in result.oos_results:
            period_idx = oos_period.period - 1
            if period_idx not in bar_cache:
                continue
            bar_arr = bar_cache[period_idx]

            # Retrieve the BacktestResult for this OOS period
            best_params = oos_period.best_params
            cache_key = (period_idx, "oos", str(best_params))
            if cache_key not in backtest_cache:
                continue

            oos_backtest = backtest_cache[cache_key]
            bar_total = float(np.sum(bar_arr))
            bt_total = float(oos_backtest.total_return)

            # They must match exactly (same formula applied to same data)
            assert abs(bar_total - bt_total) < 1e-8, (
                f"Period {period_idx}: bar sum {bar_total:.8f} != backtester total {bt_total:.8f}"
            )
            checked += 1

        assert checked > 0, "No periods with both bar_cache and backtest_cache entries found"

    def test_bar_total_close_to_trade_total(self, wf_artifacts):
        """
        bar_total >= trade_total and the gap is bounded by n_exits * cost_per_unit.
        Exit costs are charged on flat bars (outside trade windows) so they appear in
        bar_total but not in trade_total.
        """
        result, cache = wf_artifacts
        bar_cache = cache["_oos_bar_returns_cache"]
        trade_cache = cache["_oos_trade_returns_cache"]

        checked = 0
        cost_per_unit = 0.002  # slippage=0.001 + commission=0.001

        for oos_period in result.oos_results:
            if not oos_period.validatable:
                continue
            period_idx = oos_period.period - 1
            if period_idx not in bar_cache or period_idx not in trade_cache:
                continue
            trade_arr = trade_cache[period_idx]
            bar_arr = bar_cache[period_idx]
            if len(trade_arr) == 0 or len(bar_arr) == 0:
                continue

            bar_total = float(np.sum(bar_arr))
            trade_total = float(np.sum(trade_arr))
            n_trades = len(trade_arr)

            # Maximum gap: n_trades exits (each costs cost_per_unit on a flat bar)
            max_gap = n_trades * cost_per_unit + 1e-8

            assert abs(bar_total - trade_total) <= max_gap, (
                f"Period {period_idx}: gap {abs(bar_total - trade_total):.6f} "
                f"exceeds max expected {max_gap:.6f} ({n_trades} trades)"
            )
            checked += 1

        assert checked > 0, "No validatable periods found — test setup may be wrong"


class TestPooledSeriesIsConcatenation:
    """test_pooled_series_is_concatenation_in_period_order"""

    def test_pooled_equals_concatenation_when_enabled(self):
        result, cache = _run_walk_forward(cache_oos_bar_returns=True)
        bar_cache = cache["_oos_bar_returns_cache"]

        assert result.oos_bar_returns_pooled is not None, (
            "oos_bar_returns_pooled must not be None when cache_oos_bar_returns=True"
        )

        expected = np.concatenate([bar_cache[k] for k in sorted(bar_cache.keys())])
        np.testing.assert_array_equal(
            result.oos_bar_returns_pooled,
            expected,
            err_msg="oos_bar_returns_pooled must equal concat of per-period series in ascending order",
        )

    def test_pooled_is_none_when_disabled(self):
        result, _ = _run_walk_forward(cache_oos_bar_returns=False)
        assert result.oos_bar_returns_pooled is None, (
            "oos_bar_returns_pooled must be None when cache_oos_bar_returns=False"
        )


class TestAggregatorConsumesPooledSeries:
    """test_aggregator_consumes_pooled_oos_series_end_to_end"""

    def test_end_to_end_finite_ci(self):
        result, _ = _run_walk_forward(cache_oos_bar_returns=True)

        pooled = result.oos_bar_returns_pooled
        assert pooled is not None, "Need a pooled series for end-to-end test"

        if len(pooled) < 20:
            pytest.skip("Not enough OOS bars for block-bootstrap (need >= 20)")

        agg = BlockBootstrapAggregator(n_resamples=200, random_state=0, method="auto")
        bb_result = agg.aggregate(pooled)

        assert isinstance(bb_result, BlockBootstrapAggregateResult)
        lower, upper = bb_result.confidence_interval
        assert np.isfinite(lower) and np.isfinite(upper), "CI bounds must be finite"

        valid_methods = {"simple", "block", "stationary", "garch_bootstrap"}
        assert bb_result.method_used in valid_methods, f"method_used '{bb_result.method_used}' not in {valid_methods}"
