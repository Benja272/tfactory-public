"""
Tests that StrategyOptimizer correctly forwards SIGNALS_ARE_EVENTS, ALLOW_LONG,
and ALLOW_SHORT from the strategy class to run_backtest.

BLOCKER 1 context
-----------------
Before the fix, _run_batch_backtests called run_backtest without signals_are_events,
which defaulted to True.  For a strategy with SIGNALS_ARE_EVENTS=False (dense held
positions, e.g. MeanReversionStrategy) that produces a '0' exit-signal, the
events_to_positions converter treats '0' as NO_ACTION (hold), so positions never
close in-sample and best_params are computed on corrupt P&L.

Two test classes:
  1. TestOptimizerForwardsSignalsAreEvents — mock/spy on run_backtest to confirm
     the flag is forwarded (fast, no heavy backtest).
  2. TestDensePositionsActuallyClose — end-to-end: a minimal SIGNALS_ARE_EVENTS=False
     strategy whose dense signals include an explicit exit (0 after 1); verifies the
     resulting trades actually close, i.e. the exit signal is NOT treated as hold.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy, Strategy
from src.preprocessing import MetricType, OHLCData, create_ohlc_data

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_price_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Trending OHLCV data that guarantees MA crossovers and mean-reversion entries."""
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    returns = np.random.normal(0.001, 0.02, n)
    returns[:100] += 0.005
    returns[100:200] -= 0.005
    returns[200:] += 0.003
    closes = 100 * np.cumprod(1 + returns)
    opens = closes * np.random.normal(1, 0.001, n)
    highs = np.maximum(opens, closes) * (1 + np.abs(np.random.normal(0, 0.001, n)))
    lows = np.minimum(opens, closes) * (1 - np.abs(np.random.normal(0, 0.001, n)))
    volumes = np.random.randint(10000, 100000, n)
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes},
        index=dates,
    )


def _make_ohlc(df: pd.DataFrame, log_space: bool = False) -> OHLCData:
    return create_ohlc_data(df, "TEST", "1d", log_space=log_space)


# ---------------------------------------------------------------------------
# Minimal dense-position strategy for surgical testing
# ---------------------------------------------------------------------------


class _DenseExitStrategy(Strategy):
    """
    Minimal SIGNALS_ARE_EVENTS=False strategy for test isolation.

    generate_signals() returns a repeating pattern:
      [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, ...]

    The 0 bars are EXPLICIT exits (position = flat), NOT hold signals.
    With correct forwarding (signals_are_events=False), positions close.
    With the bug (signals_are_events=True, i.e. events_to_positions applied),
    0 is treated as NO_ACTION → positions hold indefinitely → 0 trades closed.
    """

    SIGNALS_ARE_EVENTS: bool = False
    ALLOW_LONG: bool = True
    ALLOW_SHORT: bool = False

    # Class-level param for batch generation
    _CYCLE = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

    def _validate_parameters(self) -> None:
        pass  # No parameters required

    def generate_signals(self, data):
        ohlc_data = self._ensure_ohlc_data(data)
        n = len(ohlc_data.index)
        pattern = (self._CYCLE * ((n // len(self._CYCLE)) + 1))[:n]
        return pd.Series(pattern, index=ohlc_data.index, dtype=int)

    def generate_holding_signals(self, data):
        sig = self.generate_signals(data)
        return sig.to_frame(name="strategy_0")


# ---------------------------------------------------------------------------
# Class 1: spy on run_backtest — confirm flags are forwarded
# ---------------------------------------------------------------------------


class TestOptimizerForwardsSignalsAreEvents:
    """
    Spy on Backtester.run_backtest to verify the optimizer forwards
    SIGNALS_ARE_EVENTS, ALLOW_LONG, and ALLOW_SHORT from the strategy class.
    """

    def setup_method(self):
        self.df = _make_price_df()
        self.ohlc = _make_ohlc(self.df)
        self.backtester = Backtester(
            initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage"
        )

    def _run_optimizer(self, strategy_class, param_grid):
        optimizer = StrategyOptimizer(
            strategy_class=strategy_class,
            param_grid=param_grid,
            backtester=self.backtester,
            objective_metric=MetricType.SHARPE_RATIO,
        )
        optimizer.verbose = False
        captured_calls = []

        original_run_backtest = self.backtester.run_backtest

        def spy_run_backtest(signals, log_returns, **kwargs):
            captured_calls.append(kwargs)
            return original_run_backtest(signals, log_returns, **kwargs)

        with patch.object(self.backtester, "run_backtest", side_effect=spy_run_backtest):
            optimizer.optimize(
                self.ohlc,
                metrics_to_calculate=[MetricType.SHARPE_RATIO],
                use_permutations=False,
            )

        return captured_calls

    def test_ma_strategy_forwards_signals_are_events_true(self):
        """MA strategy (SIGNALS_ARE_EVENTS=True) must be forwarded as True."""
        param_grid = {"fast_window": [5], "slow_window": [20]}
        calls = self._run_optimizer(MovingAverageCrossStrategy, param_grid)

        assert len(calls) >= 1, "run_backtest must be called at least once"
        for kwargs in calls:
            assert kwargs.get("signals_are_events") is True, (
                f"Expected signals_are_events=True for MA strategy, got: {kwargs}"
            )

    def test_dense_strategy_forwards_signals_are_events_false(self):
        """Dense-position strategy (SIGNALS_ARE_EVENTS=False) must be forwarded as False."""
        param_grid = {"dummy": [1]}  # _DenseExitStrategy ignores params
        calls = self._run_optimizer(_DenseExitStrategy, param_grid)

        assert len(calls) >= 1, "run_backtest must be called at least once"
        for kwargs in calls:
            assert kwargs.get("signals_are_events") is False, (
                f"Expected signals_are_events=False for dense strategy, got: {kwargs}"
            )

    def test_dense_strategy_forwards_allow_long(self):
        """ALLOW_LONG class attribute must be forwarded."""
        param_grid = {"dummy": [1]}
        calls = self._run_optimizer(_DenseExitStrategy, param_grid)

        for kwargs in calls:
            assert kwargs.get("allow_long") == _DenseExitStrategy.ALLOW_LONG, (
                f"allow_long not forwarded correctly: {kwargs}"
            )

    def test_dense_strategy_forwards_allow_short(self):
        """ALLOW_SHORT class attribute must be forwarded."""
        param_grid = {"dummy": [1]}
        calls = self._run_optimizer(_DenseExitStrategy, param_grid)

        for kwargs in calls:
            assert kwargs.get("allow_short") == _DenseExitStrategy.ALLOW_SHORT, (
                f"allow_short not forwarded correctly: {kwargs}"
            )


# ---------------------------------------------------------------------------
# Class 2: end-to-end — positions actually close for SIGNALS_ARE_EVENTS=False
# ---------------------------------------------------------------------------


class TestDensePositionsActuallyClose:
    """
    End-to-end: optimize a SIGNALS_ARE_EVENTS=False strategy whose dense
    signals include explicit exits (0 after 1).  After the fix, backtesting
    must produce closed trades.  Before the fix, events_to_positions would
    treat 0 as NO_ACTION → position never closes → 0 or incorrect trades.
    """

    def setup_method(self):
        np.random.seed(42)
        self.df = _make_price_df(n=300)
        self.ohlc = _make_ohlc(self.df)
        self.backtester = Backtester(
            initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage"
        )

    def _count_trades_via_direct_backtest(self, signals_are_events: bool) -> int:
        """
        Helper: backtest _DenseExitStrategy directly with the given flag and count trades.
        This shows ground truth: with signals_are_events=False, trades close; with True, they don't.
        """
        strategy = _DenseExitStrategy({})
        ohlc_price = self.ohlc.to_price_space() if self.ohlc.is_log_space else self.ohlc
        signals = strategy.generate_signals(ohlc_price)
        signals_df = signals.to_frame(name="strategy_0")
        log_returns = ohlc_price.compute_log_returns()

        self.backtester.run_backtest(signals_df, log_returns, signals_are_events=signals_are_events)
        detailed = self.backtester.extract_trades([0])[0]
        return detailed.num_trades

    def test_events_mode_does_not_close_positions(self):
        """
        Sanity check: with signals_are_events=True (the buggy path), dense 0-exits
        are treated as hold → very few or zero separate closed trades, position stays open.
        """
        trades_buggy = self._count_trades_via_direct_backtest(signals_are_events=True)
        trades_correct = self._count_trades_via_direct_backtest(signals_are_events=False)
        # The correct path must close more trades (exits are real exits, not holds)
        assert trades_correct > trades_buggy, (
            f"Expected more closed trades with signals_are_events=False ({trades_correct}) "
            f"than with True ({trades_buggy}). Bug not reproduced."
        )

    def test_optimizer_closes_positions_for_dense_strategy(self):
        """
        Core assertion: after the fix, StrategyOptimizer on a SIGNALS_ARE_EVENTS=False
        strategy must produce backtest results with multiple closed trades — not a single
        unclosed position from start to end.
        """
        param_grid = {"dummy": [1]}
        optimizer = StrategyOptimizer(
            strategy_class=_DenseExitStrategy,
            param_grid=param_grid,
            backtester=self.backtester,
            objective_metric=MetricType.SHARPE_RATIO,
        )
        optimizer.verbose = False

        result = optimizer.optimize(
            self.ohlc,
            metrics_to_calculate=[MetricType.SHARPE_RATIO],
            use_permutations=False,
        )

        # With the fix: optimizer should use signals_are_events=False → trades actually close.
        # We verify by checking that trade returns exist and are finite (not inf/-inf from
        # a single unclosed position spanning the whole dataset).
        n_trades_in_result = int(result.all_results.iloc[0]["n_trades"])
        assert n_trades_in_result >= 5, (
            f"Expected multiple closed trades (dense exits every 5 bars over 300 bars), "
            f"got {n_trades_in_result}. Bug: positions never close."
        )

    def test_ma_strategy_optimization_unchanged(self):
        """
        Regression: MovingAverageCrossStrategy (SIGNALS_ARE_EVENTS=True) optimization
        must still work correctly after the fix — best_params from tested combinations.
        """
        param_grid = {"fast_window": [5, 10], "slow_window": [20, 30]}
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=self.backtester,
            objective_metric=MetricType.ROMAD,
        )
        optimizer.verbose = False

        result = optimizer.optimize(
            self.ohlc,
            metrics_to_calculate=[MetricType.ROMAD],
            use_permutations=False,
        )

        expected_combinations = [
            {"fast_window": 5, "slow_window": 20},
            {"fast_window": 5, "slow_window": 30},
            {"fast_window": 10, "slow_window": 20},
            {"fast_window": 10, "slow_window": 30},
        ]
        assert result.best_params in expected_combinations, f"MA best_params not from tested grid: {result.best_params}"
        assert result.optimization_success, "MA optimization must succeed"
        assert len(result.all_results) == 4, "MA must test all 4 combinations"
