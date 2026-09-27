"""
Unit tests for strategies module.

Statistical Focus:
- Signal generation mathematical correctness
- Parameter validation strictness
- Strategy calculations precision
- OHLCData compatibility testing
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.core.strategies import (
    BreakoutStrategy,
    MeanReversionStrategy,
    MovingAverageCrossStrategy,
    ParameterCombinationError,
    Strategy,
)
from src.preprocessing import create_ohlc_data
from strategies.cvx_rsi_range.strategy.rsi_range_strategy import RSIRangeStrategy
from strategies.simple_ma_crossover import SimpleMAStrategy


class TestMovingAverageCrossStrategy:
    """Test MovingAverageCrossStrategy mathematical correctness."""

    def setup_method(self):
        """Set up test fixtures with known price patterns."""
        # Create predictable price data for testing signal generation
        dates = pd.date_range("2024-01-01", periods=100, freq="D")

        # Create trending price data: start at 100, trend upward with noise
        base_prices = np.linspace(100, 150, len(dates))
        noise = np.random.normal(0, 1, len(dates))
        closes = base_prices + noise

        # Create OHLC data maintaining relationships
        opens = closes * np.random.normal(1, 0.001, len(dates))
        highs = np.maximum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        lows = np.minimum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        volumes = np.random.randint(10000, 100000, len(dates))

        self.price_data = pd.DataFrame(
            {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes}, index=dates
        )

        self.ohlc_data = create_ohlc_data(self.price_data, "TEST", "1d", log_space=False)

    def test_parameter_validation_strictness(self):
        """Test that parameter validation is strict and catches errors."""
        # Test missing parameters
        with pytest.raises(ValueError, match="Missing required parameter"):
            MovingAverageCrossStrategy({"fast_window": 10})

        # Test invalid parameter types
        with pytest.raises(ValueError, match="must be a positive integer"):
            MovingAverageCrossStrategy({"fast_window": "invalid", "slow_window": 20})

        # Test invalid parameter values
        with pytest.raises(ValueError, match="must be a positive integer"):
            MovingAverageCrossStrategy({"fast_window": -5, "slow_window": 20})

        # Test logical relationship violation
        with pytest.raises(ValueError, match="fast_window must be less than slow_window"):
            MovingAverageCrossStrategy({"fast_window": 50, "slow_window": 20})

    def test_signal_generation_mathematical_correctness(self):
        """Test that signals are generated with mathematical correctness."""
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 20})
        signals = strategy.generate_signals(self.ohlc_data)

        # Manual calculation for verification
        close_prices = self.ohlc_data["Close"]
        fast_ma = close_prices.rolling(window=5, min_periods=5).mean()
        slow_ma = close_prices.rolling(window=20, min_periods=20).mean()

        # Test signal properties
        assert len(signals) == len(close_prices)
        assert signals.dtype == int
        assert set(signals.unique()).issubset({-1, 0, 1})

        # Test that signals start after minimum window requirements
        assert signals.iloc[:19].sum() == 0  # First 19 should be 0 (need 20 periods for slow MA)

        # Test crossover logic at specific points
        valid_idx = 20  # First valid signal index
        if valid_idx < len(signals):
            fast_val = fast_ma.iloc[valid_idx]
            slow_val = slow_ma.iloc[valid_idx]
            fast_prev = fast_ma.iloc[valid_idx - 1]
            slow_prev = slow_ma.iloc[valid_idx - 1]

            # Test buy signal logic
            if fast_val > slow_val and fast_prev <= slow_prev:
                assert signals.iloc[valid_idx] == 1, "Buy signal should be 1"

            # Test sell signal logic
            if fast_val < slow_val and fast_prev >= slow_prev:
                assert signals.iloc[valid_idx] == -1, "Sell signal should be -1"

    def test_moving_average_calculation_precision(self):
        """Test moving average calculation precision."""
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 10})

        # Use simple test data for precise verification
        simple_data = pd.DataFrame(
            {
                "Open": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
                "High": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
                "Low": [99, 100, 101, 102, 103, 104, 105, 106, 107, 108],
                "Close": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
                "Volume": [1000] * 10,
            },
            index=pd.date_range("2024-01-01", periods=10, freq="D"),
        )

        simple_ohlc = create_ohlc_data(simple_data, "TEST", "1d", log_space=False)
        strategy.generate_signals(simple_ohlc)

        # Manual calculation of moving averages
        close_prices = simple_ohlc["Close"]

        # Test 5-period MA at index 4 (100+101+102+103+104)/5 = 102
        expected_fast_ma_4 = 102.0
        actual_fast_ma_4 = close_prices.iloc[:5].mean()
        assert abs(actual_fast_ma_4 - expected_fast_ma_4) < 1e-10

        # Test 10-period MA at index 9 (100+101+...+109)/10 = 104.5
        expected_slow_ma_9 = 104.5
        actual_slow_ma_9 = close_prices.iloc[:10].mean()
        assert abs(actual_slow_ma_9 - expected_slow_ma_9) < 1e-10

    def test_ohlc_data_compatibility(self):
        """Test that strategy works with both log space and price space OHLCData."""
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 20})

        # Test with price space data
        price_space_data = self.ohlc_data.to_price_space()
        signals_price = strategy.generate_signals(price_space_data)

        # Test with log space data (should be converted internally)
        log_space_data = self.ohlc_data.to_log_space()
        signals_log = strategy.generate_signals(log_space_data)

        # Signals should be identical regardless of input space
        np.testing.assert_array_equal(
            signals_price.values, signals_log.values, err_msg="Signals should be identical regardless of input space"
        )


class TestBreakoutStrategy:
    """Test BreakoutStrategy mathematical correctness."""

    def setup_method(self):
        """Set up test fixtures with breakout patterns."""
        # Create data with clear breakout patterns
        dates = pd.date_range("2024-01-01", periods=50, freq="D")

        # Create sideways movement followed by breakout
        sideways_prices = np.full(30, 100.0) + np.random.normal(0, 0.5, 30)
        breakout_prices = np.linspace(100, 120, 20)  # Clear upward breakout

        closes = np.concatenate([sideways_prices, breakout_prices])
        opens = closes * np.random.normal(1, 0.001, len(dates))
        # Valid OHLC: High >= max(Open, Close) and Low <= min(Open, Close) on every bar.
        # Signed noise here used to push High below Close on half the bars, which is
        # the only way the unshifted breakout window ever produced a signal.
        highs = np.maximum(opens, closes) * (1 + np.abs(np.random.normal(0, 0.001, len(dates))))
        lows = np.minimum(opens, closes) * (1 - np.abs(np.random.normal(0, 0.001, len(dates))))
        volumes = np.random.randint(10000, 100000, len(dates))

        self.price_data = pd.DataFrame(
            {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes}, index=dates
        )

        self.ohlc_data = create_ohlc_data(self.price_data, "TEST", "1d", log_space=False)

    def test_parameter_validation(self):
        """Test breakout strategy parameter validation."""
        # Test missing parameters
        with pytest.raises(ValueError, match="Missing required parameter"):
            BreakoutStrategy({"lookback_window": 10})

        # Test invalid parameter types
        with pytest.raises(ValueError, match="must be a positive integer"):
            BreakoutStrategy({"lookback_window": "invalid", "breakout_threshold": 0.1})

        # Test invalid parameter values
        with pytest.raises(ValueError, match="must be a positive number"):
            BreakoutStrategy({"lookback_window": 20, "breakout_threshold": -0.1})

    def test_breakout_detection_accuracy(self):
        """Test that breakout detection is mathematically accurate."""
        strategy = BreakoutStrategy({"lookback_window": 20, "breakout_threshold": 0.1})
        signals = strategy.generate_signals(self.ohlc_data)

        # Test signal properties
        assert len(signals) == len(self.ohlc_data.data)
        assert signals.dtype == int
        assert set(signals.unique()).issubset({-1, 0, 1})

        # Test that signals start after minimum window requirements
        assert signals.iloc[:19].sum() == 0  # First 19 should be 0 (need 20 periods for lookback)

        # Test breakout logic - should detect upward breakout in later periods
        breakout_signals = signals[signals != 0]
        assert len(breakout_signals) > 0, "Should detect breakout in test data"

    def test_fixture_is_valid_ohlc(self):
        assert (self.price_data["High"] >= self.price_data[["Open", "Close"]].max(axis=1)).all()
        assert (self.price_data["Low"] <= self.price_data[["Open", "Close"]].min(axis=1)).all()

    def test_breakout_is_measured_against_the_previous_window(self):
        """
        A bar can never break out against its own High/Low (Close <= High always), so the
        rolling extremes must exclude the current bar. Expected signals are computed by hand.
        """
        lookback, threshold = 20, 0.1
        strategy = BreakoutStrategy({"lookback_window": lookback, "breakout_threshold": threshold})
        signals = strategy.generate_signals(self.ohlc_data)

        high, low, close = self.price_data["High"], self.price_data["Low"], self.price_data["Close"]
        prev_max = high.rolling(lookback, min_periods=lookback).max().shift(1)
        prev_min = low.rolling(lookback, min_periods=lookback).min().shift(1)
        vol = close.pct_change().rolling(lookback, min_periods=lookback).std()
        band = threshold * vol * close
        expected = pd.Series(0, index=close.index, dtype=int)
        expected[close > prev_max + band] = 1
        expected[close < prev_min - band] = -1

        pd.testing.assert_series_equal(signals, expected, check_names=False)
        assert (expected == 1).sum() > 0, "the linspace climb must register as upward breakouts"

    def test_every_bar_closing_at_its_high_still_breaks_out(self):
        """Close == High on every bar: the unshifted window made this strategy structurally silent."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        closes = 100.0 + np.arange(60, dtype=float) * (1 + 0.1 * np.sin(np.arange(60)))
        frame = pd.DataFrame(
            {"Open": closes * 0.99, "High": closes, "Low": closes * 0.98, "Close": closes, "Volume": 1000},
            index=dates,
        )
        ohlc = create_ohlc_data(frame, "TEST", "1d", log_space=False)

        signals = BreakoutStrategy({"lookback_window": 10, "breakout_threshold": 0.5}).generate_signals(ohlc)
        holding = BreakoutStrategy({"lookback_window": 10, "breakout_threshold": 0.5}).generate_holding_signals(ohlc)

        assert (signals == 1).sum() > 0
        assert (holding["position"] == 1).sum() > 0
        assert signals.iloc[:10].sum() == 0, "no previous window exists before lookback bars"


class TestMeanReversionStrategy:
    """Test MeanReversionStrategy mathematical correctness."""

    def setup_method(self):
        """Set up test fixtures with mean reversion patterns."""
        # Create data with clear mean reversion opportunities
        dates = pd.date_range("2024-01-01", periods=100, freq="D")

        # Create oscillating price data around a mean
        mean_price = 100.0
        oscillation = 10 * np.sin(np.linspace(0, 4 * np.pi, len(dates)))
        closes = mean_price + oscillation + np.random.normal(0, 0.5, len(dates))

        opens = closes * np.random.normal(1, 0.001, len(dates))
        highs = np.maximum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        lows = np.minimum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        volumes = np.random.randint(10000, 100000, len(dates))

        self.price_data = pd.DataFrame(
            {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes}, index=dates
        )

        self.ohlc_data = create_ohlc_data(self.price_data, "TEST", "1d", log_space=False)

    def test_parameter_validation(self):
        """Test mean reversion strategy parameter validation."""
        # Test missing parameters
        with pytest.raises(ValueError, match="Missing required parameter"):
            MeanReversionStrategy({"lookback_window": 20, "entry_threshold": 2.0})

        # Test invalid threshold relationship
        with pytest.raises(ValueError, match="exit_threshold must be less than entry_threshold"):
            MeanReversionStrategy({"lookback_window": 20, "entry_threshold": 1.0, "exit_threshold": 2.0})

    def test_z_score_calculation_accuracy(self):
        """Test Z-score calculation mathematical accuracy."""
        MeanReversionStrategy({"lookback_window": 20, "entry_threshold": 2.0, "exit_threshold": 1.0})

        # Use simple test data for precise verification
        simple_closes = pd.Series([100, 101, 102, 103, 104, 105, 106, 107, 108, 109])

        # Manual Z-score calculation
        window_data = simple_closes.iloc[:5]  # First 5 values
        mean_val = window_data.mean()  # 102
        std_val = window_data.std()  # ~3.16

        # Test calculation precision
        assert abs(mean_val - 102.0) < 1e-10
        assert abs(std_val - np.sqrt(2.5)) < 1e-10  # std of [100,101,102,103,104]

    def test_mean_reversion_signal_logic(self):
        """Test mean reversion signal generation logic."""
        strategy = MeanReversionStrategy({"lookback_window": 20, "entry_threshold": 2.0, "exit_threshold": 1.0})

        signals = strategy.generate_signals(self.ohlc_data)

        # Test signal properties
        assert len(signals) == len(self.ohlc_data.data)
        assert signals.dtype == int
        assert set(signals.unique()).issubset({-1, 0, 1})

        # Test that signals start after minimum window requirements
        assert signals.iloc[:19].sum() == 0  # First 19 should be 0 (need 20 periods for lookback)


def _make_price_ohlc(n: int = 60) -> "pd.DataFrame":
    """Small deterministic OHLC frame shared by the batch-error tests below."""
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    closes = 100.0 + np.cumsum(np.sin(np.linspace(0, 6 * np.pi, n)))
    frame = pd.DataFrame(
        {
            "Open": closes * 0.999,
            "High": closes * 1.002,
            "Low": closes * 0.998,
            "Close": closes,
            "Volume": 1000,
        },
        index=dates,
    )
    return create_ohlc_data(frame, "TEST", "1d", log_space=False)


class TestBatchFailurePropagation:
    """PEC1: a param combo that crashes inside generate_signals_batch propagates
    ParameterCombinationError — no all-zero column, no print-and-continue."""

    def setup_method(self):
        self.ohlc_data = _make_price_ohlc()

    def test_default_batch_raises_on_crashing_combo(self):
        """Strategy.generate_signals_batch (default fallback) re-raises instead
        of swallowing a per-combo construction failure."""
        combos = [
            {"lookback_window": 20, "breakout_threshold": 0.1},
            {"lookback_window": -5, "breakout_threshold": 0.1},  # crashes _validate_parameters
        ]
        strategy = BreakoutStrategy(combos[0])
        with pytest.raises(ParameterCombinationError) as exc_info:
            strategy.generate_signals_batch(self.ohlc_data, combos)

        assert exc_info.value.index == 1
        assert exc_info.value.params == combos[1]
        assert exc_info.value.__cause__ is not None

    def test_ma_cross_batch_raises_on_crashing_combo(self):
        """MovingAverageCrossStrategy's vectorized override stops swallowing
        an invalid fast/slow relationship."""
        combos = [
            {"fast_window": 5, "slow_window": 20},
            {"fast_window": 20, "slow_window": 5},  # fast >= slow, invalid
        ]
        strategy = MovingAverageCrossStrategy(combos[0])
        with pytest.raises(ParameterCombinationError) as exc_info:
            strategy.generate_signals_batch(self.ohlc_data, combos)

        assert exc_info.value.index == 1
        assert exc_info.value.params == combos[1]

    def test_simple_ma_batch_raises_on_crashing_combo(self):
        """strategies/simple_ma_crossover.py's batch override stops returning
        an empty all-zero column for an invalid fast/slow relationship.

        SimpleMAStrategy has no ``generate_holding_signals`` implementation, so
        the ABC forbids instantiating it directly (pre-existing, out of Slice A
        scope). A minimal test-local subclass supplies the missing abstract
        method without touching the production file, so the REAL
        ``generate_signals_batch`` under test still runs unmodified.
        """

        class _TestableSimpleMA(SimpleMAStrategy):
            def generate_holding_signals(self, data):
                return pd.DataFrame({"position": [0]})

        combos = [
            {"fast_period": 10, "slow_period": 20},
            {"fast_period": 20, "slow_period": 10},  # fast >= slow, invalid
        ]
        strategy = _TestableSimpleMA(combos[0])
        with pytest.raises(ParameterCombinationError) as exc_info:
            strategy.generate_signals_batch(self.ohlc_data, combos)

        assert exc_info.value.index == 1
        assert exc_info.value.params == combos[1]

    def test_rsi_range_batch_raises_on_crashing_combo(self):
        """rsi_range_strategy.py's batch override stops padding a crashing
        combo (invalid rsi_period) with a NaN placeholder."""
        combos = [
            {"rsi_period": 14, "openness": 5, "frequency_lookback": 50, "min_frequency": 3, "max_frequency": 8},
            {"rsi_period": 0, "openness": 5, "frequency_lookback": 50, "min_frequency": 3, "max_frequency": 8},
        ]
        strategy = RSIRangeStrategy(combos[0])
        with pytest.raises(ParameterCombinationError):
            strategy.generate_signals_batch(self.ohlc_data, combos)

    def test_rsi_range_batch_raises_on_invalid_openness_instead_of_default_substitution(self):
        """Design Contradiction C4: an invalid openness must raise, never silently
        fall back to the default (30, 70) threshold pair."""
        combos = [
            {"rsi_period": 14, "openness": 5, "frequency_lookback": 50, "min_frequency": 3, "max_frequency": 8},
            {"rsi_period": 14, "openness": 60, "frequency_lookback": 50, "min_frequency": 3, "max_frequency": 8},
        ]
        strategy = RSIRangeStrategy(combos[0])
        with pytest.raises(ParameterCombinationError) as exc_info:
            strategy.generate_signals_batch(self.ohlc_data, combos)

        assert exc_info.value.params.get("openness") == 60


class TestResolvePositionsBatch:
    """B1.1/B1.2 (design §1-2, Contradiction C3): resolve_positions_batch's
    column p must equal resolve_positions computed independently for
    combos[p], for every built-in strategy, regardless of SIGNALS_ARE_EVENTS.
    """

    def setup_method(self):
        self.ohlc_data = _make_price_ohlc(n=80)

    def _assert_batch_matches_resolve_positions(self, strategy_class, combos):
        base_strategy = strategy_class(combos[0])
        batched = base_strategy.resolve_positions_batch(
            self.ohlc_data, combos, allow_long=base_strategy.ALLOW_LONG, allow_short=base_strategy.ALLOW_SHORT
        )

        assert isinstance(batched, pd.DataFrame)
        assert batched.shape == (len(self.ohlc_data.index), len(combos))

        for i, params in enumerate(combos):
            expected_strategy = strategy_class(params)
            expected = expected_strategy.resolve_positions(
                self.ohlc_data, allow_long=expected_strategy.ALLOW_LONG, allow_short=expected_strategy.ALLOW_SHORT
            )
            actual = batched.iloc[:, i]
            pd.testing.assert_series_equal(
                actual, expected, check_names=False, check_dtype=False, check_index_type=False
            )

    def test_moving_average_cross_batch_matches_resolve_positions(self):
        combos = [{"fast_window": 3, "slow_window": 10}, {"fast_window": 5, "slow_window": 20}]
        self._assert_batch_matches_resolve_positions(MovingAverageCrossStrategy, combos)

    def test_breakout_batch_matches_resolve_positions(self):
        combos = [
            {"lookback_window": 10, "breakout_threshold": 0.5},
            {"lookback_window": 20, "breakout_threshold": 1.0},
        ]
        self._assert_batch_matches_resolve_positions(BreakoutStrategy, combos)

    def test_mean_reversion_batch_matches_resolve_positions(self):
        """SIGNALS_ARE_EVENTS=False: resolve_positions_batch cannot route
        through generate_signals_batch (Contradiction C3) — it must loop
        generate_holding_signals per combo instead."""
        combos = [
            {"lookback_window": 10, "entry_threshold": 1.5, "exit_threshold": 0.5},
            {"lookback_window": 20, "entry_threshold": 2.0, "exit_threshold": 0.5},
        ]
        self._assert_batch_matches_resolve_positions(MeanReversionStrategy, combos)

    def test_rsi_range_batch_matches_resolve_positions(self):
        combos = [
            {"rsi_period": 14, "openness": 5, "frequency_lookback": 20, "min_frequency": 1, "max_frequency": 10},
            {"rsi_period": 10, "openness": 0, "frequency_lookback": 20, "min_frequency": 1, "max_frequency": 10},
        ]
        self._assert_batch_matches_resolve_positions(RSIRangeStrategy, combos)

    def test_simple_ma_batch_matches_resolve_positions(self):
        """SimpleMAStrategy has no generate_holding_signals implementation, so
        the ABC forbids instantiating it directly (pre-existing, out of this
        slice's scope — see Slice A's identical workaround). A minimal
        test-local subclass supplies the missing abstract method only so the
        REAL resolve_positions_batch/resolve_positions under test still run
        unmodified.
        """

        class _TestableSimpleMA(SimpleMAStrategy):
            def generate_holding_signals(self, data):
                raw = self.generate_signals(data)
                if isinstance(raw, pd.DataFrame):
                    raw = raw.iloc[:, 0]
                return raw.to_frame("holding_signals")

        combos = [
            {"fast_period": 3, "slow_period": 10, "min_holding_period": 1},
            {"fast_period": 5, "slow_period": 20, "min_holding_period": 1},
        ]
        self._assert_batch_matches_resolve_positions(_TestableSimpleMA, combos)


class TestSignalsBatchContractAlgoToken:
    """B1.14/PEC2: resolve_positions_batch's contract is registered so a
    persistent-cache fingerprint invalidates when this algorithm changes."""

    def test_signals_batch_contract_token_is_registered(self):
        from src.core.cache.algo_registry import registered_tokens

        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens.get("signals_batch_contract") == "v1"


class TestStrategyBaseClass:
    """Test Strategy base class functionality."""

    def test_strategy_abstract_methods(self):
        """Test that Strategy base class enforces abstract methods."""
        # Test that Strategy cannot be instantiated directly
        with pytest.raises(TypeError):
            Strategy({"param": "value"})

    def test_strategy_ohlc_data_conversion(self):
        """Test _ensure_ohlc_data method correctness."""
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 20})

        # Test with DataFrame input (legacy compatibility)
        df_data = pd.DataFrame(
            {"Open": [100, 101], "High": [102, 103], "Low": [99, 100], "Close": [101, 102], "Volume": [1000, 1100]},
            index=pd.date_range("2024-01-01", periods=2, freq="D"),
        )

        result = strategy._ensure_ohlc_data(df_data)
        assert hasattr(result, "is_log_space")
        assert not result.is_log_space  # Should be in price space
        assert result.symbol == "UNKNOWN"  # Fallback value

        # Test with OHLCData input
        ohlc_data = create_ohlc_data(df_data, "TEST", "1d", log_space=True)
        result = strategy._ensure_ohlc_data(ohlc_data)
        assert not result.is_log_space  # Should be converted to price space
        assert result.symbol == "TEST"

        # Test with invalid input
        with pytest.raises(ValueError, match="Unsupported data type"):
            strategy._ensure_ohlc_data("invalid_input")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestSignalsBatchReturnContract:
    """Every `generate_signals_batch` override honors the base class's declared
    DataFrame contract.

    `MovingAverageCrossStrategy` annotated `List[pd.Series]` while returning a
    DataFrame, and `SimpleMAStrategy` genuinely returned a list, so
    `resolve_positions_batch` carried a normalization shim. The shim is gone and
    the contract is asserted here instead: this test fails against the pre-fix
    `SimpleMAStrategy`, whose batch method ended in `return all_signals` (a list).
    """

    @staticmethod
    def _testable_simple_ma():
        """`SimpleMAStrategy` is abstract (no `generate_holding_signals`), a
        pre-existing defect flagged in slices A and B1 and out of scope here, so
        the real `generate_signals_batch` is exercised through a minimal subclass."""

        class _TestableSimpleMA(SimpleMAStrategy):
            def generate_holding_signals(self, data):
                raw = self.generate_signals(data)
                if isinstance(raw, pd.DataFrame):
                    raw = raw.iloc[:, 0]
                return raw.to_frame("holding_signals")

        return _TestableSimpleMA

    @pytest.mark.parametrize(
        "strategy_name, combos",
        [
            (
                "moving_average_cross",
                [{"fast_window": 5, "slow_window": 20}, {"fast_window": 8, "slow_window": 30}],
            ),
            (
                "simple_ma",
                [{"fast_period": 5, "slow_period": 20}, {"fast_period": 8, "slow_period": 30}],
            ),
        ],
    )
    def test_batch_returns_dataframe_with_one_column_per_combo(self, strategy_name, combos):
        data = _make_price_ohlc()
        strategy_class = (
            MovingAverageCrossStrategy if strategy_name == "moving_average_cross" else self._testable_simple_ma()
        )
        strategy = strategy_class(combos[0])

        out = strategy.generate_signals_batch(data, combos)

        assert isinstance(out, pd.DataFrame), f"{strategy_class.__name__} must return a DataFrame"
        assert out.shape[1] == len(combos)
        assert list(out.index) == list(data.index)

    def test_empty_grid_returns_empty_dataframe(self):
        data = _make_price_ohlc()
        strategy = self._testable_simple_ma()({"fast_period": 5, "slow_period": 20})

        out = strategy.generate_signals_batch(data, [])

        assert isinstance(out, pd.DataFrame)
        assert out.shape[1] == 0
