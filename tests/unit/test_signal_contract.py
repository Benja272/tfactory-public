"""
Contract tests for concrete strategy classes in src/core/strategies.py.

Verifies that every concrete strategy:
  - Exposes ALLOW_LONG, ALLOW_SHORT, SIGNALS_ARE_EVENTS class attributes
  - Has a signal_legend() method returning a dict covering {1, -1, 2, 0}
  - resolve_positions() returns a valid position series/DataFrame with values in {-1, 0, 1}

Tests are written first (TDD). They will fail until strategies.py is updated.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.strategies import (
    BreakoutStrategy,
    MeanReversionStrategy,
    MovingAverageCrossStrategy,
    Strategy,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def make_price_df(n=100) -> pd.DataFrame:
    """Synthetic price DataFrame, deterministic."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    base = np.linspace(100.0, 120.0, n)
    noise = rng.normal(0, 0.5, n)
    close = base + noise
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.001, n)),
            "High": close * (1 + np.abs(rng.normal(0, 0.002, n))),
            "Low": close * (1 - np.abs(rng.normal(0, 0.002, n))),
            "Close": close,
            "Volume": rng.integers(1000, 10000, n),
        },
        index=dates,
    )


CONCRETE_STRATEGIES = [
    (MovingAverageCrossStrategy, {"fast_window": 5, "slow_window": 20}),
    (MeanReversionStrategy, {"lookback_window": 20, "entry_threshold": 1.5, "exit_threshold": 0.5}),
    (BreakoutStrategy, {"lookback_window": 20, "breakout_threshold": 0.5}),
]


# ---------------------------------------------------------------------------
# Class-attribute contract tests
# ---------------------------------------------------------------------------


class TestStrategyClassAttributes:
    """Every concrete strategy must declare the three capability flags."""

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_has_allow_long(self, strategy_cls, params):
        assert hasattr(strategy_cls, "ALLOW_LONG"), f"{strategy_cls.__name__} is missing ALLOW_LONG class attribute"
        assert isinstance(strategy_cls.ALLOW_LONG, bool)

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_has_allow_short(self, strategy_cls, params):
        assert hasattr(strategy_cls, "ALLOW_SHORT"), f"{strategy_cls.__name__} is missing ALLOW_SHORT class attribute"
        assert isinstance(strategy_cls.ALLOW_SHORT, bool)

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_has_signals_are_events(self, strategy_cls, params):
        assert hasattr(strategy_cls, "SIGNALS_ARE_EVENTS"), (
            f"{strategy_cls.__name__} is missing SIGNALS_ARE_EVENTS class attribute"
        )
        assert isinstance(strategy_cls.SIGNALS_ARE_EVENTS, bool)

    def test_base_defaults_allow_long_true(self):
        """Base Strategy must default ALLOW_LONG to True."""
        assert Strategy.ALLOW_LONG is True

    def test_base_defaults_allow_short_false(self):
        """Base Strategy must default ALLOW_SHORT to False."""
        assert Strategy.ALLOW_SHORT is False

    def test_base_defaults_signals_are_events_true(self):
        """Base Strategy must default SIGNALS_ARE_EVENTS to True."""
        assert Strategy.SIGNALS_ARE_EVENTS is True

    def test_mean_reversion_signals_are_events_false(self):
        """MeanReversionStrategy already returns dense held positions → flag must be False."""
        assert MeanReversionStrategy.SIGNALS_ARE_EVENTS is False


# ---------------------------------------------------------------------------
# signal_legend() contract tests
# ---------------------------------------------------------------------------


class TestSignalLegend:
    """signal_legend() must return a dict covering all four signal codes."""

    REQUIRED_KEYS = {1, -1, 2, 0}

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_signal_legend_exists(self, strategy_cls, params):
        instance = strategy_cls(params)
        assert hasattr(instance, "signal_legend"), f"{strategy_cls.__name__} is missing signal_legend()"
        assert callable(instance.signal_legend)

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_signal_legend_returns_dict(self, strategy_cls, params):
        instance = strategy_cls(params)
        legend = instance.signal_legend()
        assert isinstance(legend, dict), (
            f"{strategy_cls.__name__}.signal_legend() must return a dict, got {type(legend)}"
        )

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_signal_legend_covers_all_codes(self, strategy_cls, params):
        """Legend must include keys for GO_LONG, GO_SHORT, CLOSE, NO_ACTION."""
        instance = strategy_cls(params)
        legend = instance.signal_legend()
        missing = self.REQUIRED_KEYS - set(legend.keys())
        assert not missing, f"{strategy_cls.__name__}.signal_legend() is missing keys: {missing}"

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_signal_legend_values_are_non_empty_strings(self, strategy_cls, params):
        instance = strategy_cls(params)
        legend = instance.signal_legend()
        for key in self.REQUIRED_KEYS:
            val = legend[key]
            assert isinstance(val, str) and val.strip(), (
                f"{strategy_cls.__name__}.signal_legend()[{key}] must be a non-empty string"
            )

    def test_ma_strategy_has_custom_legend(self):
        """MovingAverageCrossStrategy should override with MA-specific wording."""
        instance = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 20})
        legend = instance.signal_legend()
        # Must still cover all keys
        assert set(legend.keys()) >= {1, -1, 2, 0}
        # The long-entry description should mention MA or crossover
        long_desc = legend[1].lower()
        assert any(word in long_desc for word in ("ma", "moving", "cross", "fast", "slow")), (
            f"MA strategy GO_LONG legend should reference moving averages: '{legend[1]}'"
        )


# ---------------------------------------------------------------------------
# resolve_positions() contract tests
# ---------------------------------------------------------------------------


class TestResolvePositions:
    """resolve_positions() must exist and return valid position values."""

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_resolve_positions_exists(self, strategy_cls, params):
        instance = strategy_cls(params)
        assert hasattr(instance, "resolve_positions"), f"{strategy_cls.__name__} is missing resolve_positions()"
        assert callable(instance.resolve_positions)

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_resolve_positions_returns_series_or_df(self, strategy_cls, params):
        data = make_price_df()
        instance = strategy_cls(params)
        result = instance.resolve_positions(data, allow_long=instance.ALLOW_LONG, allow_short=instance.ALLOW_SHORT)
        assert isinstance(result, (pd.Series, pd.DataFrame)), (
            f"{strategy_cls.__name__}.resolve_positions() must return Series or DataFrame"
        )

    @pytest.mark.parametrize("strategy_cls,params", CONCRETE_STRATEGIES)
    def test_resolve_positions_values_valid(self, strategy_cls, params):
        """Resolved positions must only contain {-1, 0, 1}."""
        data = make_price_df()
        instance = strategy_cls(params)
        result = instance.resolve_positions(data, allow_long=instance.ALLOW_LONG, allow_short=instance.ALLOW_SHORT)
        if isinstance(result, pd.DataFrame):
            vals = set(result.values.flatten().tolist())
        else:
            vals = set(result.tolist())
        assert vals.issubset({-1, 0, 1}), (
            f"{strategy_cls.__name__}.resolve_positions() returned invalid values: {vals - {-1, 0, 1}}"
        )

    def test_ma_resolve_positions_event_strategy(self):
        """MA (SIGNALS_ARE_EVENTS=True) must use events_to_positions internally."""
        data = make_price_df(n=100)
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 20})
        result = strategy.resolve_positions(data, allow_long=True, allow_short=False)
        # Result must be a Series (single strategy), values in {-1,0,1}
        assert isinstance(result, pd.Series)
        assert set(result.unique()).issubset({-1, 0, 1})

    def test_mean_reversion_resolve_positions_not_double_converted(self):
        """MeanReversionStrategy (SIGNALS_ARE_EVENTS=False) must return held positions directly."""
        data = make_price_df(n=100)
        strategy = MeanReversionStrategy({"lookback_window": 20, "entry_threshold": 1.5, "exit_threshold": 0.5})
        result = strategy.resolve_positions(data, allow_long=True, allow_short=False)
        # Must return Series or single-column DataFrame with values in {-1, 0, 1}
        if isinstance(result, pd.DataFrame):
            vals = set(result.values.flatten().tolist())
        else:
            vals = set(result.tolist())
        assert vals.issubset({-1, 0, 1})


# ---------------------------------------------------------------------------
# ffill removal sanity check — MA generate_signals must be sparse
# ---------------------------------------------------------------------------


class TestMASignalsAreSparse:
    """After removing the dead ffill, generate_signals must emit sparse events (not dense positions)."""

    def test_ma_signals_mostly_zero(self):
        """MA crossover signals: the vast majority of bars should be 0 (no event)."""
        data = make_price_df(n=200)
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 50})
        signals = strategy.generate_signals(data)

        if isinstance(signals, pd.DataFrame):
            vals = signals.iloc[:, 0]
        else:
            vals = signals

        # Drop NaN
        vals = vals.dropna()
        nonzero_pct = (vals != 0).mean()

        # After ffill removal, sparse signals: crossovers happen rarely.
        # A 5/50 MA over 200 bars should have at most 10% non-zero bars.
        assert nonzero_pct < 0.10, (
            f"MA generate_signals is NOT sparse (ffill still active?): {nonzero_pct:.1%} non-zero bars (expected < 10%)"
        )

    def test_ma_batch_signals_mostly_zero(self):
        """generate_signals_batch must also be sparse after ffill removal."""
        data = make_price_df(n=200)
        strategy = MovingAverageCrossStrategy({"fast_window": 5, "slow_window": 50})
        params = [{"fast_window": 5, "slow_window": 50}]
        signals_df = strategy.generate_signals_batch(data, params)

        assert isinstance(signals_df, pd.DataFrame)
        col = signals_df.iloc[:, 0].dropna()
        nonzero_pct = (col != 0).mean()
        assert nonzero_pct < 0.10, f"generate_signals_batch is NOT sparse: {nonzero_pct:.1%} non-zero"
