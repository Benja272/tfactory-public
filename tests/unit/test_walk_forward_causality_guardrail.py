"""
Unit tests for B7_GUARDRAIL: 1-bar lookahead causality check in WalkForwardLayer.

Design:
  - WalkForwardLayerConfig.enable_causality_check: bool = True (default on)
  - WalkForwardResults.causality_check_passed: Optional[bool] = None
    - None  => check disabled
    - True  => all periods where the check ran passed
    - False => at least one violation found (raises CausalityViolationError before this)
  - CausalityViolationError(RuntimeError) raised on 1-bar lookahead detection
  - When oos_end == n_data (last bar), check silently skipped for that period
  - The existing length-alignment assert at the warm-up block is NOT removed

Strict TDD: tests written before implementation. They FAIL until walk_forward_layer.py
is updated with the causality guard logic.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.strategies import MovingAverageCrossStrategy
from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.walk_forward_layer import CausalityViolationError, WalkForwardLayer
from src.preprocessing import OHLCData, create_ohlc_data

# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _make_ohlc(n: int = 500, seed: int = 0) -> OHLCData:
    """Generate deterministic price-space OHLC data with enough bars for multiple WF periods."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = np.cumprod(1 + rng.normal(0.0003, 0.01, n)) * 100.0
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


def _build_context(ohlc: OHLCData, strategy_class=MovingAverageCrossStrategy) -> LayerExecutionContext:
    """Build a minimal LayerExecutionContext for walk-forward layer tests."""
    from src.core.backtest import Backtester
    from src.core.optimization import StrategyOptimizer
    from src.preprocessing import MetricType

    param_grid = {"fast_window": [3], "slow_window": [10]}

    backtester_is = Backtester(initial_capital=10_000.0, slippage=0.001, commission=0.001, commission_type="percentage")
    backtester_oos = Backtester(
        initial_capital=10_000.0, slippage=0.001, commission=0.001, commission_type="percentage"
    )

    optimizer = StrategyOptimizer(
        strategy_class=strategy_class,
        param_grid=param_grid,
        backtester=backtester_is,
        objective_metric=MetricType.TOTAL_RETURN,
        random_state=42,
    )

    context = LayerExecutionContext(
        data=ohlc,
        strategy_class=strategy_class,
        optimizer=optimizer,
        backtester_insample=backtester_is,
        backtester_oos=backtester_oos,
        strategy_name=strategy_class.__name__,
        enable_logging=False,
    )

    total_rows = len(ohlc.data)
    oos_start = total_rows // 2
    context.data_boundaries = {
        "total_rows": total_rows,
        "insample_start": 0,
        "insample_end": oos_start,
        "oos_start": oos_start,
        "oos_end": total_rows,
    }
    return context


def _make_config(
    enable_causality_check: bool = True,
    train_size: int = 60,
    step_size: int = 40,
    min_oos_size: int = 30,
) -> WalkForwardLayerConfig:
    """Create a WalkForwardLayerConfig with small windows for speed."""
    return WalkForwardLayerConfig(
        train_size=train_size,
        step_size=step_size,
        min_oos_size=min_oos_size,
        window_type=WindowType.INCREMENTAL,
        warmup_bars=10,
        min_trades_per_oos_period=1,
        cache_oos_bar_returns=False,
        enable_cache=False,
        enable_bootstrap_test=False,
        enable_causality_check=enable_causality_check,
    )


# ---------------------------------------------------------------------------
# Lookahead strategy for adversarial testing
# ---------------------------------------------------------------------------


class LookaheadStrategy(MovingAverageCrossStrategy):
    """
    Synthetic strategy that reads one bar into the future when generating signals.

    Overrides resolve_positions to peek at data[index+1] when computing positions,
    which triggers the 1-bar causality check: running resolve_positions on the
    extended (oos_end+1) slice produces a DIFFERENT position array at oos_start..oos_end
    compared to the un-extended slice.
    """

    def resolve_positions(self, data, allow_long: bool, allow_short: bool):
        """
        Shifted: position at bar i is determined by bar i+1 signal (1-bar lookahead).

        Strategy shifts the parent's positions forward by 1 bar so bar i carries
        bar i+1's decision — a minimal but detectable 1-bar lookahead.
        The extra data bar (when extended slice has +1 bar) changes the clipped
        positions because the shift propagates through the clip window.
        """
        base_positions = super().resolve_positions(data, allow_long, allow_short)
        # Shift positions forward by 1 bar (lookahead: use tomorrow's signal today)
        shifted = base_positions.shift(-1, fill_value=0)
        return shifted


# ---------------------------------------------------------------------------
# Test 1: causal strategy passes the check; causality_check_passed is True
# ---------------------------------------------------------------------------


class TestCausalStrategyPasses:
    """A well-behaved strategy must pass the causality check; causality_check_passed=True."""

    def test_causal_strategy_passes_check(self):
        """MovingAverageCrossStrategy is causal; check must pass without raising."""
        ohlc = _make_ohlc(n=500, seed=42)
        context = _build_context(ohlc, strategy_class=MovingAverageCrossStrategy)
        config = _make_config(enable_causality_check=True)

        layer = WalkForwardLayer()
        result = layer.execute(context=context, config=config)

        # Must not raise, and result.causality_check_passed must be True
        assert result.causality_check_passed is True, (
            f"Expected causality_check_passed=True for a causal strategy, got {result.causality_check_passed}"
        )


# ---------------------------------------------------------------------------
# Test 2: lookahead strategy raises CausalityViolationError
# ---------------------------------------------------------------------------


class TestLookaheadStrategyRaises:
    """A strategy with 1-bar lookahead must raise CausalityViolationError."""

    def test_lookahead_strategy_raises_causality_violation(self):
        """LookaheadStrategy peeks at t+1; the 1-bar extension check must detect this."""
        ohlc = _make_ohlc(n=500, seed=42)
        context = _build_context(ohlc, strategy_class=LookaheadStrategy)
        config = _make_config(enable_causality_check=True)

        layer = WalkForwardLayer()
        with pytest.raises(CausalityViolationError) as exc_info:
            layer.execute(context=context, config=config)

        # Error message must include period index and strategy class name
        msg = str(exc_info.value)
        assert "LookaheadStrategy" in msg, (
            f"Error message must include strategy class name 'LookaheadStrategy', got: {msg}"
        )
        # Period index (1-indexed) must appear as a digit in the message
        assert any(char.isdigit() for char in msg), f"Error message must include the period index, got: {msg}"


# ---------------------------------------------------------------------------
# Test 3: check disabled — lookahead strategy does NOT raise
# ---------------------------------------------------------------------------


class TestCausalityCheckDisabled:
    """When enable_causality_check=False, no CausalityViolationError is raised."""

    def test_causality_check_disabled_skips_assertion(self):
        """LookaheadStrategy must NOT raise when enable_causality_check=False."""
        ohlc = _make_ohlc(n=500, seed=42)
        context = _build_context(ohlc, strategy_class=LookaheadStrategy)
        config = _make_config(enable_causality_check=False)

        layer = WalkForwardLayer()
        # Must not raise CausalityViolationError
        result = layer.execute(context=context, config=config)

        # causality_check_passed must be None when the check is disabled
        assert result.causality_check_passed is None, (
            f"Expected causality_check_passed=None when check disabled, got {result.causality_check_passed}"
        )


# ---------------------------------------------------------------------------
# Test 4: check skipped at last bar; result.causality_check_passed is True
# ---------------------------------------------------------------------------


class TestCausalityCheckSkippedAtLastBar:
    """When oos_end == n_data (no +1 bar), the check is silently skipped for that period."""

    def test_causality_check_skipped_at_last_bar(self):
        """
        Configure data so the last OOS period ends exactly at n_data.

        If only that last period has no +1 bar and all other periods passed,
        causality_check_passed must be True (skipped periods do not flip the flag).
        """
        # Use enough data so that the optimizer sees enough bars to produce trades,
        # and the last WF period ends at exactly n_data (modular arithmetic on step_size).
        # With n=600, oos_start=300, train_size=80, step_size=60, min_oos_size=40:
        # OOS has 300 rows. Period 1: [80:140], Period 2: [140:200], ... last period ends at 300.
        n = 600
        ohlc = _make_ohlc(n=n, seed=13)
        context = _build_context(ohlc, strategy_class=MovingAverageCrossStrategy)

        total_rows = n
        oos_start = total_rows // 2  # 300
        context.data_boundaries = {
            "total_rows": total_rows,
            "insample_start": 0,
            "insample_end": oos_start,
            "oos_start": oos_start,
            "oos_end": total_rows,
        }

        config = WalkForwardLayerConfig(
            train_size=80,
            step_size=60,
            min_oos_size=40,
            window_type=WindowType.INCREMENTAL,
            warmup_bars=10,
            min_trades_per_oos_period=1,
            cache_oos_bar_returns=False,
            enable_cache=False,
            enable_bootstrap_test=False,
            enable_causality_check=True,
        )

        layer = WalkForwardLayer()
        # Must not raise even though last period has no +1 bar
        result = layer.execute(context=context, config=config)

        # The flag must be True (check ran on earlier periods and passed,
        # last period was silently skipped).
        assert result.causality_check_passed is True, (
            f"Expected causality_check_passed=True (last-bar skip is silent), got {result.causality_check_passed}"
        )


# ---------------------------------------------------------------------------
# Test 5: causality_check_passed is None when check disabled (field contract)
# ---------------------------------------------------------------------------


class TestCausalityCheckPassedFieldContract:
    """causality_check_passed is None when enable_causality_check=False."""

    def test_causality_check_passed_field_none_when_disabled(self):
        """Field must be None (not False, not True) when the check is disabled."""
        ohlc = _make_ohlc(n=500, seed=0)
        context = _build_context(ohlc, strategy_class=MovingAverageCrossStrategy)
        config = _make_config(enable_causality_check=False)

        layer = WalkForwardLayer()
        result = layer.execute(context=context, config=config)

        assert result.causality_check_passed is None, (
            f"causality_check_passed must be None when disabled, got {result.causality_check_passed!r}"
        )


# ---------------------------------------------------------------------------
# Test 6: CausalityViolationError is a subclass of RuntimeError
# ---------------------------------------------------------------------------


class TestCausalityViolationErrorHierarchy:
    """CausalityViolationError must be a RuntimeError, not AssertionError."""

    def test_causality_violation_error_is_runtime_error(self):
        """CausalityViolationError subclasses RuntimeError."""
        assert issubclass(CausalityViolationError, RuntimeError), (
            f"CausalityViolationError must be a RuntimeError, got bases: {CausalityViolationError.__bases__}"
        )
        assert not issubclass(CausalityViolationError, AssertionError), (
            "CausalityViolationError must NOT be an AssertionError"
        )

    def test_causality_violation_error_instantiable(self):
        """CausalityViolationError can be instantiated and carries the message."""
        err = CausalityViolationError("period=1, bar=5, strategy=LookaheadStrategy")
        assert isinstance(err, RuntimeError)
        assert "period=1" in str(err)


# ---------------------------------------------------------------------------
# Test 7: existing length-alignment assert (line 283) is still present
# ---------------------------------------------------------------------------


class TestAlignmentAssertStillFires:
    """
    The existing length-alignment assert inside the warm-up block must not be removed.

    We patch the strategy's resolve_positions to return wrong length on the first OOS
    (warm-up) call, and verify that AssertionError (not CausalityViolationError) is raised.
    """

    def test_alignment_assert_still_fires(self, monkeypatch):
        """Patching warm_pos length triggers AssertionError, not CausalityViolationError."""
        # Use enough data so optimizer produces valid signals (same config as bootstrap tests)
        ohlc = _make_ohlc(n=600, seed=1)
        context = _build_context(ohlc, strategy_class=MovingAverageCrossStrategy)
        # Disable causality check so only the alignment assert fires
        config = WalkForwardLayerConfig(
            train_size=80,
            step_size=50,
            min_oos_size=40,
            window_type=WindowType.INCREMENTAL,
            warmup_bars=10,
            min_trades_per_oos_period=1,
            cache_oos_bar_returns=False,
            enable_cache=False,
            enable_bootstrap_test=False,
            enable_causality_check=False,
        )

        # Monkey-patch resolve_positions on the strategy class:
        # - Training happens via generate_signals_batch() (not resolve_positions)
        # - resolve_positions is called only in the warm-up block (oos_strat.resolve_positions)
        # So the first call to resolve_positions is always from the warm-up path.
        original_resolve_positions = MovingAverageCrossStrategy.resolve_positions
        call_count_inner = {"n": 0}

        def patched_resolve(self_inner, data, allow_long, allow_short):
            call_count_inner["n"] += 1
            real_pos = original_resolve_positions(self_inner, data, allow_long, allow_short)
            # Truncate on the first call (warm-up) to trigger the alignment assert
            if call_count_inner["n"] == 1:
                return real_pos.iloc[:-5]  # Wrong length — 5 bars short
            return real_pos

        monkeypatch.setattr(MovingAverageCrossStrategy, "resolve_positions", patched_resolve)

        layer = WalkForwardLayer()
        with pytest.raises(AssertionError):
            layer.execute(context=context, config=config)
