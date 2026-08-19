"""
Unit tests for block-bootstrap consistency test on OOS bar-by-bar log returns (B2_CAPA3_BOOTSTRAP).

Design requirements:
  - After WalkForwardLayer runs with enable_bootstrap_test=True and >= 20 OOS bars,
    WalkForwardResults.statistical_tests.bootstrap_test is a BootstrapConsistencyResult.
  - bootstrap_test.p_value in [0,1], ci_lower <= ci_upper.
  - bootstrap_test.method_used == 'block' (mandatory per design decision).
  - Results reproduce given the same bootstrap_seed.
  - The existing ttest_1samp consistency_test remains populated and unchanged.
  - With enable_bootstrap_test=False, bootstrap_test is None and no engine call occurs.
  - OOS bar series < 20 bars => bootstrap skipped with a warning, no crash.
  - The series is bar-by-bar (length == sum of oos_size-1 per period), NOT period means.
  - PASS/FAIL gate (recommendation) is driven by the t-test, independent of bootstrap.

Strict TDD: tests written before implementation. They should FAIL until the implementation
is added to walk_forward_layer.py.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from src.core.result_types.tester_results import BootstrapConsistencyResult

# ---------------------------------------------------------------------------
# Shared synthetic-data helpers
# ---------------------------------------------------------------------------


def _make_ohlc_data(n: int = 600, seed: int = 0):
    """Create a deterministic OHLCData with price-space data (enough for multiple WF periods)."""
    from src.preprocessing import create_ohlc_data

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


def _run_walk_forward(
    n_data: int = 600,
    seed: int = 0,
    enable_bootstrap_test: bool = True,
    bootstrap_seed: int = 42,
    train_size: int = 80,
    step_size: int = 50,
    min_oos_size: int = 40,
):
    """
    Execute WalkForwardLayer and return (result, memory_cache).

    Uses MovingAverageCrossStrategy with fast=3/slow=10 — generates enough crossovers
    on random-walk data to produce multiple trades per OOS period.
    """
    from src.core.backtest import Backtester
    from src.core.optimization import StrategyOptimizer
    from src.core.strategies import MovingAverageCrossStrategy
    from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
    from src.core.validation.base.execution_context import LayerExecutionContext
    from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
    from src.preprocessing import MetricType

    ohlc = _make_ohlc_data(n=n_data, seed=seed)

    param_grid = {"fast_window": [3], "slow_window": [10]}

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
        train_size=train_size,
        step_size=step_size,
        min_oos_size=min_oos_size,
        window_type=WindowType.INCREMENTAL,
        warmup_bars=10,
        min_trades_per_oos_period=1,
        cache_oos_bar_returns=True,
        enable_cache=False,
        enable_bootstrap_test=enable_bootstrap_test,
        n_bootstrap=200,  # small for speed; real code uses 5000
        bootstrap_seed=bootstrap_seed,
        bootstrap_ci_method="percentile",
    )

    layer = WalkForwardLayer()
    result = layer.execute(context=context, config=config)
    memory_cache = context.get_memory_cache()
    return result, memory_cache


# ---------------------------------------------------------------------------
# Shared fixture: one run to share across multiple tests (class-scoped)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wf_bootstrap_enabled():
    """Run with bootstrap enabled once; share across tests in this module."""
    return _run_walk_forward(enable_bootstrap_test=True, bootstrap_seed=42)


# ---------------------------------------------------------------------------
# Test 1: bootstrap_test is populated when enabled
# ---------------------------------------------------------------------------


class TestBootstrapTestPopulated:
    """bootstrap_test must be a BootstrapConsistencyResult when enable_bootstrap_test=True."""

    def test_bootstrap_test_populated_when_enabled(self, wf_bootstrap_enabled):
        result, _ = wf_bootstrap_enabled
        bt = result.statistical_tests.bootstrap_test
        assert bt is not None, (
            "statistical_tests.bootstrap_test must not be None when enable_bootstrap_test=True "
            "and there are >= 20 OOS bars"
        )
        assert isinstance(bt, BootstrapConsistencyResult), (
            f"bootstrap_test must be BootstrapConsistencyResult, got {type(bt)}"
        )


# ---------------------------------------------------------------------------
# Test 2: p_value in [0,1] and ci_lower <= ci_upper
# ---------------------------------------------------------------------------


class TestBootstrapRanges:
    """Statistical invariants on bootstrap_test fields."""

    def test_bootstrap_pvalue_and_ci_valid_ranges(self, wf_bootstrap_enabled):
        result, _ = wf_bootstrap_enabled
        bt = result.statistical_tests.bootstrap_test
        assert bt is not None, "bootstrap_test is None — test 1 must pass first"

        assert 0.0 <= bt.p_value <= 1.0, f"p_value must be in [0,1], got {bt.p_value}"
        assert bt.ci_lower <= bt.ci_upper, f"ci_lower ({bt.ci_lower}) must be <= ci_upper ({bt.ci_upper})"


# ---------------------------------------------------------------------------
# Test 3: method_used == 'block'
# ---------------------------------------------------------------------------


class TestBootstrapMethodIsBlock:
    """method_used must be 'block' (design mandates block to preserve autocorrelation)."""

    def test_bootstrap_method_is_block(self, wf_bootstrap_enabled):
        result, _ = wf_bootstrap_enabled
        bt = result.statistical_tests.bootstrap_test
        assert bt is not None, "bootstrap_test is None — test 1 must pass first"

        assert bt.method_used == "block", (
            f"method_used must be 'block', got '{bt.method_used}'. "
            "The design mandates block bootstrap to preserve serial autocorrelation."
        )


# ---------------------------------------------------------------------------
# Test 4: Reproducibility with seed
# ---------------------------------------------------------------------------


class TestBootstrapReproducibility:
    """Two runs with the same seed must yield identical bootstrap_test results."""

    def test_bootstrap_reproducible_with_seed(self):
        result_a, _ = _run_walk_forward(enable_bootstrap_test=True, bootstrap_seed=99)
        result_b, _ = _run_walk_forward(enable_bootstrap_test=True, bootstrap_seed=99)

        bt_a = result_a.statistical_tests.bootstrap_test
        bt_b = result_b.statistical_tests.bootstrap_test

        assert bt_a is not None and bt_b is not None, (
            "Both runs must produce a bootstrap_test when enable_bootstrap_test=True"
        )
        assert bt_a.p_value == pytest.approx(bt_b.p_value, abs=1e-10), (
            f"p_value not reproducible: {bt_a.p_value} vs {bt_b.p_value}"
        )
        assert bt_a.ci_lower == pytest.approx(bt_b.ci_lower, abs=1e-10), (
            f"ci_lower not reproducible: {bt_a.ci_lower} vs {bt_b.ci_lower}"
        )
        assert bt_a.ci_upper == pytest.approx(bt_b.ci_upper, abs=1e-10), (
            f"ci_upper not reproducible: {bt_a.ci_upper} vs {bt_b.ci_upper}"
        )


# ---------------------------------------------------------------------------
# Test 5: t-test consistency_test still present when bootstrap is enabled
# ---------------------------------------------------------------------------


class TestTtestConsistencyStillPresent:
    """The existing ttest_1samp consistency_test must remain when bootstrap is enabled."""

    def test_ttest_consistency_test_still_present(self, wf_bootstrap_enabled):
        result, _ = wf_bootstrap_enabled
        ct = result.statistical_tests.consistency_test

        # consistency_test may be None only if there were <= 1 valid periods.
        # With n_data=600, we expect multiple periods, so it should be populated.
        oos_performances = [r.oos_performance for r in result.oos_results]
        valid_performances = [x for x in oos_performances if np.isfinite(x)]

        if len(valid_performances) > 1:
            assert ct is not None, (
                "consistency_test (t-test) must be present when there are > 1 valid OOS periods, "
                "even when enable_bootstrap_test=True"
            )
            # Sanity checks on the t-test itself
            assert ct.p_value is not None
            assert 0.0 <= ct.p_value <= 1.0


# ---------------------------------------------------------------------------
# Test 6: bootstrap disabled via config
# ---------------------------------------------------------------------------


class TestBootstrapDisabledViaConfig:
    """With enable_bootstrap_test=False, bootstrap_test must be None."""

    def test_bootstrap_disabled_via_config(self):
        result, _ = _run_walk_forward(enable_bootstrap_test=False)
        bt = result.statistical_tests.bootstrap_test
        assert bt is None, f"bootstrap_test must be None when enable_bootstrap_test=False, got {type(bt)}"


# ---------------------------------------------------------------------------
# Test 7: bootstrap skipped below min bars (< 20)
# ---------------------------------------------------------------------------


class TestBootstrapSkippedBelowMinBars:
    """
    When OOS bar series has < 20 bars, bootstrap must be skipped (bootstrap_test=None),
    a warning must be emitted, and no exception must be raised.

    Data analysis: n_data=150, oos_start=75 (50% split), train_size=60, step_size=5,
    warmup_bars=10 (config default in _run_walk_forward).
    WF loop: n_data_oos=75, starts at current_pos=60, advances by 5.
      Period 1: oos=[60:65]; Period 2: oos=[65:70]; Period 3: oos=[70:75] -> oos_size=5 each.
    Each period's warmup = min(oos_start, 10) = 10, and oos_start-warmup-1 >= 0 for all
    three (49, 54, 59) — the Contract-A boundary-carry fix (judgment-day CRITICAL fix)
    applies to every period, recovering the previously-dropped bar oos_start return, so
    each period contributes oos_size (5) bars, not oos_size-1 (4): 3 * 5 = 15 bars < 20.
    This is deterministic from the config — no runtime branching needed.
    """

    # Params used to derive expected_bars (must stay in sync with _run_walk_forward call below).
    _N_DATA = 150
    _TRAIN_SIZE = 60
    _STEP_SIZE = 5
    _MIN_OOS_SIZE = 3
    # n_data_oos = N_DATA // 2 = 75; periods = floor((75 - 60) / 5) = 3; bars = 3 * 5 = 15
    # (boundary-carry applies to every period here, so oos_size per period, not oos_size-1)
    _EXPECTED_BARS = 15

    def test_bootstrap_skipped_below_min_bars(self):
        assert self._EXPECTED_BARS < 20, (
            f"Test setup invariant: expected_bars={self._EXPECTED_BARS} must be < 20. "
            "Update _EXPECTED_BARS if params change."
        )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            result, _ = _run_walk_forward(
                n_data=self._N_DATA,
                train_size=self._TRAIN_SIZE,
                step_size=self._STEP_SIZE,
                min_oos_size=self._MIN_OOS_SIZE,
                enable_bootstrap_test=True,
                bootstrap_seed=42,
            )

        bt = result.statistical_tests.bootstrap_test
        oos_bar_pooled = result.oos_bar_returns_pooled

        # Unconditional: we know the pooled bar count from the params above.
        actual_bars = len(oos_bar_pooled) if oos_bar_pooled is not None else 0
        assert actual_bars == self._EXPECTED_BARS, (
            f"Pooled OOS bar series has {actual_bars} bars, expected {self._EXPECTED_BARS}. "
            "The WF config parameters must be kept in sync with _EXPECTED_BARS."
        )
        assert actual_bars < 20, f"Test setup invariant broken: {actual_bars} bars must be < 20."
        assert bt is None, (
            f"bootstrap_test must be None when OOS bar series has {actual_bars} < 20 bars, got {type(bt)}"
        )

        # A warning must have been emitted about insufficient bars
        warning_messages = [str(w.message) for w in caught_warnings]
        assert any("bootstrap" in m.lower() or "bar" in m.lower() for m in warning_messages), (
            f"Expected a warning about insufficient OOS bars, got: {warning_messages}"
        )


# ---------------------------------------------------------------------------
# Test 8: series is bar-by-bar (length == sum of oos_size-1 per period)
# ---------------------------------------------------------------------------


class TestSeriesIsBarByBar:
    """
    The series passed to bootstrap must equal total OOS bars across periods
    (oos_size per period when the Contract-A boundary-carry fix applies — recovering
    the bar oos_start return that compute_log_returns() used to drop — else oos_size-1
    when there isn't a full extra bar of warm-up history), NOT the number of WF periods (K).
    """

    _WARMUP_BARS = 10  # matches WalkForwardLayerConfig(warmup_bars=10) in _run_walk_forward

    def test_series_is_bar_by_bar_not_period_means(self, wf_bootstrap_enabled):
        result, memory_cache = wf_bootstrap_enabled

        bt = result.statistical_tests.bootstrap_test
        if bt is None:
            pytest.skip("bootstrap_test is None — not enough bars or disabled")

        # Total bar count = sum, per period, of oos_size (boundary-carry applies) or
        # oos_size - 1 (it doesn't — insufficient warm-up history for that period).
        expected_total_bars = 0
        for p in result.oos_results:
            warmup = min(p.oos_start, self._WARMUP_BARS)
            carry_boundary = warmup >= 1 and (p.oos_start - warmup - 1) >= 0
            expected_total_bars += p.oos_size if carry_boundary else p.oos_size - 1
        n_periods = len(result.oos_results)

        # bootstrap_test.n_bars must equal total bar count, NOT n_periods
        assert bt.n_bars == expected_total_bars, (
            f"n_bars ({bt.n_bars}) must equal total OOS bars across all periods "
            f"({expected_total_bars}), not n_periods ({n_periods}). "
            "The series must be bar-by-bar, not period means."
        )
        # Sanity: n_bars >> n_periods (since each period has multiple bars)
        assert bt.n_bars > n_periods, (
            f"n_bars ({bt.n_bars}) must be greater than n_periods ({n_periods}): "
            "bar-by-bar series has many more data points than the period count."
        )


# ---------------------------------------------------------------------------
# Test 9: PASS/FAIL gate unchanged — driven by t-test, not bootstrap
# ---------------------------------------------------------------------------


class TestPassFailGateUnchanged:
    """recommendation must be driven by consistency_test (t-test), not bootstrap_test."""

    def test_pass_fail_gate_unchanged(self, wf_bootstrap_enabled):
        result, _ = wf_bootstrap_enabled

        ct = result.statistical_tests.consistency_test
        bt = result.statistical_tests.bootstrap_test

        oos_performances = [r.oos_performance for r in result.oos_results]
        valid_performances = [x for x in oos_performances if np.isfinite(x)]

        if not valid_performances:
            assert result.recommendation == "NOT_VALIDATABLE"
            return

        if ct is None:
            # Only 1 valid period — recommendation must still be PASS or FAIL (not crash)
            assert result.recommendation in ("PASS", "FAIL", "NOT_VALIDATABLE")
            return

        # The recommendation must match the t-test outcome, regardless of bootstrap
        t_test_says_pass = ct.is_significant
        expected_rec = "PASS" if t_test_says_pass else "FAIL"

        assert result.recommendation == expected_rec, (
            f"recommendation '{result.recommendation}' must match t-test outcome "
            f"(is_significant={t_test_says_pass} => expected '{expected_rec}'). "
            "The PASS/FAIL gate must be driven by the t-test, not bootstrap_test."
        )

        # Additional check: bootstrap significance should NOT flip the recommendation
        if bt is not None:
            # Regardless of bootstrap, recommendation is still ttest-driven
            assert result.recommendation == expected_rec, (
                "bootstrap_test.is_significant must not change the recommendation"
            )
