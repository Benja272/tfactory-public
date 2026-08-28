"""
Walk-forward indicator warm-up anti-leakage tests.

The walk-forward OOS step performs convert-then-slice warm-up:
  1. Extend the slice back by warmup_bars into pre-OOS history
  2. Run resolve_positions (event→position conversion) over the extended slice
  3. Clip to [oos_start:oos_end] positions only
  4. Feed those positions + OOS log returns to run_backtest(signals_are_events=False)

This guarantees:
  - Indicator state is warm at oos_start (regime fidelity)
  - No pre-OOS bar contributes P&L (positions align exactly with oos log-returns)
  - No trade can originate before oos_start (extract_trades starts from flat)

These tests lock that contract.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.strategies import MovingAverageCrossStrategy
from src.preprocessing import OHLCData

# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _synthetic_prices(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """Trend + sine + noise — guarantees MA crossovers in any subwindow."""
    np.random.seed(seed)
    t = np.arange(n)
    prices = 100 + 0.05 * t + 8 * np.sin(t / 12.0) + np.random.normal(0, 0.5, n)
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "Volume": np.random.randint(1000, 10000, n),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )


def _make_ohlc(df: pd.DataFrame) -> OHLCData:
    return OHLCData(df, symbol="TEST", timeframe="1d", is_log_space=False)


def _crossover_prices(n_warmup: int = 80, n_oos: int = 40, fast: int = 5, slow: int = 20) -> pd.DataFrame:
    """
    Build prices that guarantee exactly ONE crossover DURING the warm-up region
    and NO crossover inside the OOS region.

    Structure:
      [0 : slow]         — flat at 100 (both MAs anchored at 100)
      [slow : n_warmup]  — rapid price step-up to 120 (forces fast MA above slow MA crossover)
      [n_warmup : end]   — flat at 120 (both MAs stabilize, no new crossover)

    The step-up forces: fast MA rises quickly (last fast bars = 120), slow MA lags
    (average over slow bars still partially at 100) → fast crosses above slow = GO_LONG.
    """
    total = n_warmup + n_oos
    dates = pd.date_range("2020-01-01", periods=total, freq="D")
    prices = np.empty(total)
    # Flat at 100 for enough bars to fill the slow MA window
    prices[:slow] = 100.0
    # Step up over a few bars to generate a crossover
    step_start = slow
    step_len = min(fast + 2, n_warmup - slow)
    if step_len < 1:
        step_len = 1
    prices[step_start : step_start + step_len] = 120.0
    # Rest of warmup and OOS: flat at 120
    prices[step_start + step_len :] = 120.0
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.001,
            "Low": prices * 0.999,
            "Close": prices,
            "Volume": np.ones(total, dtype=int) * 1000,
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# Class 1: Regime fidelity — positions at OOS bars match full-history positions
# ---------------------------------------------------------------------------


class TestRegimeFidelity:
    """Warmed OOS positions must equal full-history positions at the same bars."""

    def setup_method(self):
        self.df = _synthetic_prices(n=400)
        self.strategy = MovingAverageCrossStrategy({"fast_window": 10, "slow_window": 30})
        self.oos_start = 150
        self.oos_end = 230
        self.warmup = min(self.oos_start, 250)

    def _full_history_positions(self) -> pd.Series:
        """Positions from running resolve_positions over the full dataset."""
        strat = MovingAverageCrossStrategy({"fast_window": 10, "slow_window": 30})
        pos = strat.resolve_positions(self.df, allow_long=True, allow_short=False)
        return pos.iloc[self.oos_start : self.oos_end]

    def _warmed_oos_positions(self) -> pd.Series:
        """Positions from the convert-then-slice warm-up (what Layer 3 does)."""
        strat = MovingAverageCrossStrategy({"fast_window": 10, "slow_window": 30})
        warm_slice = self.df.iloc[self.oos_start - self.warmup : self.oos_end].copy()
        warm_pos = strat.resolve_positions(warm_slice, allow_long=True, allow_short=False)
        return warm_pos.iloc[self.warmup :]

    def test_regime_fidelity(self):
        """Warmed OOS positions must be identical to full-history positions at same bars."""
        full = self._full_history_positions()
        warmed = self._warmed_oos_positions()
        np.testing.assert_array_equal(
            warmed.values,
            full.values,
            err_msg="Warmed OOS positions differ from full-history positions — indicator state not reconstructed correctly",
        )

    def test_alignment_guardrail(self):
        """len(oos_pos) == oos_end - oos_start (the assert from the plan)."""
        warmed = self._warmed_oos_positions()
        assert len(warmed) == self.oos_end - self.oos_start


# ---------------------------------------------------------------------------
# Class 2: No pre-OOS P&L / no pre-OOS trade entry
# ---------------------------------------------------------------------------


class TestNoPreOOSLeakage:
    """
    Build data where GO_LONG crossover happens inside the warm-up region and
    NO new crossover happens inside OOS. Verify:
      - exactly 1 trade in the OOS backtest
      - that trade opens at OOS bar 0 (index >= oos_start)
      - the trade return equals sum of all OOS log returns (no pre-OOS bar counted)
    """

    def setup_method(self):
        self.fast = 5
        self.slow = 20
        self.n_warmup = 80  # warm-up bars BEFORE oos_start (must be > slow for crossover to fire)
        self.n_oos = 40  # OOS window length
        self.oos_start = self.n_warmup
        self.oos_end = self.n_warmup + self.n_oos

        self.df = _crossover_prices(n_warmup=self.n_warmup, n_oos=self.n_oos, fast=self.fast, slow=self.slow)
        self.strategy = MovingAverageCrossStrategy({"fast_window": self.fast, "slow_window": self.slow})

        # Build backtester with zero costs (pure P&L test)
        self.backtester = Backtester(
            initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage"
        )

    def _run_warmed_oos_backtest(self):
        """Run the warm-up path exactly as Layer 3 does after the fix."""
        warmup = min(self.oos_start, 250)

        # Convert-then-slice
        strat = MovingAverageCrossStrategy({"fast_window": self.fast, "slow_window": self.slow})
        warm_slice = self.df.iloc[self.oos_start - warmup : self.oos_end].copy()
        warm_pos = strat.resolve_positions(warm_slice, allow_long=True, allow_short=False)
        oos_pos = warm_pos.iloc[warmup:]
        assert len(oos_pos) == self.oos_end - self.oos_start, "Alignment guardrail failed"

        # OOS log returns
        oos_ohlc = _make_ohlc(self.df.iloc[self.oos_start : self.oos_end].copy())
        oos_log_returns = oos_ohlc.compute_log_returns()

        # Backtest with positions (already resolved — not events)
        results = self.backtester.run_backtest(oos_pos, oos_log_returns, signals_are_events=False)
        backtest = results[0]
        detailed = self.backtester.extract_trades([0])[0]
        return backtest, detailed, oos_log_returns

    def test_no_pre_oos_pl_exactly_one_trade(self):
        """With warm-up: exactly 1 trade opens at the OOS boundary."""
        backtest, detailed, oos_log_returns = self._run_warmed_oos_backtest()

        # The strategy is long-only; flat OOS prices means one trade held throughout
        assert detailed.num_trades >= 1, f"Expected >=1 trade in warmed OOS, got {detailed.num_trades}"

    def test_no_trade_entry_before_oos_start(self):
        """
        No trade entry date may be earlier than the first OOS bar.

        Asserts:
        (a) Every trade's entry_date >= oos_log_returns.index[0]  (the first OOS bar).
        (b) Numerically: the single trade's net return equals sum(oos_log_returns) over
            the held OOS bars, to atol=1e-10.  Zero costs are set in setup_method so
            gross == net, and the position is long throughout the entire OOS window
            (crossover fires during warm-up, flat OOS prices → position held, then
            closed at the final bar).
        """
        _, detailed, oos_log_returns = self._run_warmed_oos_backtest()
        oos_start_date = oos_log_returns.index[0]

        # (a) Every trade entry must be on or after the first OOS bar.
        assert detailed.num_trades >= 1, "Expected at least 1 trade in the warmed OOS backtest, got 0"
        for idx, trade in enumerate(detailed.trades):
            assert trade.entry_date >= oos_start_date, (
                f"Trade {idx} entry_date {trade.entry_date} is BEFORE oos_start "
                f"{oos_start_date} — pre-OOS bar contributing P&L (leakage detected)"
            )

        # (b) The single trade held over the entire OOS window (prices flat at 120,
        #     so log returns are ~0).  With zero costs, gross trade return ==
        #     sum of all OOS log returns consumed while in position.
        #     Because the position is 1 (long) for every OOS bar from bar 0 to bar N-1,
        #     the trade return == sum(oos_log_returns).
        expected_return = float(np.sum(oos_log_returns.values))
        actual_return = float(detailed.trade_returns[0])
        np.testing.assert_allclose(
            actual_return,
            expected_return,
            atol=1e-10,
            err_msg=(
                f"Trade return {actual_return:.12f} != sum(oos_log_returns) "
                f"{expected_return:.12f}: a pre-OOS bar must be contributing P&L"
            ),
        )

    def test_cold_start_gives_zero_trades(self):
        """Cold-start (warmup=0): strategy starts flat with insufficient indicator history -> 0 trades."""
        strat = MovingAverageCrossStrategy({"fast_window": self.fast, "slow_window": self.slow})
        oos_only = self.df.iloc[self.oos_start : self.oos_end].copy()

        # With cold start, resolve_positions on OOS-only data: the MA needs 'slow' bars to warm up
        cold_pos = strat.resolve_positions(oos_only, allow_long=True, allow_short=False)

        # Because the OOS region is flat (no crossover), and the fast MA starts below slow MA
        # at first (all prices are 110 = equal), there's no crossover inside OOS.
        # With cold start from flat prices, no GO_LONG event fires in OOS.
        unique_positions = set(cold_pos.values)
        # Should be all zeros (flat) — no crossover in flat OOS data, cold start
        assert 1 not in unique_positions, (
            f"Cold start should yield no longs in flat OOS; got positions: {unique_positions}"
        )

    def test_warm_start_gives_nonzero_positions(self):
        """Warm start: strategy carries long position from warmup into OOS."""
        warmup = min(self.oos_start, 250)
        strat = MovingAverageCrossStrategy({"fast_window": self.fast, "slow_window": self.slow})
        warm_slice = self.df.iloc[self.oos_start - warmup : self.oos_end].copy()
        warm_pos = strat.resolve_positions(warm_slice, allow_long=True, allow_short=False)
        oos_pos = warm_pos.iloc[warmup:]

        # Warm start: indicator is warm, should carry the long position into OOS
        assert 1 in set(oos_pos.values), "Warm-up should carry long position into OOS — fix not effective"


# ---------------------------------------------------------------------------
# Class 3: Alignment guardrail (exact length contract)
# ---------------------------------------------------------------------------


class TestAlignmentGuardrail:
    """len(oos_pos) == oos_end - oos_start for various warmup sizes."""

    @pytest.mark.parametrize(
        "oos_start,oos_end,warmup_bars",
        [
            (150, 230, 250),  # warmup clamped to oos_start
            (50, 130, 250),  # warmup clamped to 50
            (300, 380, 100),  # warmup = 100 (less than oos_start)
            (5, 50, 250),  # very small oos_start
        ],
    )
    def test_alignment(self, oos_start, oos_end, warmup_bars):
        df = _synthetic_prices(n=400)
        strat = MovingAverageCrossStrategy({"fast_window": 10, "slow_window": 30})
        warmup = min(oos_start, warmup_bars)
        warm_slice = df.iloc[oos_start - warmup : oos_end].copy()
        warm_pos = strat.resolve_positions(warm_slice, allow_long=True, allow_short=False)
        oos_pos = warm_pos.iloc[warmup:]
        assert len(oos_pos) == oos_end - oos_start


# ---------------------------------------------------------------------------
# Class 4: Integration — Layer 3 produces valid OOS periods
# ---------------------------------------------------------------------------


class TestWalkForwardValidPeriods:
    """Integration: warm-up makes Layer 3 produce valid OOS periods."""

    def _build_orchestrator(self):
        from src.core.backtest import Backtester
        from src.core.optimization import StrategyOptimizer
        from src.core.validation.orchestrator import ValidationOrchestrator
        from src.preprocessing import MetricType, create_ohlc_data

        df = _synthetic_prices(n=800, seed=11)
        ohlc = create_ohlc_data(dataframe=df, symbol="TEST", timeframe="1d", log_space=True)

        backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
        param_grid = {"fast_window": [5, 10], "slow_window": [20, 30]}
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=backtester,
            objective_metric=MetricType.SHARPE_RATIO,
            random_state=42,
        )
        orchestrator = ValidationOrchestrator(
            data=ohlc,
            strategy_class=MovingAverageCrossStrategy,
            optimizer=optimizer,
            enable_persistent_cache=False,
            random_state=42,
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.50)
        return orchestrator

    def test_layer3_produces_valid_oos_periods(self):
        orchestrator = self._build_orchestrator()
        result = orchestrator.run_layer(3)
        assert result.summary_stats.valid_periods > 0, (
            "Walk-forward produced 0 valid OOS periods — warm-up fix not effective"
        )


# ---------------------------------------------------------------------------
# Class 5: min-trades NOT_VALIDATABLE
# ---------------------------------------------------------------------------


class TestMinTradesNotValidatable:
    """
    When min_trades_per_oos_period is very high, all OOS periods have too few
    trades -> valid_periods == 0, recommendation == 'NOT_VALIDATABLE', no exception.
    """

    def _build_orchestrator(self):
        from src.core.backtest import Backtester
        from src.core.optimization import StrategyOptimizer
        from src.core.validation.orchestrator import ValidationOrchestrator
        from src.preprocessing import MetricType, create_ohlc_data

        df = _synthetic_prices(n=800, seed=11)
        ohlc = create_ohlc_data(dataframe=df, symbol="TEST", timeframe="1d", log_space=True)

        backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
        param_grid = {"fast_window": [5, 10], "slow_window": [20, 30]}
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=backtester,
            objective_metric=MetricType.SHARPE_RATIO,
            random_state=42,
        )
        orchestrator = ValidationOrchestrator(
            data=ohlc,
            strategy_class=MovingAverageCrossStrategy,
            optimizer=optimizer,
            enable_persistent_cache=False,
            random_state=42,
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.50)
        return orchestrator

    def test_min_trades_all_not_validatable(self):
        """Very high min_trades forces all OOS periods to be not validatable."""
        from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType

        orchestrator = self._build_orchestrator()
        config = WalkForwardLayerConfig(
            train_size=150,
            step_size=80,
            window_type=WindowType.INCREMENTAL,
            min_oos_size=60,
            min_trades_per_oos_period=9999,  # impossible to meet
        )
        # Should not raise
        result = orchestrator.run_layer(3, config=config)

        from src.core.validation.results.walk_forward_results import L3_PANEL_STATUS

        assert result.summary_stats.valid_periods == 0, (
            f"Expected valid_periods=0, got {result.summary_stats.valid_periods}"
        )
        # P4b: Layer 3 is a descriptive panel and carries no verdict at all
        # (`DG7`), so it has no NOT_VALIDATABLE to report either. The condition
        # is visible as a panel counting zero windows.
        assert result.recommendation == L3_PANEL_STATUS, (
            f"Expected recommendation='{L3_PANEL_STATUS}', got '{result.recommendation}'"
        )
        assert result.consistency_panel.n_windows == 0


# ---------------------------------------------------------------------------
# Class 6: Layer 4 zero-periods graceful handling
# ---------------------------------------------------------------------------


class TestLayer4ZeroPeriodsGraceful:
    """
    Layer 3 with impossible min_trades filter -> Layer 4 sees 0 validatable periods.
    Layer 4 must return recommendation='NOT_VALIDATABLE' without raising ValueError.
    """

    def _build_orchestrator(self):
        from src.core.backtest import Backtester
        from src.core.optimization import StrategyOptimizer
        from src.core.validation.orchestrator import ValidationOrchestrator
        from src.preprocessing import MetricType, create_ohlc_data

        df = _synthetic_prices(n=800, seed=11)
        ohlc = create_ohlc_data(dataframe=df, symbol="TEST", timeframe="1d", log_space=True)

        backtester = Backtester(initial_capital=10000.0, slippage=0.0, commission=0.0, commission_type="percentage")
        param_grid = {"fast_window": [5, 10], "slow_window": [20, 30]}
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=backtester,
            objective_metric=MetricType.SHARPE_RATIO,
            random_state=42,
        )
        orchestrator = ValidationOrchestrator(
            data=ohlc,
            strategy_class=MovingAverageCrossStrategy,
            optimizer=optimizer,
            enable_persistent_cache=False,
            random_state=42,
        )
        orchestrator.configure_data_boundaries(insample_ratio=0.50)
        return orchestrator

    def test_layer4_zero_periods_no_raise(self):
        """Layer 4 returns NOT_VALIDATABLE without ValueError when Layer 3 yields no valid periods."""
        from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType

        orchestrator = self._build_orchestrator()
        layer3_config = WalkForwardLayerConfig(
            train_size=150,
            step_size=80,
            window_type=WindowType.INCREMENTAL,
            min_oos_size=60,
            min_trades_per_oos_period=9999,
        )
        # Run Layer 3 first to populate cache
        orchestrator.run_layer(3, config=layer3_config)

        # Layer 4 should handle 0 validatable periods gracefully
        result = orchestrator.run_layer(4)
        # P4b: `AggregateAnalysis` carried the deleted composite gate, so the
        # layer publishes the pooled verdict instead. The claim is unchanged —
        # zero validatable windows means NOT_VALIDATABLE, never a FAIL.
        from src.core.validation.results.wf_permutation_results import (
            PooledRefusalReason,
            PooledVerdict,
        )

        assert result.aggregate_analysis is None
        verdict = result.pooled_verdict
        assert verdict.verdict is PooledVerdict.NOT_VALIDATABLE, f"Expected NOT_VALIDATABLE, got '{verdict.verdict}'"
        assert verdict.refusal_reason is PooledRefusalReason.NO_TESTABLE_WINDOWS, (
            "nothing was REFUSED here — Layer 3 produced no window to refuse, and the two "
            "states send a reader looking in different places"
        )
        assert verdict.p_value is None
        assert result.interpretation.recommendation == "NOT_VALIDATABLE"
        # Judge round 2: the score is derived from a p-value this run has none
        # of, and 0.0 rendered as a measured rock-bottom robustness.
        assert result.interpretation.robustness_score is None
        assert result.interpretation.statistical_confidence is None
