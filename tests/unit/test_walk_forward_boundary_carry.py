"""Judgment-Day CRITICAL regression: Contract-A boundary carry at the warm-up/OOS seam.

Judge B's finding 2: the existing `test_walk_forward_warmup.py` is STRUCTURALLY BLIND
to this defect — its `TestNoPreOOSLeakage` class hand-replicates the OOS step's
(pre-fix) construction directly in the test body, rather than exercising the real
`WalkForwardLayer.execute()` path, so a regression in the production code was
invisible to it.

Bug (confirmed by direct code trace): `walk_forward_layer.py`'s `oos_pos =
warm_pos.iloc[warmup:]` clip, composed with `backtest.py`'s D1 shift (row 0 of any
input array is forced flat), discards the position DECIDED at the last warm-up bar
(oos_start-1) — exactly the position Contract A says executes starting bar oos_start.
Consequences whenever a position is held at the end of warm-up:
  (a) bar oos_start's P&L is silently dropped (or, pre-recovery, the bar is missing
      from the series entirely — compute_log_returns() also drops the OOS slice's
      own first bar);
  (b) the entry transition shows up ONE BAR LATE (at oos_start+1), charging a
      transition cost there as if a real position change happened — even when the
      decided position does not change between the last warm-up bar and the first
      OOS bar.

Fix (P4a mechanic, in `walk_forward_layer.py`): extend the scored window back by
exactly one decided-position bar (oos_start-1), run the backtest over
[oos_start-1, oos_end), then drop that one leading (always-flat, unscored) bar from
everything cached — so bar oos_start now correctly carries the Contract-A position
decided at oos_start-1, and no spurious cost appears at oos_start+1.

This test exercises the REAL `WalkForwardLayer.execute()` path end to end (not a
hand-replica), with a deterministic date-indexed strategy so every number below is
hand-computed ground truth, NONZERO OOS log returns, and NONZERO slippage+commission.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.optimization import StrategyOptimizer
from src.core.strategies import Strategy
from src.core.validation.base.config_classes import WalkForwardLayerConfig, WindowType
from src.core.validation.base.execution_context import LayerExecutionContext
from src.core.validation.layers.walk_forward_layer import WalkForwardLayer
from src.preprocessing import MetricType, OHLCData

# ---------------------------------------------------------------------------
# Deterministic test-only strategy: dense position looked up by DATE, so the
# decided-position sequence is fully controlled regardless of which slice
# (warm-up window, training window, extended OOS window) is fed in.
# ---------------------------------------------------------------------------


class DateIndexedPositionStrategy(Strategy):
    """SIGNALS_ARE_EVENTS=False: generate_holding_signals/generate_signals both
    return the SAME precomputed dense position, reindexed to whatever slice is
    given, independent of any lookback — so widening the input window can never
    change an already-decided bar's position (causality check passes trivially)."""

    SIGNALS_ARE_EVENTS = False
    ALLOW_LONG = True
    ALLOW_SHORT = False

    def _validate_parameters(self) -> None:
        if "position_lookup" not in self.parameters:
            raise ValueError("position_lookup parameter is required")

    def _positions_for(self, data) -> pd.Series:
        idx = data.data.index if hasattr(data, "data") else data.index
        lookup: pd.Series = self.parameters["position_lookup"]
        return lookup.reindex(idx, fill_value=0).astype(int)

    def generate_signals(self, data) -> pd.Series:
        return self._positions_for(data)

    def generate_holding_signals(self, data) -> pd.DataFrame:
        return self._positions_for(data).to_frame(name="position")


# ---------------------------------------------------------------------------
# Ground-truth setup
#
# n_data=100, train_size=50, step_size=30, min_oos_size=30 -> exactly ONE
# walk-forward period: oos_start=50, oos_end=80 (oos_size=30).
# warmup_bars=10 -> warmup=min(50,10)=10; oos_start-warmup-1=39 >= 0, so the
# boundary-carry fix applies (carry_boundary=True).
#
# Decided position by absolute bar index (looked up by date):
#   [0,10)  = 0   (flat)
#   [10,20) = 1   (long — training trade #1)
#   [20,30) = -1  (GO_SHORT event with allow_short=False closes a long to flat;
#                  kept OUTSIDE the boundary-carry window [39,80) entirely, so it
#                  never affects the OOS-step ground truth below — its only job is
#                  to give the optimizer >=2 in-sample trades)
#   [30,100)= 1   (long, CONTINUOUSLY held straight through training's tail, all
#                  of warm-up, and the entire OOS window — the exact "position
#                  held at end of warm-up, unchanged into OOS" scenario)
#
# Prices are constructed directly in LOG SPACE with a CONSTANT log return
# r=0.01 per bar (Close[i] = log(100) + r*i), so compute_log_returns() gives
# EXACTLY r for every bar with a predecessor — no floating-point round-trip.
#
# Backtester: slippage=0.002, commission=0.001 (commission_type=percentage)
# -> cost_per_transition = s + c = 0.003 (both NONZERO, as required).
#
# Hand-computed ground truth for the OOS step (bars 50..79, oos_size=30):
#   Extended decided positions [49..79] (M=31) are ALL 1 (constant, from the
#   [30,100)=1 segment). D1 shift -> held = [0(forced,bar49), 1(bar50..79)].
#   Exactly ONE transition, at bar 50 (index 1): cost = 1*(s+c) = 0.003.
#   No transition anywhere else (position constant at 1 from bar50 onward).
#   net_bar_returns (extended) = [0, r-cost, r, r, ..., r] (31 entries).
#   After dropping the leading (unscored) boundary bar -> bar_returns (30
#   entries, bars 50..79):
#     bar_returns[0]  (bar 50, oos_start)   = r - cost = 0.01 - 0.003 = 0.007
#     bar_returns[1]  (bar 51, oos_start+1) = r         = 0.01   <- OLD bug's
#                                                                    spurious-cost
#                                                                    location; must
#                                                                    be clean
#     bar_returns[2:] (bars 52..79)         = r         = 0.01  each
#   Single trade: entry_date = bar 50 (oos_start), still open at the last bar
#   (bar 79) -> exit_date = bar 79 (oos_end-1).
# ---------------------------------------------------------------------------

_N_DATA = 100
_TRAIN_SIZE = 50
_STEP_SIZE = 30
_MIN_OOS_SIZE = 30
_WARMUP_BARS = 10
_OOS_START = 50
_OOS_END = 80
_R = 0.01  # constant per-bar log return
_SLIPPAGE = 0.002
_COMMISSION = 0.001
_COST_PER_TRANSITION = _SLIPPAGE + _COMMISSION


def _build_position_lookup(dates: pd.DatetimeIndex) -> pd.Series:
    values = np.zeros(_N_DATA, dtype=int)
    values[10:20] = 1
    values[20:30] = -1
    values[30:100] = 1
    return pd.Series(values, index=dates)


def _build_ohlc_data() -> OHLCData:
    dates = pd.date_range("2020-01-01", periods=_N_DATA, freq="D")
    close_log = np.log(100.0) + _R * np.arange(_N_DATA)
    df = pd.DataFrame(
        {
            "Open": close_log,
            "High": close_log + 0.001,
            "Low": close_log - 0.001,
            "Close": close_log,
            "Volume": np.full(_N_DATA, 1000),
        },
        index=dates,
    )
    return OHLCData(df, symbol="BOUNDARY_CARRY_TEST", timeframe="1d", is_log_space=True)


def _run_walk_forward():
    ohlc = _build_ohlc_data()
    position_lookup = _build_position_lookup(ohlc.data.index)

    backtester_is = Backtester(
        initial_capital=10_000.0, slippage=_SLIPPAGE, commission=_COMMISSION, commission_type="percentage"
    )
    backtester_oos = Backtester(
        initial_capital=10_000.0, slippage=_SLIPPAGE, commission=_COMMISSION, commission_type="percentage"
    )

    optimizer = StrategyOptimizer(
        strategy_class=DateIndexedPositionStrategy,
        param_grid={"position_lookup": [position_lookup]},
        backtester=backtester_is,
        objective_metric=MetricType.TOTAL_RETURN,
        random_state=42,
    )

    context = LayerExecutionContext(
        data=ohlc,
        strategy_class=DateIndexedPositionStrategy,
        optimizer=optimizer,
        backtester_insample=backtester_is,
        backtester_oos=backtester_oos,
        strategy_name="DateIndexedPositionStrategy",
        enable_logging=False,
    )
    context.data_boundaries = {
        "total_rows": _N_DATA,
        "insample_start": 0,
        "insample_end": 0,
        "oos_start": 0,
        "oos_end": _N_DATA,
    }

    config = WalkForwardLayerConfig(
        train_size=_TRAIN_SIZE,
        step_size=_STEP_SIZE,
        min_oos_size=_MIN_OOS_SIZE,
        window_type=WindowType.INCREMENTAL,
        warmup_bars=_WARMUP_BARS,
        min_trades_per_oos_period=1,
        cache_oos_bar_returns=True,
        enable_cache=False,
    )

    layer = WalkForwardLayer()
    result = layer.execute(context=context, config=config)
    memory_cache = context.get_memory_cache()
    return result, memory_cache, context, ohlc


class TestBoundaryCarryGroundTruth:
    """Hand-computed Contract-A ground truth for the warm-up->OOS boundary."""

    @pytest.fixture(scope="class")
    def artifacts(self):
        return _run_walk_forward()

    def test_setup_invariant_exactly_one_period(self, artifacts):
        """Guardrail on the test's own arithmetic: exactly 1 walk-forward period,
        with the exact oos_start/oos_end/warmup this test's ground truth assumes."""
        result, _, _, _ = artifacts
        assert len(result.oos_results) == 1, (
            f"Expected exactly 1 OOS period, got {len(result.oos_results)} — "
            "test setup invariant broken, ground truth below is no longer valid"
        )
        period = result.oos_results[0]
        assert (period.oos_start, period.oos_end) == (_OOS_START, _OOS_END), (
            f"Expected oos_start/oos_end=({_OOS_START},{_OOS_END}), got ({period.oos_start},{period.oos_end})"
        )
        assert period.validatable, "Period must be validatable (>=1 trade) for this test to be meaningful"

    def test_a_bar_oos_start_return_is_credited_with_carried_position(self, artifacts):
        """(a) bar oos_start's return IS credited with the carried position."""
        _, memory_cache, _, _ = artifacts
        bar_returns = memory_cache["_oos_bar_returns_cache"][0]
        assert len(bar_returns) == _OOS_END - _OOS_START, (
            f"Expected {_OOS_END - _OOS_START} bars (boundary-carry recovers bar oos_start), got {len(bar_returns)}"
        )
        expected_first = _R - _COST_PER_TRANSITION
        assert bar_returns[0] == pytest.approx(expected_first, abs=1e-12), (
            f"bar_returns[0] (bar oos_start={_OOS_START}) = {bar_returns[0]:.6f}, "
            f"expected {expected_first:.6f} (r - cost_per_transition): the carried "
            "position from warm-up must be credited with this bar's real return, not zero"
        )

    def test_b_no_spurious_transition_cost_at_old_bug_location(self, artifacts):
        """(b) NO transition cost is charged at the window boundary (bar oos_start+1,
        the OLD bug's off-by-one location) when the decided position doesn't change
        between the last warm-up bar and the first OOS bar."""
        _, memory_cache, _, _ = artifacts
        bar_returns = memory_cache["_oos_bar_returns_cache"][0]
        # bar_returns[1] == bar oos_start+1 (absolute bar 51) — the OLD bug charged
        # a spurious transition cost here. It must equal the raw return r exactly,
        # with NO cost deduction.
        assert bar_returns[1] == pytest.approx(_R, abs=1e-12), (
            f"bar_returns[1] (bar oos_start+1={_OOS_START + 1}) = {bar_returns[1]:.6f}, "
            f"expected {_R:.6f} (raw return, no cost) — a spurious transition cost is "
            "being charged at the OLD bug's off-by-one location"
        )
        # Every remaining bar (position constant at 1) must also be cost-free.
        np.testing.assert_allclose(
            bar_returns[1:],
            _R,
            atol=1e-12,
            err_msg="Bars after the boundary carry-in must all equal the raw return r "
            "(position never changes again in this window) — no additional spurious costs",
        )

    def test_c_trade_entry_date_reflects_true_warmup_entry(self, artifacts):
        """(c) trade entry_date reflects the TRUE (warm-up) entry (bar oos_start),
        not one bar late (bar oos_start+1, the OLD bug's location)."""
        _, _, context, ohlc = artifacts
        detailed = context.backtester_oos.extract_trades([0])[0]
        assert detailed.num_trades == 1, f"Expected exactly 1 trade, got {detailed.num_trades}"
        trade = detailed.trades[0]
        expected_entry = ohlc.data.index[_OOS_START]
        expected_exit = ohlc.data.index[_OOS_END - 1]
        assert trade.entry_date == expected_entry, (
            f"Trade entry_date={trade.entry_date} != expected {expected_entry} "
            f"(bar oos_start={_OOS_START}) — entry is one bar late (OLD bug) or otherwise misplaced"
        )
        assert trade.exit_date == expected_exit, (
            f"Trade exit_date={trade.exit_date} != expected {expected_exit} "
            f"(bar oos_end-1={_OOS_END - 1}, position open at end of window)"
        )

    def test_total_return_matches_hand_computed_sum(self, artifacts):
        """Sanity cross-check: total_return over the scored window equals the
        hand-computed sum (29 bars at r=0.01 plus 1 bar at r-cost)."""
        _, memory_cache, _, _ = artifacts
        bar_returns = memory_cache["_oos_bar_returns_cache"][0]
        expected_total = (_OOS_END - _OOS_START - 1) * _R + (_R - _COST_PER_TRANSITION)
        assert float(np.sum(bar_returns)) == pytest.approx(expected_total, abs=1e-10)
