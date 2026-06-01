"""
Transition-Cost Tests for the Matrix Backtester

Verifies that transaction costs (slippage + commission) are charged ONCE per
position-change event (entry, exit, reversal) — NOT on every held bar.

The key invariant:
  total_slippage_costs == n_transitions * slippage

where a "transition" is any bar where the position value differs from the
previous bar (treating an implicit pre-data position of 0).

All arithmetic is verified to 1e-12 precision.
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

SLIPPAGE = 0.001
COMMISSION = 0.001  # percentage type → cost_pct == COMMISSION


def _make_backtester() -> Backtester:
    return Backtester(
        initial_capital=10000.0,
        slippage=SLIPPAGE,
        commission=COMMISSION,
        commission_type="percentage",
    )


def _make_signals(positions: list, n_bars: int = None) -> tuple[pd.DataFrame, pd.Series]:
    """Build a signals DataFrame and flat log-returns series from a positions list.

    Log returns are all zero so that P&L is zero and total_costs equals the
    negative of total_return (pure cost isolation).
    """
    n = len(positions) if n_bars is None else n_bars
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    signals_df = pd.DataFrame({"strategy_0": positions}, index=dates)
    log_returns = pd.Series(np.zeros(n), index=dates)
    return signals_df, log_returns


# ---------------------------------------------------------------------------
# Helper: count transitions from a positions list
# ---------------------------------------------------------------------------


def _count_transitions(positions: list) -> int:
    """Count bars where position[i] != position[i-1], with position[-1] == 0."""
    prev = [0] + list(positions[:-1])
    return sum(1 for p, c in zip(prev, positions) if p != c)


# ---------------------------------------------------------------------------
# Tests: explicit held positions (signals_are_events=False)
# ---------------------------------------------------------------------------


class TestTransitionCostHeldPositions:
    """Costs on pre-formed position arrays (signals_are_events=False)."""

    def setup_method(self):
        self.bt = _make_backtester()
        self.cost_per_transition = SLIPPAGE + COMMISSION  # 0.002

    # --- 1. Single continuous long: [1,1,1,1] ---

    def test_continuous_long_single_entry_cost(self):
        """[1,1,1,1] has ONE transition (bar-0 enter): slippage charged exactly once.

        The primary invariant is: total_slippage_costs == n_transitions * SLIPPAGE.
        The cost actually deducted from returns per transition is (slippage + commission_pct),
        tracked in total_commission_costs. total_slippage_costs is the slippage-only portion
        and is counted separately as a reporting field.
        """
        signals, log_returns = _make_signals([1, 1, 1, 1])
        [result] = self.bt.run_backtest(signals, log_returns, signals_are_events=False)

        n_transitions = _count_transitions([1, 1, 1, 1])  # 1
        expected_slippage = n_transitions * SLIPPAGE  # 0.001

        # Primary invariant: slippage charged once (one entry transition, open at end)
        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="Held [1,1,1,1]: slippage should be charged once (entry only)",
        )

    # --- 2. Long-then-reverse-short: [1,1,-1,-1] ---

    def test_long_then_reverse_two_transitions(self):
        """[1,1,-1,-1] → 2 transition events (enter long bar-0, reverse-to-short bar-2).

        Slippage reporting counts *events* (2), not legs (3).
        Commission magnitude: enter 1× + reversal 2× = 3× total deducted.
        """
        signals, log_returns = _make_signals([1, 1, -1, -1])
        [result] = self.bt.run_backtest(signals, log_returns, signals_are_events=False)

        n_transitions = _count_transitions([1, 1, -1, -1])  # 2 events
        expected_slippage = n_transitions * SLIPPAGE  # 0.002 — event count only

        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="[1,1,-1,-1]: slippage reports 2 transition events (entry + reversal)",
        )

        # Commission deducted: 3 legs × (slippage + commission) = 3 × 0.002 = 0.006
        # (enter long = 1 leg, reverse +1→-1 = 2 legs)
        expected_commission = 3 * (SLIPPAGE + COMMISSION)
        np.testing.assert_allclose(
            result.total_commission_costs,
            expected_commission,
            atol=1e-12,
            err_msg="[1,1,-1,-1]: commission must charge 3 legs (1 entry + 2 reversal)",
        )

    def test_reversal_charges_double_with_nonzero_returns(self):
        """A direct reversal (+1→-1) costs exactly 2× (slippage + commission) at that bar.

        Setup: positions [1, -1], log_returns [r0, r1].
          bar-0: 0→+1  cost = 1 × (s+c)  P&L = r0 - (s+c)
          bar-1: +1→-1 cost = 2 × (s+c)  P&L = -r1 - 2×(s+c)

        total_return = r0 - r1 - 3×(s+c)
        total_commission_costs = 3×(s+c)
        total_slippage_costs = 2×s  (2 transition events: bar-0, bar-1)

        Long-only equivalent [1, 0] (exit, no reversal) costs 2×(s+c) — verify
        the reversal adds exactly one extra leg's worth.
        """
        s_plus_c = SLIPPAGE + COMMISSION  # 0.002
        r0, r1 = 0.01, 0.005
        dates = pd.date_range("2024-01-01", periods=2, freq="D")

        # --- reversal case ---
        sig_rev = pd.DataFrame({"strategy_0": [1, -1]}, index=dates)
        ret_rev = pd.Series([r0, r1], index=dates)
        [result_rev] = self.bt.run_backtest(sig_rev, ret_rev, signals_are_events=False)

        expected_return_rev = r0 * 1 + r1 * (-1) - 3 * s_plus_c
        np.testing.assert_allclose(
            result_rev.total_return,
            expected_return_rev,
            atol=1e-12,
            err_msg="Reversal total_return: r0 - r1 - 3×(s+c)",
        )
        np.testing.assert_allclose(
            result_rev.total_commission_costs,
            3 * s_plus_c,
            atol=1e-12,
            err_msg="Reversal total_commission_costs must be 3×(s+c) — 1 entry + 2 reversal legs",
        )
        np.testing.assert_allclose(
            result_rev.total_slippage_costs,
            2 * SLIPPAGE,
            atol=1e-12,
            err_msg="Reversal total_slippage_costs reports 2 transition events, not legs",
        )

        # --- exit (no reversal) case: [1, 0] costs 2× ---
        sig_exit = pd.DataFrame({"strategy_0": [1, 0]}, index=dates)
        ret_exit = pd.Series([r0, r1], index=dates)
        [result_exit] = self.bt.run_backtest(sig_exit, ret_exit, signals_are_events=False)

        np.testing.assert_allclose(
            result_exit.total_commission_costs,
            2 * s_plus_c,
            atol=1e-12,
            err_msg="Exit [1,0] costs 2×(s+c) — one extra leg vs reversal confirms delta",
        )

    # --- 3. Enter then exit: [0,1,1,0] ---

    def test_enter_and_exit_two_transitions(self):
        """[0,1,1,0] → 2 transitions (enter bar-1, exit bar-3)."""
        signals, log_returns = _make_signals([0, 1, 1, 0])
        [result] = self.bt.run_backtest(signals, log_returns, signals_are_events=False)

        n_transitions = _count_transitions([0, 1, 1, 0])  # 2
        expected_slippage = n_transitions * SLIPPAGE

        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="[0,1,1,0]: expected 2 transition costs (enter + exit)",
        )

    # --- 4. Generic: count matches helper for various patterns ---

    @pytest.mark.parametrize(
        "positions,n_expected",
        [
            ([1], 1),  # single bar long
            ([0, 0, 0], 0),  # always flat
            ([1, 0], 2),  # enter then exit
            ([1, -1], 2),  # enter long, reverse to short
            ([-1, 0, 1], 3),  # short, exit, long
            ([1, 1, 1, 0, 0, 1, 1], 3),  # enter, hold, exit, re-enter
        ],
    )
    def test_parametric_transition_count(self, positions, n_expected):
        """Total slippage == n_transitions * SLIPPAGE for various position patterns."""
        signals, log_returns = _make_signals(positions)
        [result] = self.bt.run_backtest(signals, log_returns, signals_are_events=False)

        expected_slippage = n_expected * SLIPPAGE
        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg=f"positions={positions}: slippage mismatch (expected {n_expected} transitions)",
        )


# ---------------------------------------------------------------------------
# Tests: raw event signals (signals_are_events=True, default)
# ---------------------------------------------------------------------------


class TestTransitionCostEventSignals:
    """Costs after event-to-position conversion (signals_are_events=True, default)."""

    def setup_method(self):
        self.bt = _make_backtester()

    def test_go_long_hold_close_event_sequence(self):
        """
        Raw events [1, 0, 0, 2] with default allow_long=True, allow_short=False:
          bar-0: GO_LONG  → position 1
          bar-1: NO_ACTION→ hold 1
          bar-2: NO_ACTION→ hold 1
          bar-3: CLOSE    → position 0

        Resulting positions: [1, 1, 1, 0]
        Transitions: bar-0 (0→1) and bar-3 (1→0) → 2 transitions.

        The held return should span bars 0-2 (3 bars), single cost at entry and exit.
        """
        from src.core.signal_conversion import SignalCode

        signals, log_returns = _make_signals(
            [SignalCode.GO_LONG, SignalCode.NO_ACTION, SignalCode.NO_ACTION, SignalCode.CLOSE]
        )

        # Default: signals_are_events=True, allow_long=True, allow_short=False
        [result] = self.bt.run_backtest(signals, log_returns)

        # 2 transitions: entry at bar-0, exit at bar-3
        expected_slippage = 2 * SLIPPAGE
        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="GO_LONG/CLOSE event sequence should produce exactly 2 transition costs",
        )

        # Extract trades: 1 trade from bar-0 to bar-2 (open at end handled as
        # open-at-end trade closing at bar-2 when position turns 0 at bar-3)
        trades = self.bt.extract_trades([0])
        assert trades[0].num_trades == 1, f"Expected 1 trade from GO_LONG..CLOSE sequence, got {trades[0].num_trades}"
        trade = trades[0].trades[0]
        assert trade.entry_date == log_returns.index[0], "Trade should open at bar-0"
        assert trade.exit_date == log_returns.index[2], (
            "Trade should close at bar-2 (last held bar before CLOSE at bar-3)"
        )

    def test_go_long_no_action_hold_sequence_single_entry_cost(self):
        """
        Raw events [1, 0, 0, 0] with signals_are_events=True:
          events_to_positions → [1, 1, 1, 1]  (GO_LONG then hold)
        Transition only at bar-0 → 1 cost unit (open-at-end, no exit).
        """
        from src.core.signal_conversion import SignalCode

        signals, log_returns = _make_signals(
            [SignalCode.GO_LONG, SignalCode.NO_ACTION, SignalCode.NO_ACTION, SignalCode.NO_ACTION]
        )
        [result] = self.bt.run_backtest(signals, log_returns)

        # Only 1 transition (entry at bar-0, position never closes)
        expected_slippage = 1 * SLIPPAGE
        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="GO_LONG followed by NO_ACTION: single entry transition only",
        )

    def test_go_long_allow_short_false_go_short_closes(self):
        """
        With allow_short=False, a GO_SHORT event when long closes to flat (not reverse).
        Events [1, 0, -1, 0] → positions [1, 1, 0, 0] → 2 transitions.
        """
        from src.core.signal_conversion import SignalCode

        signals, log_returns = _make_signals(
            [SignalCode.GO_LONG, SignalCode.NO_ACTION, SignalCode.GO_SHORT, SignalCode.NO_ACTION]
        )
        [result] = self.bt.run_backtest(signals, log_returns, allow_short=False)

        expected_slippage = 2 * SLIPPAGE  # enter + close
        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="GO_SHORT (allow_short=False) when long should close to flat: 2 transitions",
        )
