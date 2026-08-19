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


def _count_held_transitions(decided_positions: list) -> int:
    """Count transitions on the Contract A HELD position sequence (D1): the
    decided position at bar t executes from bar t+1, so held[0] is flat and
    held[i] = decided[i-1] for i >= 1. Any transition decided at the LAST bar
    of the window has no bar to execute on and is dropped."""
    held = [0] + list(decided_positions[:-1])
    return _count_transitions(held)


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

        Contract A (D1) delays execution by one bar, so a 3-bar decided window is
        needed for BOTH the entry and the reversal to actually execute within it:
        decided [1, -1, -1] -> held [0, 1, -1] (bar-0 stays flat).
          bar-1: 0→+1  (entry)     cost = 1 × (s+c)  P&L = +r1 - (s+c)
          bar-2: +1→-1 (reversal)  cost = 2 × (s+c)  P&L = -r2 - 2×(s+c)

        total_return = r1 - r2 - 3×(s+c)
        total_commission_costs = 3×(s+c)
        total_slippage_costs = 2×s  (2 transition events: bar-1, bar-2)

        Long-only equivalent [1, 0, 0] (exit, no reversal) also has 2 transitions
        within this window (entry at bar-1, exit at bar-2) and costs 2×(s+c).
        """
        s_plus_c = SLIPPAGE + COMMISSION  # 0.002
        r0, r1, r2 = 0.01, 0.005, 0.002
        dates = pd.date_range("2024-01-01", periods=3, freq="D")

        # --- reversal case ---
        sig_rev = pd.DataFrame({"strategy_0": [1, -1, -1]}, index=dates)
        ret_rev = pd.Series([r0, r1, r2], index=dates)
        [result_rev] = self.bt.run_backtest(sig_rev, ret_rev, signals_are_events=False)

        expected_return_rev = r1 * 1 + r2 * (-1) - 3 * s_plus_c
        np.testing.assert_allclose(
            result_rev.total_return,
            expected_return_rev,
            atol=1e-12,
            err_msg="Reversal total_return: r1 - r2 - 3×(s+c)",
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

        # --- exit (no reversal) case: [1, 0, 0] costs 2× within the same window ---
        sig_exit = pd.DataFrame({"strategy_0": [1, 0, 0]}, index=dates)
        ret_exit = pd.Series([r0, r1, r2], index=dates)
        [result_exit] = self.bt.run_backtest(sig_exit, ret_exit, signals_are_events=False)

        np.testing.assert_allclose(
            result_exit.total_commission_costs,
            2 * s_plus_c,
            atol=1e-12,
            err_msg="Exit [1,0,0]: entry bar-1 + exit bar-2, costs 2×(s+c)",
        )

    # --- 3. Enter then exit: [0,1,1,0] ---

    def test_enter_and_exit_two_transitions(self):
        """Decided [0,1,1,0] executes (Contract A / D1, one bar later) as held
        [0,0,1,1]: entry at bar-2, and the exit decided at bar-3 has no bar-4 to
        execute on within this window, so only 1 transition is actually charged."""
        signals, log_returns = _make_signals([0, 1, 1, 0])
        [result] = self.bt.run_backtest(signals, log_returns, signals_are_events=False)

        n_transitions = _count_held_transitions([0, 1, 1, 0])  # 1 (entry only)
        expected_slippage = n_transitions * SLIPPAGE

        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="[0,1,1,0] decided -> [0,0,1,1] held: expected 1 transition cost (entry only)",
        )

    # --- 4. Generic: count matches helper for various patterns ---

    @pytest.mark.parametrize(
        "positions,n_expected",
        [
            # n_expected is the HELD-position transition count (Contract A / D1):
            # decided[t] executes from bar t+1, so a transition decided at the LAST
            # bar of the window has no bar to execute on and is dropped.
            ([1], 0),  # single bar long: decided at the only bar, never executes
            ([0, 0, 0], 0),  # always flat
            ([1, 0], 1),  # enter executes at bar-1; decided exit at bar-1 never executes
            ([1, -1], 1),  # enter executes at bar-1; decided reversal never executes
            ([-1, 0, 1], 2),  # short executes bar-1, exit executes bar-2; decided long never executes
            ([1, 1, 1, 0, 0, 1, 1], 3),  # enter, hold, exit, re-enter — all execute within the window
        ],
    )
    def test_parametric_transition_count(self, positions, n_expected):
        """Total slippage == n_transitions * SLIPPAGE for various position patterns
        (n_transitions counted on the Contract A HELD sequence, not the decided one)."""
        signals, log_returns = _make_signals(positions)
        [result] = self.bt.run_backtest(signals, log_returns, signals_are_events=False)

        assert _count_held_transitions(positions) == n_expected, (
            f"Test setup drift: held-transition ground truth for {positions} is "
            f"{_count_held_transitions(positions)}, not {n_expected}"
        )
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
          bar-0: GO_LONG  → decided position 1
          bar-1: NO_ACTION→ hold 1
          bar-2: NO_ACTION→ hold 1
          bar-3: CLOSE    → decided position 0

        Decided positions: [1, 1, 1, 0]
        Contract A (D1): held = [0, 1, 1, 1] — the CLOSE decided at bar-3 would
        execute at bar-4, outside this 4-bar window, so only 1 transition (the
        entry at bar-1) is actually charged; the position stays open at the end.
        """
        from src.core.signal_conversion import SignalCode

        signals, log_returns = _make_signals(
            [SignalCode.GO_LONG, SignalCode.NO_ACTION, SignalCode.NO_ACTION, SignalCode.CLOSE]
        )

        # Default: signals_are_events=True, allow_long=True, allow_short=False
        [result] = self.bt.run_backtest(signals, log_returns)

        # 1 transition: entry at bar-1 (the decided CLOSE never gets a bar to execute on)
        expected_slippage = 1 * SLIPPAGE
        np.testing.assert_allclose(
            result.total_slippage_costs,
            expected_slippage,
            atol=1e-12,
            err_msg="GO_LONG/CLOSE event sequence should produce exactly 1 transition cost (entry only)",
        )

        # Extract trades: 1 trade, entry bar-1 (one bar after the decision), still
        # open at the last bar (the decided CLOSE never executes within this window)
        trades = self.bt.extract_trades([0])
        assert trades[0].num_trades == 1, f"Expected 1 trade from GO_LONG..CLOSE sequence, got {trades[0].num_trades}"
        trade = trades[0].trades[0]
        assert trade.entry_date == log_returns.index[1], "Trade should open one bar after the GO_LONG decision"
        assert trade.exit_date == log_returns.index[3], (
            "Trade should stay open through the last bar — the decided CLOSE has no bar to execute on"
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
