"""RED tests for Contract A / the execution-contract guardrails (P1).

Registry item 10 (CRITICAL). Ground truth: a synthetic single-jump log-return
series with a controlled entry signal. Per EC3, the guard tests the CONTRACT
(``total_return`` through the public ``run_backtest`` API), never internal
shift mechanics, so any future re-implementation that reintroduces lookahead
fails it too. Today (pre-fix) the jump-bar scenario reproduces exactly
``0.09531`` (design.md, EC3) — this is the change's premise.
"""

import numpy as np
import pandas as pd

from src.core.backtest import Backtester
from src.core.signal_conversion import SignalCode, events_to_positions
from src.core.validation.base.config_classes import PositionSizingLayerConfig, WalkForwardLayerConfig

_JUMP = 0.09531  # +9.53% log jump, reproduces registry item 10's documented value
_DATES = pd.date_range("2024-01-01", periods=10, freq="D")


def _zero_cost_backtester() -> Backtester:
    """Zero-cost backtester isolates the return-timing defect from cost bookkeeping."""
    return Backtester(initial_capital=10_000.0, slippage=0.0, commission=0.0, commission_type="percentage")


def _log_returns(jump_at: int) -> pd.Series:
    values = np.zeros(len(_DATES))
    values[jump_at] = _JUMP
    return pd.Series(values, index=_DATES)


class TestJumpBarIsNotCredited:
    """EC3 scenario 'Jump bar is not credited'.

    A synthetic series with a +9.53% log jump at bar 5 and an entry signal ON
    bar 5 must credit total_return == 0.0, for BOTH signals_are_events modes.
    """

    def test_event_signals_do_not_credit_jump_bar(self):
        log_returns = _log_returns(jump_at=5)
        events = pd.Series(SignalCode.NO_ACTION, index=_DATES, dtype=int)
        events.iloc[5] = SignalCode.GO_LONG
        signals_df = events.to_frame(name="strategy_0")

        result = _zero_cost_backtester().run_backtest(
            signals_df, log_returns, signals_are_events=True, allow_long=True, allow_short=False
        )[0]

        assert result.total_return == 0.0, (
            f"Jump-bar entry credited {result.total_return} through signals_are_events=True; "
            "expected 0.0 under Contract A (signal decided at bar t executes from bar t+1)"
        )

    def test_dense_position_signals_do_not_credit_jump_bar(self):
        log_returns = _log_returns(jump_at=5)
        positions = pd.Series(0, index=_DATES, dtype=int)
        positions.iloc[5:] = 1
        positions_df = positions.to_frame(name="strategy_0")

        result = _zero_cost_backtester().run_backtest(positions_df, log_returns, signals_are_events=False)[0]

        assert result.total_return == 0.0, (
            f"Jump-bar entry credited {result.total_return} through signals_are_events=False; "
            "expected 0.0 — Contract A applies to BOTH signals_are_events paths"
        )


class TestNextBarMoveIsCredited:
    """EC3 scenario 'Next-bar move is credited' — the guard suppresses lookahead,
    not P&L in general."""

    def test_event_signals_credit_the_bar_after_entry(self):
        log_returns = _log_returns(jump_at=6)
        events = pd.Series(SignalCode.NO_ACTION, index=_DATES, dtype=int)
        events.iloc[5] = SignalCode.GO_LONG
        signals_df = events.to_frame(name="strategy_0")

        result = _zero_cost_backtester().run_backtest(
            signals_df, log_returns, signals_are_events=True, allow_long=True, allow_short=False
        )[0]

        assert abs(result.total_return - _JUMP) < 1e-12, (
            f"Expected the bar-6 jump to be fully credited ({_JUMP}), got {result.total_return}"
        )

    def test_dense_position_signals_credit_the_bar_after_entry(self):
        log_returns = _log_returns(jump_at=6)
        positions = pd.Series(0, index=_DATES, dtype=int)
        positions.iloc[5:] = 1
        positions_df = positions.to_frame(name="strategy_0")

        result = _zero_cost_backtester().run_backtest(positions_df, log_returns, signals_are_events=False)[0]

        assert abs(result.total_return - _JUMP) < 1e-12, (
            f"Expected the bar-6 jump to be fully credited ({_JUMP}), got {result.total_return}"
        )


class TestShiftAppliedExactlyOnce:
    """EC2 scenario 'Shift is applied once' — double-shift regression.

    Ground truth computed independently of the engine: take the raw held
    positions from events_to_positions() (signal-decision space) and shift
    them by EXACTLY one bar by hand (bar 0 flat, no prior information). The
    engine's total_return must match this single-shift ground truth, not a
    zero-shift (today's bug) or a double-shift (a plausible future
    regression) alternative.
    """

    def test_position_held_during_bar_t_uses_information_up_to_t_minus_1(self):
        events = pd.Series(SignalCode.NO_ACTION, index=_DATES, dtype=int)
        events.iloc[2] = SignalCode.GO_LONG
        events.iloc[5] = SignalCode.CLOSE
        events.iloc[7] = SignalCode.GO_LONG

        rng = np.random.default_rng(42)
        log_returns = pd.Series(rng.normal(0.0, 0.01, len(_DATES)), index=_DATES)

        raw_positions = events_to_positions(events, allow_long=True, allow_short=False).values

        # Ground truth: EXACTLY one bar of delay.
        single_shifted = np.concatenate([[0], raw_positions[:-1]])
        expected_total = float(np.sum(single_shifted * log_returns.values))

        # Zero-shift (today's bug) and double-shift (future regression) alternatives —
        # the correct implementation must match neither.
        zero_shifted_total = float(np.sum(raw_positions * log_returns.values))
        double_shifted = np.concatenate([[0, 0], raw_positions[:-2]])
        double_shifted_total = float(np.sum(double_shifted * log_returns.values))

        signals_df = events.to_frame(name="strategy_0")
        result = _zero_cost_backtester().run_backtest(
            signals_df, log_returns, signals_are_events=True, allow_long=True, allow_short=False
        )[0]

        assert abs(result.total_return - expected_total) < 1e-12, (
            f"total_return={result.total_return} != single-shift ground truth {expected_total}"
        )
        assert abs(result.total_return - zero_shifted_total) > 1e-9, (
            "total_return matches the zero-shift (unfixed) expectation — shift not applied"
        )
        assert abs(result.total_return - double_shifted_total) > 1e-9, (
            "total_return matches a double-shifted expectation — shift applied more than once"
        )


class TestCacheInvalidationViaAlgorithmToken:
    """EC4 scenario 'Stale entry misses'.

    A missing/older registration can only cause an extra cache MISS, never a
    stale HIT (D3): fingerprint.py hashes the FULL registered token set into
    config_hash, so bumping any one token's version changes the hash for
    everyone.
    """

    def test_registering_a_new_token_version_changes_config_hash(self):
        from src.core.cache.algo_registry import register_algo_token
        from src.core.cache.fingerprint import generate_config_hash

        wf_config = WalkForwardLayerConfig()
        sizing_config = PositionSizingLayerConfig()

        register_algo_token("execution_contract_test_probe", "v1")
        hash_before = generate_config_hash(wf_config, sizing_config)

        register_algo_token("execution_contract_test_probe", "v2")
        hash_after = generate_config_hash(wf_config, sizing_config)

        assert hash_before != hash_after, (
            "config_hash did not change after an algo token version bump — a cached result "
            "computed under the old token would stay a stale HIT instead of missing"
        )

    def test_p1_execution_contract_token_is_registered(self):
        from src.core.cache.algo_registry import registered_tokens

        names = {t.name for t in registered_tokens()}
        assert "execution_contract" in names, (
            "backtest.py must register the P1 token ('execution_contract', 'contract_a_v1') at import time (task 1.11)"
        )
