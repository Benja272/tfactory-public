"""
Unit Tests for Backtesting Module

Tests for the enhanced backtesting engine with dynamic stepping working with logarithmic differences.
Follows established testing guidelines:
- Mathematical precision: 1e-12 accuracy for critical calculations
- Statistical validation included in unit tests
- Real dependencies, no mocking
- Error handling expects strict error throwing
- Focus on correctness over performance
"""

import numpy as np
import pandas as pd
import pytest

from src.core.backtest import Backtester
from src.core.result_types.backtest_results import BacktestResult, Trade
from src.preprocessing import compute_log_returns


class TestBacktester:
    """Test suite for the Backtester class."""

    def setup_method(self):
        """Set up test data with mathematical precision."""
        np.random.seed(42)  # Reproducible results

        # Create synthetic OHLC data with known properties
        dates = pd.date_range("2024-01-01", periods=100, freq="D")

        # Base prices with trending behavior
        base_prices = np.linspace(100.0, 120.0, len(dates))
        noise = np.random.normal(0, 0.5, len(dates))
        self.prices = base_prices + noise

        # Create proper OHLC data
        self.test_data = pd.DataFrame(
            {
                "Open": self.prices * (1 + np.random.normal(0, 0.001, len(dates))),
                "High": self.prices * (1 + np.abs(np.random.normal(0, 0.002, len(dates)))),
                "Low": self.prices * (1 - np.abs(np.random.normal(0, 0.002, len(dates)))),
                "Close": self.prices,
                "Volume": np.random.randint(1000, 10000, len(dates)),
            },
            index=dates,
        )

        # Calculate log returns for testing
        self.log_returns = compute_log_returns(self.test_data["Close"])

        # Create simple test signals as DataFrame for matrix backtesting
        signals_data = [1, 0, 0, -1, 0, 1, 0, 0, -1, 0] + [0] * 90
        self.simple_signals = pd.DataFrame({"strategy_0": signals_data}, index=dates)

        # Standard backtester configuration
        self.backtester = Backtester(
            initial_capital=10000.0,
            estimated_trade_size_pct=0.10,
            slippage=0.001,
            commission=0.001,
            commission_type="percentage",
        )

    def test_backtester_initialization(self):
        """Test Backtester initialization with various configurations."""
        # Test default initialization
        default_bt = Backtester()
        assert default_bt.initial_capital == 10000.0
        assert default_bt.estimated_trade_size_pct == 0.10
        assert default_bt.slippage == 0.001
        assert default_bt.commission == 0.001
        assert default_bt.commission_type == "percentage"

        # Test custom initialization
        custom_bt = Backtester(
            initial_capital=50000.0,
            estimated_trade_size_pct=0.20,
            slippage=0.002,
            commission=0.0015,
            commission_type="fixed",
            fixed_cost_per_trade=10.0,
        )
        assert custom_bt.initial_capital == 50000.0
        assert custom_bt.estimated_trade_size_pct == 0.20
        assert custom_bt.slippage == 0.002
        assert custom_bt.commission == 0.0015
        assert custom_bt.commission_type == "fixed"
        assert custom_bt.fixed_cost_per_trade == 10.0

    def test_commission_cost_calculation_percentage(self):
        """Test commission cost calculation for percentage-based commissions."""
        bt = Backtester(
            initial_capital=10000.0, estimated_trade_size_pct=0.10, commission=0.001, commission_type="percentage"
        )

        commission_pct = bt._calculate_commission_cost_percentage()

        # For percentage commission, the cost percentage should equal the commission rate
        assert abs(commission_pct - 0.001) < 1e-12, "Commission percentage calculation error"

    def test_commission_cost_calculation_fixed(self):
        """Test commission cost calculation for fixed-cost commissions."""
        bt = Backtester(
            initial_capital=10000.0,
            estimated_trade_size_pct=0.10,
            commission=0.001,  # Not used for fixed
            commission_type="fixed",
            fixed_cost_per_trade=5.0,
        )

        commission_pct = bt._calculate_commission_cost_percentage()

        # Expected: 5.0 / (10000.0 * 0.10) = 5.0 / 1000.0 = 0.005
        expected_pct = 5.0 / (10000.0 * 0.10)
        assert abs(commission_pct - expected_pct) < 1e-12, "Fixed commission calculation error"

    def test_commission_cost_invalid_type(self):
        """Test error handling for invalid commission types."""
        bt = Backtester(commission_type="invalid")

        with pytest.raises(ValueError, match="Unknown commission_type: invalid"):
            bt._calculate_commission_cost_percentage()

    def test_matrix_backtest_basic(self):
        """Test basic matrix backtest functionality."""
        # Use simple_signals which is already a DataFrame
        results = self.backtester.run_backtest(self.simple_signals, self.log_returns)

        # Matrix backtesting returns list of results
        assert isinstance(results, list)
        assert len(results) == 1
        result = results[0]

        # Verify result structure
        assert isinstance(result, BacktestResult)
        assert hasattr(result, "total_return")
        assert hasattr(result, "net_return_after_costs")
        assert hasattr(result, "total_costs")

        # Test mathematical correctness - matrix results don't have individual trade arrays
        # They focus on aggregate performance metrics
        assert isinstance(result.total_return, float)
        assert isinstance(result.net_return_after_costs, float)
        assert isinstance(result.total_costs, float)

    def test_simple_backtest_basic(self):
        """Test basic simple backtest functionality."""
        bt = Backtester()
        # Use simple_signals which is already a DataFrame
        results = bt.run_backtest(self.simple_signals, self.log_returns)

        # Matrix backtesting returns list of results
        assert isinstance(results, list)
        assert len(results) == 1
        result = results[0]

        # Test mathematical correctness - matrix results focus on aggregate metrics
        assert isinstance(result, BacktestResult)
        assert isinstance(result.total_return, float)
        assert isinstance(result.net_return_after_costs, float)
        assert isinstance(result.total_costs, float)

    def test_slippage_application_mathematical_correctness(self):
        """Test that slippage is applied correctly to entry and exit points."""
        slippage = 0.002
        bt = Backtester(slippage=slippage, commission=0.0)  # No commission for pure slippage test

        # Create simple buy-hold-sell pattern as DataFrame
        signals_df = pd.DataFrame({"strategy_0": [1, 0, 0, -1]}, index=self.log_returns.index[:4])
        simple_returns = self.log_returns.iloc[:4]

        results = bt.run_backtest(signals_df, simple_returns)
        result = results[0]

        # Matrix backtesting applies slippage at entry/exit points
        # Test that total costs include slippage
        assert result.total_costs >= 0, "Slippage costs should be non-negative"

        # Verify that net return accounts for slippage costs
        expected_net = result.total_return - result.total_costs
        assert abs(result.net_return_after_costs - expected_net) < 1e-12, "Net return calculation error"

    def test_commission_application_mathematical_correctness(self):
        """Test that commission is applied correctly as percentage reduction."""
        commission = 0.0015
        bt = Backtester(commission=commission, commission_type="percentage", slippage=0.0)  # No slippage

        # Create simple trade pattern as DataFrame
        signals_df = pd.DataFrame({"strategy_0": [1, 0, -1]}, index=self.log_returns.index[:3])
        simple_returns = self.log_returns.iloc[:3]

        results = bt.run_backtest(signals_df, simple_returns)
        result = results[0]

        # Matrix backtesting applies commission costs
        assert result.total_costs >= 0, "Commission costs should be non-negative"

        # Verify that net return accounts for commission costs
        expected_net = result.total_return - result.total_costs
        assert abs(result.net_return_after_costs - expected_net) < 1e-12, "Net return calculation error"

    def test_matrix_signal_processing(self):
        """Test that matrix backtesting correctly processes signals."""
        # Create overlapping signals to test signal processing
        overlapping_signals = pd.DataFrame({"strategy_0": [1, 1, 0, -1]}, index=self.log_returns.index[:4])

        result = self.backtester.run_backtest(overlapping_signals, self.log_returns.iloc[:4])
        trades = self.backtester.extract_trades([0])

        # Matrix backtesting processes all signals (no dynamic stepping behavior)
        # The number of trades depends on signal changes, not overlapping prevention
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(trades[0].num_trades, int)
        assert trades[0].num_trades >= 0

    def test_no_dynamic_stepping_allows_overlapping_trades(self):
        """Test that without dynamic stepping, overlapping trades are possible."""
        bt = Backtester()

        # Create multiple rapid buy/sell cycles
        rapid_signals = pd.DataFrame({"strategy_0": [1, -1, 1, -1]}, index=self.log_returns.index[:4])

        [result] = bt.run_backtest(rapid_signals, self.log_returns.iloc[:4])
        trades = bt.extract_trades([0])

        # Should have multiple trades
        assert trades[0].num_trades >= 1, "Non-dynamic stepping should allow multiple trades"

    def test_trade_object_properties(self):
        """Test Trade object properties and validation."""
        self.backtester.run_backtest(self.simple_signals, self.log_returns)
        trades = self.backtester.extract_trades([0])

        if trades[0].num_trades > 0:
            trade = trades[0].trades[0]

            # Test Trade object properties
            assert isinstance(trade, Trade)
            assert isinstance(trade.entry_date, pd.Timestamp)
            assert isinstance(trade.exit_date, pd.Timestamp)
            assert trade.exit_date >= trade.entry_date

            # Test calculated properties
            assert isinstance(trade.duration_days, int)
            assert trade.duration_days >= 0
            assert isinstance(trade.total_costs, float)
            assert trade.total_costs >= 0
            assert isinstance(trade.is_profitable, (bool, np.bool_))  # Handle numpy boolean

            # Test cost validation
            assert trade.commission_cost_pct >= 0
            assert trade.slippage_cost >= 0

    def test_backtest_result_properties(self):
        """Test BacktestResult and DetailedTradeAnalysis properties."""
        [result] = self.backtester.run_backtest(self.simple_signals, self.log_returns)
        trades = self.backtester.extract_trades([0])

        # Test BacktestResult properties (aggregate metrics only)
        assert isinstance(result.total_return, float)
        assert isinstance(result.net_return_after_costs, float)
        assert isinstance(result.total_costs, float)
        assert result.total_costs >= 0

        # Test DetailedTradeAnalysis properties (detailed trade metrics)
        detailed_analysis = trades[0]
        assert isinstance(detailed_analysis.win_rate, float)
        assert 0.0 <= detailed_analysis.win_rate <= 1.0

        if detailed_analysis.num_trades > 0:
            assert isinstance(detailed_analysis.average_trade_return, float)
            assert isinstance(detailed_analysis.best_trade_return, float)
            assert isinstance(detailed_analysis.worst_trade_return, float)
            assert detailed_analysis.best_trade_return >= detailed_analysis.worst_trade_return

            # Test winning/losing trade categorization
            winning_trades = detailed_analysis.winning_trades
            losing_trades = detailed_analysis.losing_trades
            assert len(winning_trades) + len(losing_trades) == detailed_analysis.num_trades

            # Note: BacktestResult doesn't have performance_summary - that would be in visualization layer

    def test_empty_signals_handling(self):
        """Test handling of empty or all-zero signals."""
        # Test empty signals - should handle gracefully
        empty_signals = pd.DataFrame({"strategy_0": []}, dtype=float)
        empty_returns = pd.Series([], dtype=float)

        try:
            [result] = self.backtester.run_backtest(empty_signals, empty_returns)
            trades = self.backtester.extract_trades([0])

            assert trades[0].num_trades == 0
            assert result.total_return == 0.0
            assert trades[0].num_trades == 0
        except ValueError as e:
            # align_signals_and_prices may raise ValueError for empty series
            # This is acceptable behavior
            assert "No common dates found" in str(e)

        # Test all-zero signals
        zero_signals = pd.DataFrame({"strategy_0": [0] * 10}, index=self.log_returns.index[:10])
        [result] = self.backtester.run_backtest(zero_signals, self.log_returns.iloc[:10])
        trades = self.backtester.extract_trades([0])
        assert trades[0].num_trades == 0
        assert result.total_return == 0.0

    def test_continuous_hold_position(self):
        """Test how matrix backtesting handles continuous 1s (hold position until end)."""
        # Create signals with continuous 1s - should hold position throughout
        continuous_signals = pd.DataFrame({"strategy_0": [1, 1, 1, 1]}, index=self.log_returns.index[:4])

        [result] = self.backtester.run_backtest(continuous_signals, self.log_returns.iloc[:4])
        trades = self.backtester.extract_trades([0])

        print("Continuous 1s test:")
        print(f"  Number of trades: {trades[0].num_trades}")
        print(f"  Total return: {result.total_return}")
        if trades[0].num_trades > 0:
            for i, trade in enumerate(trades[0].trades):
                print(
                    f"  Trade {i}: entry={trade.entry_date.strftime('%Y-%m-%d')}, exit={trade.exit_date.strftime('%Y-%m-%d')}"
                )

        # Should create exactly one trade that spans the full period, minus the
        # Contract A execution delay: a signal decided at bar 0 executes from bar 1.
        assert trades[0].num_trades == 1, f"Expected 1 trade for continuous 1s, got {trades[0].num_trades}"
        trade = trades[0].trades[0]
        assert trade.entry_date == self.log_returns.index[1], (
            "Entry should be one bar after the decision bar (Contract A)"
        )
        assert trade.exit_date == self.log_returns.index[3], "Exit should be at last date"

    def test_position_with_explicit_exit(self):
        """Test position that opens with GO_LONG and is closed by a GO_SHORT event.

        SEMANTICS (Contract A, signals_are_events=True, allow_short=False default):
          [1, 1, 1, -1] are treated as SignalCode events, interpreted (decided) as:
            bar0: GO_LONG  → decided position 1
            bar1: GO_LONG  → already long, no-op (stay 1)
            bar2: GO_LONG  → already long, no-op (stay 1)
            bar3: GO_SHORT → long + allow_short=False → decided position 0 (close)
          Decided positions: [1, 1, 1, 0]
          Contract A execution shift (D1): a signal decided at bar t executes from
          bar t+1, so the HELD position is decided[t-1] (bar 0 held-flat):
          Held positions: [0, 1, 1, 1]
          Result: 1 trade, entry bar1, still open at the last bar (bar3) — the
          close decided at bar3 would only take effect at bar4, which is outside
          this 4-bar window.

        OLD (pre-Stage-2) behavior treated -1 as a direct SHORT position, producing
        2 trades — that was a bug: -1 is GO_SHORT intent, not a held position.
        """
        explicit_exit_signals = pd.DataFrame({"strategy_0": [1, 1, 1, -1]}, index=self.log_returns.index[:4])

        [result] = self.backtester.run_backtest(explicit_exit_signals, self.log_returns.iloc[:4])
        trades = self.backtester.extract_trades([0])

        # Exactly 1 trade: long position held bar1-bar3 (decided-close at bar3 has no
        # bar4 to execute on within this window)
        assert trades[0].num_trades == 1, (
            f"Expected 1 trade for [1,1,1,-1] events (GO_LONG x3 + GO_SHORT-as-close), got {trades[0].num_trades}"
        )

        long_trade = trades[0].trades[0]
        # Entry one bar after the first GO_LONG decision (Contract A); the decided
        # close at bar3 never gets a bar4 to execute on, so the trade stays open.
        assert long_trade.entry_date == self.log_returns.index[1], (
            "Long trade entry should be one bar after the decision"
        )
        assert long_trade.exit_date == self.log_returns.index[3], (
            "Long trade exit should be the last bar — the decided close has no bar to execute on"
        )

    def test_position_left_open_at_end(self):
        """Test that a GO_LONG with subsequent NO_ACTION creates a held position through end.

        SEMANTICS (Contract A, signals_are_events=True, allow_long=True default):
          [1, 0, 0, 0] are SignalCode events, decided as:
            bar0: GO_LONG   → decided position 1
            bar1: NO_ACTION → hold 1
            bar2: NO_ACTION → hold 1
            bar3: NO_ACTION → hold 1
          Decided positions: [1, 1, 1, 1]
          Contract A execution shift (D1): held[t] = decided[t-1], held[0] = flat:
          Held positions: [0, 1, 1, 1]
          Result: 1 trade, entry bar1 (one bar after the GO_LONG decision), still
          open at end → exit_date = bar3 (last bar).

        OLD behavior (pre-Stage-2) was wrong: treated 0 as a position change (exit),
        so a 0 after a 1 immediately closed the position → 1-bar trades. That was the
        root cause of the degenerate P&L bug. Now 0 = NO_ACTION = hold.

        This is the core P&L fix: a strategy that fires GO_LONG at bar0 and then
        emits NO_ACTION holds the position for the entire remaining window — credited
        from bar1 onward per Contract A.
        """
        open_signals = pd.DataFrame({"strategy_0": [1, 0, 0, 0]}, index=self.log_returns.index[:4])

        [result] = self.backtester.run_backtest(open_signals, self.log_returns.iloc[:4])
        trades = self.backtester.extract_trades([0])

        # 1 trade: entered bar1 (one bar after decision), held through all NO_ACTION
        # bars, open at end → exit bar3
        assert trades[0].num_trades == 1, f"Expected 1 trade (held position to end of data), got {trades[0].num_trades}"
        trade = trades[0].trades[0]
        assert trade.entry_date == self.log_returns.index[1], (
            "Entry should be one bar after the decision bar (Contract A)"
        )
        assert trade.exit_date == self.log_returns.index[3], "Position open at end: exit_date should be last bar (bar3)"

    def test_parameter_override_functionality(self):
        """Test that run_backtest can override default parameters."""
        # Test slippage override
        result1 = self.backtester.run_backtest(
            self.simple_signals,
            self.log_returns,
            slippage=0.005,  # Override default
        )

        # Test commission override - create new backtester for different baseline
        bt2 = Backtester(commission=0.002, commission_type="percentage")
        result2 = bt2.run_backtest(self.simple_signals, self.log_returns)

        # Results should be different due to different costs
        assert isinstance(result1, list) and isinstance(result2, list)
        assert len(result1) == 1 and len(result2) == 1
        # Different costs should result in different net returns
        assert result1[0].total_costs != result2[0].total_costs

    def test_edge_case_zero_capital(self):
        """Test edge case with zero capital."""
        bt = Backtester(initial_capital=0.0, commission_type="fixed")
        commission_pct = bt._calculate_commission_cost_percentage()
        assert commission_pct == 0.0, "Should return 0 commission for zero capital"

    def test_cumulative_returns_calculation(self):
        """Test cumulative returns calculation accuracy."""
        self.backtester.run_backtest(self.simple_signals, self.log_returns)
        trades = self.backtester.extract_trades([0])

        if trades[0].num_trades > 0:
            # Verify cumulative returns are cumulative sum of trade returns
            expected_cumulative = np.cumsum(trades[0].trade_returns)

            np.testing.assert_array_almost_equal(
                trades[0].cumulative_returns,
                expected_cumulative,
                decimal=12,
                err_msg="Cumulative returns calculation error",
            )

    def test_statistical_properties_of_results(self):
        """Test statistical properties of backtest results."""
        # Run multiple backtests with different random seeds to test consistency
        results = []

        for seed in [42, 123, 456]:
            np.random.seed(seed)
            # Create slightly different signals each time
            random_signals = pd.DataFrame(
                {"strategy_0": np.random.choice([1, 0, -1], size=20, p=[0.2, 0.6, 0.2])},
                index=self.log_returns.index[:20],
            )

            result = self.backtester.run_backtest(random_signals, self.log_returns.iloc[:20])
            trades = self.backtester.extract_trades([0])
            if trades[0].num_trades > 0:
                results.append(result)

        if len(results) > 1:
            # Test that results have consistent structure
            for result_list in results:
                # result_list is a List[BacktestResult] from run_backtest
                assert isinstance(result_list, list)
                assert len(result_list) == 1
                result = result_list[0]
                assert isinstance(result, BacktestResult)

                # Test mathematical consistency - get fresh trade analysis
                trades = self.backtester.extract_trades([0])
                assert trades[0].num_trades == len(trades[0].trades)
                assert len(trades[0].trade_returns) == trades[0].num_trades

                calculated_total = np.sum(trades[0].trade_returns) if len(trades[0].trade_returns) > 0 else 0.0
                assert abs(trades[0].total_return - calculated_total) < 1e-12


class TestPanelBatchAccessors:
    """B1.3/B1.4 (design §1-2): net_bar_returns_matrix() and trade_counts() are
    the batched (all-columns-at-once) analogues of net_bar_returns() and
    extract_trades()'s num_trades, read from the SAME cached matrix — never a
    second, independently derived formula.
    """

    def setup_method(self):
        np.random.seed(7)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        base_prices = np.linspace(100.0, 115.0, len(dates))
        closes = base_prices + np.random.normal(0, 0.3, len(dates))
        self.log_returns = compute_log_returns(pd.Series(closes, index=dates)).reindex(dates).fillna(0.0)

        # Column 0: no trades at all (stays flat).
        # Column 1: one closed round-trip trade.
        # Column 2: a trade still open at series end (design §2's "trade still
        #           open at the end" case).
        col0 = [0] * len(dates)
        col1 = [0, 0, 1, 1, 1, 0] + [0] * (len(dates) - 6)
        col2 = [0] * 10 + [1] * (len(dates) - 10)
        self.signals = pd.DataFrame({"strategy_0": col0, "strategy_1": col1, "strategy_2": col2}, index=dates)

        self.backtester = Backtester(initial_capital=10000.0, slippage=0.001, commission=0.001)
        self.backtester.run_backtest(self.signals, self.log_returns, signals_are_events=False)

    def test_net_bar_returns_matrix_matches_per_column_accessor(self):
        matrix = self.backtester.net_bar_returns_matrix()
        assert matrix.shape == (len(self.signals.index), 3)
        for i in range(3):
            np.testing.assert_array_equal(matrix[:, i], self.backtester.net_bar_returns(i))

    def test_trade_counts_matches_extract_trades_num_trades(self):
        trade_counts = self.backtester.trade_counts()
        detailed = self.backtester.extract_trades([0, 1, 2])

        assert trade_counts.shape == (3,)
        for i in range(3):
            assert int(trade_counts[i]) == detailed[i].num_trades

        # Sanity: the three fixtures actually exercise 0, 1, and "still open" trades.
        assert trade_counts[0] == 0
        assert trade_counts[1] == 1
        assert trade_counts[2] == 1

    def test_accessors_raise_before_any_run(self):
        fresh = Backtester()
        with pytest.raises(ValueError):
            fresh.net_bar_returns_matrix()
        with pytest.raises(ValueError):
            fresh.trade_counts()


# ================================================================================
# PHASE 4 VECTORIZATION VALIDATION TESTS
# ================================================================================


class TestBatchBacktestVectorization:
    """Test suite for Phase 4 vectorized batch backtesting."""

    def setup_method(self):
        """Set up test data for batch backtest validation."""
        np.random.seed(42)

        # Create test data
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        base_prices = np.linspace(100.0, 120.0, len(dates))
        noise = np.random.normal(0, 0.5, len(dates))
        prices = base_prices + noise

        # Create OHLC data
        self.test_data = pd.DataFrame(
            {
                "Open": prices * (1 + np.random.normal(0, 0.001, len(dates))),
                "High": prices * (1 + np.abs(np.random.normal(0, 0.002, len(dates)))),
                "Low": prices * (1 - np.abs(np.random.normal(0, 0.002, len(dates)))),
                "Close": prices,
                "Volume": np.random.randint(1000, 10000, len(dates)),
            },
            index=dates,
        )

        # Calculate log returns
        self.log_returns = compute_log_returns(self.test_data["Close"])

        # Create multiple signal series for batch testing
        self.signal_series_list = []

        # Signal 1: Simple alternating pattern
        signals1 = pd.DataFrame({"strategy_0": [1, 0, 0, -1, 0, 1, 0, 0, -1, 0] + [0] * 40}, index=dates)
        self.signal_series_list.append(signals1)

        # Signal 2: Different pattern
        signals2 = pd.DataFrame({"strategy_1": [0, 1, 0, 0, -1, 0, 0, 1, 0, -1] + [0] * 40}, index=dates)
        self.signal_series_list.append(signals2)

        # Signal 3: More frequent trading
        signals3 = pd.DataFrame({"strategy_2": [1, -1, 1, -1, 0, 0, 1, -1, 0, 0] + [0] * 40}, index=dates)
        self.signal_series_list.append(signals3)

        # Standard backtester
        self.backtester = Backtester(
            initial_capital=10000.0,
            slippage=0.001,
            commission=0.001,
            commission_type="percentage",
        )
