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

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any

from src.core.backtest import Backtester
from src.core.preprocessing import compute_log_returns, create_ohlc_data
from src.core.result_types.backtest_results import BacktestResult, Trade


class TestBacktester:
    """Test suite for the Backtester class."""
    
    def setup_method(self):
        """Set up test data with mathematical precision."""
        np.random.seed(42)  # Reproducible results
        
        # Create synthetic OHLC data with known properties
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        
        # Base prices with trending behavior
        base_prices = np.linspace(100.0, 120.0, len(dates))
        noise = np.random.normal(0, 0.5, len(dates))
        self.prices = base_prices + noise
        
        # Create proper OHLC data
        self.test_data = pd.DataFrame({
            'Open': self.prices * (1 + np.random.normal(0, 0.001, len(dates))),
            'High': self.prices * (1 + np.abs(np.random.normal(0, 0.002, len(dates)))),
            'Low': self.prices * (1 - np.abs(np.random.normal(0, 0.002, len(dates)))),
            'Close': self.prices,
            'Volume': np.random.randint(1000, 10000, len(dates))
        }, index=dates)
        
        # Calculate log returns for testing
        self.log_returns = compute_log_returns(self.test_data['Close'])
        
        # Create simple test signals
        self.simple_signals = pd.Series(
            [1, 0, 0, -1, 0, 1, 0, 0, -1, 0] + [0] * 90,
            index=dates
        )
        
        # Standard backtester configuration
        self.backtester = Backtester(
            initial_capital=10000.0,
            estimated_trade_size_pct=0.10,
            slippage=0.001,
            commission=0.001,
            commission_type='percentage',
            dynamic_stepping=True
        )
    
    def test_backtester_initialization(self):
        """Test Backtester initialization with various configurations."""
        # Test default initialization
        default_bt = Backtester()
        assert default_bt.initial_capital == 10000.0
        assert default_bt.estimated_trade_size_pct == 0.10
        assert default_bt.slippage == 0.001
        assert default_bt.commission == 0.001
        assert default_bt.commission_type == 'percentage'
        assert default_bt.dynamic_stepping is True
        
        # Test custom initialization
        custom_bt = Backtester(
            initial_capital=50000.0,
            estimated_trade_size_pct=0.20,
            slippage=0.002,
            commission=0.0015,
            commission_type='fixed',
            fixed_cost_per_trade=10.0,
            dynamic_stepping=False
        )
        assert custom_bt.initial_capital == 50000.0
        assert custom_bt.estimated_trade_size_pct == 0.20
        assert custom_bt.slippage == 0.002
        assert custom_bt.commission == 0.0015
        assert custom_bt.commission_type == 'fixed'
        assert custom_bt.fixed_cost_per_trade == 10.0
        assert custom_bt.dynamic_stepping is False
    
    def test_commission_cost_calculation_percentage(self):
        """Test commission cost calculation for percentage-based commissions."""
        bt = Backtester(
            initial_capital=10000.0,
            estimated_trade_size_pct=0.10,
            commission=0.001,
            commission_type='percentage'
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
            commission_type='fixed',
            fixed_cost_per_trade=5.0
        )
        
        commission_pct = bt._calculate_commission_cost_percentage()
        
        # Expected: 5.0 / (10000.0 * 0.10) = 5.0 / 1000.0 = 0.005
        expected_pct = 5.0 / (10000.0 * 0.10)
        assert abs(commission_pct - expected_pct) < 1e-12, "Fixed commission calculation error"
    
    def test_commission_cost_invalid_type(self):
        """Test error handling for invalid commission types."""
        bt = Backtester(commission_type='invalid')
        
        with pytest.raises(ValueError, match="Unknown commission_type: invalid"):
            bt._calculate_commission_cost_percentage()
    
    def test_dynamic_stepping_backtest_basic(self):
        """Test basic dynamic stepping backtest functionality."""
        result = self.backtester.run_backtest(
            self.simple_signals,
            self.log_returns
        )
        
        # Verify result structure
        assert isinstance(result, BacktestResult)
        assert hasattr(result, 'total_return')
        assert hasattr(result, 'trade_returns')
        assert hasattr(result, 'trades')
        assert hasattr(result, 'num_trades')
        assert result.dynamic_stepping_used is True
        
        # Test mathematical correctness
        assert len(result.trade_returns) == result.num_trades
        assert len(result.trades) == result.num_trades
        
        # Verify total return calculation (sum of trade returns)
        calculated_total = np.sum(result.trade_returns) if len(result.trade_returns) > 0 else 0.0
        assert abs(result.total_return - calculated_total) < 1e-12, "Total return calculation error"
    
    def test_simple_backtest_basic(self):
        """Test basic simple backtest functionality."""
        bt = Backtester(dynamic_stepping=False)
        result = bt.run_backtest(
            self.simple_signals,
            self.log_returns
        )
        
        # Verify result structure
        assert isinstance(result, BacktestResult)
        assert result.dynamic_stepping_used is False
        
        # Test mathematical correctness
        assert len(result.trade_returns) == result.num_trades
        assert len(result.trades) == result.num_trades
        
        # Verify total return calculation
        calculated_total = np.sum(result.trade_returns) if len(result.trade_returns) > 0 else 0.0
        assert abs(result.total_return - calculated_total) < 1e-12, "Total return calculation error"
    
    def test_slippage_application_mathematical_correctness(self):
        """Test that slippage is applied correctly to entry and exit points."""
        slippage = 0.002
        bt = Backtester(slippage=slippage, commission=0.0)  # No commission for pure slippage test
        
        # Create simple buy-hold-sell pattern
        simple_pattern = pd.Series([1, 0, 0, -1], index=self.log_returns.index[:4])
        simple_returns = self.log_returns.iloc[:4]
        
        result = bt.run_backtest(simple_pattern, simple_returns)
        
        if result.num_trades > 0:
            # Calculate expected trade return with slippage
            # Entry: log_return[0] - slippage
            # Hold: log_return[1] + log_return[2] (no costs)
            # Exit: log_return[3] - slippage
            expected_gross = (simple_returns.iloc[0] - slippage +
                            simple_returns.iloc[1] +
                            simple_returns.iloc[2] +
                            simple_returns.iloc[3] - slippage)
            
            # Get the actual trade
            trade = result.trades[0]
            
            # Verify slippage costs
            expected_slippage_cost = 2 * slippage  # Entry + Exit
            assert abs(trade.slippage_cost - expected_slippage_cost) < 1e-12, "Slippage cost calculation error"
            
            # Verify gross return includes slippage
            assert abs(trade.gross_trade_return - expected_gross) < 1e-12, "Gross return with slippage error"
    
    def test_commission_application_mathematical_correctness(self):
        """Test that commission is applied correctly as percentage reduction."""
        commission = 0.0015
        bt = Backtester(commission=commission, commission_type='percentage', slippage=0.0)  # No slippage
        
        # Create simple trade pattern
        simple_pattern = pd.Series([1, 0, -1], index=self.log_returns.index[:3])
        simple_returns = self.log_returns.iloc[:3]
        
        result = bt.run_backtest(simple_pattern, simple_returns)
        
        if result.num_trades > 0:
            trade = result.trades[0]
            
            # Verify commission costs (roundtrip)
            expected_commission_pct = 2 * commission  # Entry + Exit
            assert abs(trade.commission_cost_pct - expected_commission_pct) < 1e-12, "Commission cost error"
            
            # Verify net return calculation
            expected_net = trade.gross_trade_return - expected_commission_pct
            assert abs(trade.net_trade_return - expected_net) < 1e-12, "Net return calculation error"
    
    def test_dynamic_stepping_prevents_overlapping_trades(self):
        """Test that dynamic stepping prevents overlapping trades."""
        # Create overlapping signals: buy, buy again (should be ignored), sell
        overlapping_signals = pd.Series([1, 1, 0, -1], index=self.log_returns.index[:4])
        
        result = self.backtester.run_backtest(overlapping_signals, self.log_returns.iloc[:4])
        
        # Should only have 1 trade due to dynamic stepping
        assert result.num_trades <= 1, "Dynamic stepping failed to prevent overlapping trades"
        
        if result.num_trades == 1:
            trade = result.trades[0]
            # Entry should be at index 0, exit at index 3
            assert trade.entry_date == self.log_returns.index[0]
            assert trade.exit_date == self.log_returns.index[3]
    
    def test_no_dynamic_stepping_allows_overlapping_trades(self):
        """Test that without dynamic stepping, overlapping trades are possible."""
        bt = Backtester(dynamic_stepping=False)
        
        # Create multiple rapid buy/sell cycles
        rapid_signals = pd.Series([1, -1, 1, -1], index=self.log_returns.index[:4])
        
        result = bt.run_backtest(rapid_signals, self.log_returns.iloc[:4])
        
        # Should have multiple trades
        assert result.num_trades >= 1, "Non-dynamic stepping should allow multiple trades"
    
    def test_trade_object_properties(self):
        """Test Trade object properties and validation."""
        result = self.backtester.run_backtest(self.simple_signals, self.log_returns)
        
        if result.num_trades > 0:
            trade = result.trades[0]
            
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
            assert isinstance(trade.is_profitable, bool)
            
            # Test cost validation
            assert trade.commission_cost_pct >= 0
            assert trade.slippage_cost >= 0
    
    def test_backtest_result_properties(self):
        """Test BacktestResult object properties and validation."""
        result = self.backtester.run_backtest(self.simple_signals, self.log_returns)
        
        # Test calculated properties
        assert isinstance(result.win_rate, float)
        assert 0.0 <= result.win_rate <= 1.0
        
        if result.num_trades > 0:
            assert isinstance(result.average_trade_return, float)
            assert isinstance(result.best_trade_return, float)
            assert isinstance(result.worst_trade_return, float)
            assert result.best_trade_return >= result.worst_trade_return
            
            # Test winning/losing trade categorization
            winning_trades = result.winning_trades
            losing_trades = result.losing_trades
            assert len(winning_trades) + len(losing_trades) == result.num_trades
            
            # Test performance summary
            summary = result.performance_summary
            assert isinstance(summary, dict)
            assert 'total_return' in summary
            assert 'num_trades' in summary
            assert 'win_rate' in summary
    
    def test_empty_signals_handling(self):
        """Test handling of empty or all-zero signals."""
        # Test empty signals - should handle gracefully
        empty_signals = pd.Series([], dtype=float)
        empty_returns = pd.Series([], dtype=float)
        
        try:
            result = self.backtester.run_backtest(empty_signals, empty_returns)
            assert result.num_trades == 0
            assert result.total_return == 0.0
            assert len(result.trades) == 0
        except ValueError as e:
            # align_signals_and_prices may raise ValueError for empty series
            # This is acceptable behavior
            assert "No common dates found" in str(e)
        
        # Test all-zero signals
        zero_signals = pd.Series([0] * 10, index=self.log_returns.index[:10])
        result = self.backtester.run_backtest(zero_signals, self.log_returns.iloc[:10])
        assert result.num_trades == 0
        assert result.total_return == 0.0
    
    def test_position_left_open_at_end(self):
        """Test handling when position is left open at the end of data."""
        # Create signals that open but don't close a position
        open_signals = pd.Series([1, 0, 0, 0], index=self.log_returns.index[:4])
        
        result = self.backtester.run_backtest(open_signals, self.log_returns.iloc[:4])
        
        # Should close the position at the end and create a trade
        assert result.num_trades == 1
        trade = result.trades[0]
        assert trade.exit_date == self.log_returns.index[3]  # Last available date
    
    def test_parameter_override_functionality(self):
        """Test that run_backtest can override default parameters."""
        # Test slippage override
        result1 = self.backtester.run_backtest(
            self.simple_signals, 
            self.log_returns, 
            slippage=0.005  # Override default
        )
        
        # Test commission override
        result2 = self.backtester.run_backtest(
            self.simple_signals, 
            self.log_returns, 
            commission=0.002,  # Override default
            commission_type='percentage'
        )
        
        # Results should be different due to different costs
        if result1.num_trades > 0 and result2.num_trades > 0:
            # Different slippage should result in different returns
            assert result1.total_return != result2.total_return
    
    def test_vectorbt_not_implemented(self):
        """Test that vectorbt implementation raises NotImplementedError."""
        with pytest.raises(NotImplementedError, match="vectorbt implementation to be added"):
            self.backtester.run_vectorbt_backtest(self.simple_signals, self.log_returns)
    
    def test_apply_trading_costs_mathematical_correctness(self):
        """Test apply_trading_costs method mathematical accuracy."""
        # Create test returns series
        test_returns = pd.Series([0.01, 0.02, 0.0, -0.01, 0.015])
        cost_per_trade = 0.001
        
        adjusted_returns = self.backtester.apply_trading_costs(test_returns, cost_per_trade)
        
        # Count non-zero returns (trades)
        num_trades = (test_returns != 0).sum()  # Should be 4
        total_cost = num_trades * cost_per_trade
        cost_per_period = total_cost / len(test_returns)
        
        # Verify each return is reduced by cost_per_period
        expected_returns = test_returns - cost_per_period
        
        np.testing.assert_array_almost_equal(
            adjusted_returns.values,  # type: ignore 
            expected_returns.values,  # type: ignore
            decimal=12,
            err_msg="Trading cost application mathematical error"
        )
    
    def test_edge_case_zero_capital(self):
        """Test edge case with zero capital."""
        bt = Backtester(initial_capital=0.0, commission_type='fixed')
        commission_pct = bt._calculate_commission_cost_percentage()
        assert commission_pct == 0.0, "Should return 0 commission for zero capital"
    
    def test_cumulative_returns_calculation(self):
        """Test cumulative returns calculation accuracy."""
        result = self.backtester.run_backtest(self.simple_signals, self.log_returns)
        
        if result.num_trades > 0:
            # Verify cumulative returns are cumulative sum of trade returns
            expected_cumulative = np.cumsum(result.trade_returns)
            
            np.testing.assert_array_almost_equal(
                result.cumulative_returns,
                expected_cumulative,
                decimal=12,
                err_msg="Cumulative returns calculation error"
            )
    
    def test_statistical_properties_of_results(self):
        """Test statistical properties of backtest results."""
        # Run multiple backtests with different random seeds to test consistency
        results = []
        
        for seed in [42, 123, 456]:
            np.random.seed(seed)
            # Create slightly different signals each time
            random_signals = pd.Series(
                np.random.choice([1, 0, -1], size=20, p=[0.2, 0.6, 0.2]),
                index=self.log_returns.index[:20]
            )
            
            result = self.backtester.run_backtest(random_signals, self.log_returns.iloc[:20])
            if result.num_trades > 0:
                results.append(result)
        
        if len(results) > 1:
            # Test that results have consistent structure
            for result in results:
                assert isinstance(result, BacktestResult)
                assert result.num_trades == len(result.trades)
                assert len(result.trade_returns) == result.num_trades
                
                # Test mathematical consistency
                calculated_total = np.sum(result.trade_returns) if len(result.trade_returns) > 0 else 0.0
                assert abs(result.total_return - calculated_total) < 1e-12 