"""
Backtesting Module

Enhanced backtesting engine with dynamic stepping working with logarithmic differences.
All inputs are treated as log returns, not raw prices.
Commission costs are calculated based on estimated trade size as percentage of initial capital.
"""

from typing import Dict, Any, Optional, Union, Callable
import pandas as pd
import numpy as np

from ..preprocessing import align_signals_and_prices
from .result_types.backtest_results import BacktestResult, Trade

# Note: vectorbt import will be added when the package is installed
# import vectorbt as vbt


class Backtester:
    """Enhanced backtesting engine working with logarithmic differences"""
    
    def __init__(
        self, 
        initial_capital: float = 10000.0,
        estimated_trade_size_pct: float = 0.10,  # 10% of capital per trade
        slippage: float = 0.001,
        commission: float = 0.001,
        commission_type: str = 'percentage',
        fixed_cost_per_trade: float = 5.0,
        dynamic_stepping: bool = True
    ):
        """
        Initialize the Backtester with enhanced cost modeling and dynamic stepping.
        
        Args:
            initial_capital: Starting capital amount
            estimated_trade_size_pct: Estimated trade size as percentage of capital (for commission calculation)
            slippage: Slippage percentage per trade side
            commission: Commission rate (percentage) or fixed cost per trade
            commission_type: 'percentage' or 'fixed'
            fixed_cost_per_trade: Fixed dollar cost per trade (if commission_type='fixed')
            dynamic_stepping: If True, prevents new entries while a position is active
        """
        self.initial_capital = initial_capital
        self.estimated_trade_size_pct = estimated_trade_size_pct
        self.slippage = slippage
        self.commission = commission
        self.commission_type = commission_type
        self.fixed_cost_per_trade = fixed_cost_per_trade
        self.dynamic_stepping = dynamic_stepping
    
    def _calculate_commission_cost_percentage(self) -> float:
        """
        Calculate commission cost as percentage of trade return to subtract
        
        Uses estimated trade size to determine what percentage of each trade
        is lost to commissions.
        
        Returns:
            Commission cost as percentage to subtract from log returns
        """
        # Estimated trade value
        estimated_trade_value = self.initial_capital * self.estimated_trade_size_pct
        
        if self.commission_type == 'percentage':
            # Commission = commission_rate * trade_value
            # Percentage of trade lost = commission_rate (NOT multiplied by trade value!)
            return self.commission
        elif self.commission_type == 'fixed':
            # Commission = fixed_cost_per_trade
            # Percentage of trade lost = fixed_cost / trade_value
            if estimated_trade_value > 0:
                return self.fixed_cost_per_trade / estimated_trade_value
            else:
                return 0.0
        else:
            raise ValueError(f"Unknown commission_type: {self.commission_type}")
    
    def run_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        slippage: Optional[float] = None,
        commission: Optional[float] = None,
        commission_type: Optional[str] = None,
    ) -> BacktestResult:
        """
        Enhanced backtest working with logarithmic differences
        
        Args:
            signals: Trading signals (1 for buy, -1 for sell, 0 for hold)
            log_returns: Log return series for the asset
            slippage: Override default slippage (applied only at entry/exit points)
            commission: Override default commission
            commission_type: Override default commission type
            exit_logic: Optional custom exit logic function
            
        Returns:
            BacktestResult with comprehensive backtest results
        """
        # Use instance defaults if not provided
        slippage = slippage if slippage is not None else self.slippage
        commission = commission if commission is not None else self.commission
        commission_type = commission_type if commission_type is not None else self.commission_type
        
        # Align signals and log returns
        aligned_signals, aligned_log_returns = align_signals_and_prices(signals, log_returns)
        
        # Run enhanced backtest with dynamic stepping
        # NOTE: Slippage is now applied directly at entry/exit points, not pre-processed
        if self.dynamic_stepping:
            results = self._dynamic_stepping_backtest(
                aligned_signals, aligned_log_returns, commission_type, slippage
            )
        else:
            results = self._simple_backtest(aligned_signals, aligned_log_returns, commission, slippage)
        
        return results
    
    def _dynamic_stepping_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        commission_type: str,
        slippage: float
    ) -> BacktestResult:
        """
        Enhanced backtest with trade-based dynamic stepping using logarithmic differences
        
        Dynamic stepping means: ignore new entry signals while a position is active.
        This prevents overlapping trades and lookahead bias in a natural way.
        
        Returns are accumulated normally during holding periods without additional costs.
        Costs (slippage + commission) are only applied at actual entry/exit points.
        """
        position_active = False
        
        trade_returns = []
        trades = []
        
        entry_date = None
        entry_cumulative = 0.0
        
        # Calculate commission cost percentage once
        commission_cost_pct = self._calculate_commission_cost_percentage()
        
        for current_date, current_log_return in log_returns.items():
            current_signal = signals.get(current_date, 0.0)
            
            # Exit logic (close position) - always processed immediately
            if current_signal < 0 and position_active:
                # Apply slippage to exit return (slippage cost reduces the exit return)
                exit_return_with_slippage = current_log_return - slippage
                
                # Calculate trade return including current period with slippage
                trade_return = entry_cumulative + exit_return_with_slippage
                
                # Apply commission cost as percentage reduction (roundtrip = entry + exit)
                total_commission_pct = 2 * commission_cost_pct  # Entry + Exit
                net_trade_return = trade_return - total_commission_pct
                
                trade_returns.append(net_trade_return)
                
                trades.append(Trade(
                    entry_date=entry_date,  # type: ignore
                    exit_date=current_date,  # type: ignore
                    gross_trade_return=trade_return,
                    commission_cost_pct=total_commission_pct,
                    slippage_cost=2 * slippage,  # Entry + Exit slippage
                    net_trade_return=net_trade_return
                ))
                
                position_active = False
                entry_cumulative = 0.0
                entry_date = None
            
            # Entry logic (open position) - only if no position is active
            elif current_signal > 0 and not position_active:
                # Apply slippage to entry return (slippage cost reduces the entry return)
                entry_return_with_slippage = current_log_return - slippage
                
                # Start accumulating returns with slippage applied to entry
                entry_cumulative = entry_return_with_slippage
                position_active = True
                entry_date = current_date
            
            # Continue holding position - accumulate returns with NO additional costs
            elif position_active:
                # Accumulate returns while holding position (no slippage or commission during holding)
                entry_cumulative += current_log_return
                
                # Dynamic stepping effect: ignore any new entry signals while position is active
                # (This happens automatically since we only check entry signals when not position_active)
            
            # else: No position, no signal - do nothing (no need to track zeros)
        
        # Close any remaining position at the end
        if position_active:
            final_date = log_returns.index[-1]
            
            # Apply slippage to final exit (market close)
            final_return_with_slippage = -slippage  # Only exit slippage, no market return
            
            # Apply commission cost
            total_commission_pct = 2 * commission_cost_pct  # Entry + Exit
            final_trade_return = entry_cumulative + final_return_with_slippage - total_commission_pct
            
            trade_returns.append(final_trade_return)
            
            trades.append(Trade(
                entry_date=entry_date,  # type: ignore
                exit_date=final_date,  # type: ignore
                gross_trade_return=entry_cumulative + final_return_with_slippage,
                commission_cost_pct=total_commission_pct,
                slippage_cost=2 * slippage,  # Entry + Exit slippage
                net_trade_return=final_trade_return
            ))
        
        # Calculate performance metrics
        trade_returns_array = np.array(trade_returns)
        total_return = np.sum(trade_returns_array) if len(trade_returns_array) > 0 else 0.0
        cumulative_returns = np.cumsum(trade_returns_array) if len(trade_returns_array) > 0 else np.array([])
        total_commission_costs = len(trades) * 2 * commission_cost_pct  # Total commission percentage
        total_slippage_costs = len(trades) * 2 * slippage  # Total slippage costs
        
        return BacktestResult(
            total_return=total_return,
            trade_returns=trade_returns_array,
            cumulative_returns=cumulative_returns,
            trades=trades,
            num_trades=len(trades),
            total_commission_costs=total_commission_costs,
            total_slippage_costs=total_slippage_costs,
            commission_cost_per_trade_pct=2 * commission_cost_pct,
            slippage_cost_per_trade=2 * slippage,
            commission_type=commission_type,
            dynamic_stepping_used=self.dynamic_stepping,
            pl_array=trade_returns_array  # For LSM compatibility
        )
    
    def apply_trading_costs(
        self, 
        returns: pd.Series, 
        cost_per_trade: float
    ) -> pd.Series:
        """
        Applies trading costs to log returns series
        
        Args:
            returns: Series of log returns
            cost_per_trade: Cost per trade as log return
            
        Returns:
            Series of returns adjusted for trading costs
        """
        # Count number of trades (non-zero returns)
        trades = (returns != 0).sum()
        
        # Apply cost per trade
        total_cost = trades * cost_per_trade
        adjusted_returns = returns.copy()
        
        # Distribute cost across all trading periods
        if trades > 0:
            cost_per_period = total_cost / len(returns)
            adjusted_returns = returns - cost_per_period
            
        return adjusted_returns
    
    def _simple_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        commission: float,
        slippage: float
    ) -> BacktestResult:
        """
        Simple backtesting implementation using logarithmic differences
        Slippage is applied only at actual entry/exit points.
        """
        position_active = False
        
        trade_returns = []
        trades = []
        
        entry_date = None
        entry_cumulative = 0.0
        
        # Calculate commission cost percentage once
        commission_cost_pct = self._calculate_commission_cost_percentage()

        for date in log_returns.index:
            signal = signals.get(date, 0.0)
            current_log_return = log_returns.at[date]

            # Exit/Sell event (close position)
            if signal < 0 and position_active:
                # Apply slippage to exit return
                exit_return_with_slippage = current_log_return - slippage
                
                # Complete the trade
                trade_return = entry_cumulative + exit_return_with_slippage
                
                # Apply commission cost (roundtrip)
                total_commission_pct = 2 * commission_cost_pct
                net_trade_return = trade_return - total_commission_pct
                
                trade_returns.append(net_trade_return)
                
                trades.append(Trade(
                    entry_date=entry_date,  # type: ignore
                    exit_date=date,  # type: ignore
                    gross_trade_return=trade_return,
                    commission_cost_pct=total_commission_pct,
                    slippage_cost=2 * slippage,  # Entry + Exit slippage
                    net_trade_return=net_trade_return
                ))
                
                position_active = False
                entry_cumulative = 0.0
                entry_date = None

            # Entry/Buy event (open position) 
            elif signal > 0 and not position_active:
                # Apply slippage to entry return
                entry_return_with_slippage = current_log_return - slippage
                
                # Start new position
                entry_cumulative = entry_return_with_slippage
                position_active = True
                entry_date = date

            # Continue holding position
            elif position_active:
                # Accumulate returns while holding position (no slippage during holding)
                entry_cumulative += current_log_return
            else:
                # No position
                pass

        # If position is still open, close it
        if position_active:
            # Apply slippage to final exit
            final_return_with_slippage = -slippage  # Only exit slippage, no market return
            
            total_commission_pct = 2 * commission_cost_pct
            final_trade_return = entry_cumulative + final_return_with_slippage - total_commission_pct
            trade_returns.append(final_trade_return)
            
            trades.append(Trade(
                entry_date=entry_date,  # type: ignore
                exit_date=log_returns.index[-1],  # type: ignore
                gross_trade_return=entry_cumulative + final_return_with_slippage,
                commission_cost_pct=total_commission_pct,
                slippage_cost=2 * slippage,  # Entry + Exit slippage
                net_trade_return=final_trade_return
            ))

        # Calculate results
        trade_returns_array = np.array(trade_returns)
        cumulative_returns = np.cumsum(trade_returns_array)
        total_return = np.sum(trade_returns_array) if len(trade_returns_array) > 0 else 0.0
        total_slippage_costs = len(trades) * 2 * slippage  # Total slippage costs
        
        return BacktestResult(
            total_return=total_return,
            trade_returns=trade_returns_array,
            cumulative_returns=cumulative_returns,
            trades=trades,
            num_trades=len(trades),
            total_commission_costs=len(trades) * 2 * commission_cost_pct,
            total_slippage_costs=total_slippage_costs,
            commission_cost_per_trade_pct=2 * commission_cost_pct,
            slippage_cost_per_trade=2 * slippage,
            commission_type=self.commission_type,
            dynamic_stepping_used=self.dynamic_stepping,
            pl_array=trade_returns_array  # For LSM compatibility
        )
    
    def run_vectorbt_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series
    ) -> Dict[str, Any]:
        """
        Run backtest using vectorbt (to be implemented when vectorbt is available)
        """
        raise NotImplementedError(
            "vectorbt implementation to be added when package is installed. "
            "Use run_backtest() for basic functionality."
        ) 