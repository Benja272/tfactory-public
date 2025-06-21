"""
Backtesting Module

Enhanced backtesting engine with dynamic stepping working with logarithmic differences.
All inputs are treated as log returns, not raw prices.
Commission costs are calculated based on estimated trade size as percentage of initial capital.
"""

from typing import Dict, Any, Optional, Union, Callable
import pandas as pd
import numpy as np

from .preprocessing import align_signals_and_prices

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
        dynamic_stepping: bool = True,
        lookahead_period: int = 1
    ):
        """
        Initialize the Enhanced Backtester for logarithmic differences
        
        Args:
            initial_capital: Initial capital for commission calculations
            estimated_trade_size_pct: Estimated trade size as percentage of capital (e.g., 0.10 for 10%)
            slippage: Slippage as log return cost (e.g., 0.001 for 0.1% log cost)
            commission: Commission rate (percentage of trade value or fixed cost basis)
            commission_type: 'percentage' or 'fixed' commission structure
            fixed_cost_per_trade: Fixed cost per trade in currency units
            dynamic_stepping: Enable dynamic stepping for lookahead prevention
            lookahead_period: Bars to skip ahead after entry (LA parameter)
        """
        self.initial_capital = initial_capital
        self.estimated_trade_size_pct = estimated_trade_size_pct
        self.slippage = slippage
        self.commission = commission
        self.commission_type = commission_type
        self.fixed_cost_per_trade = fixed_cost_per_trade
        self.dynamic_stepping = dynamic_stepping
        self.lookahead_period = lookahead_period
    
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
        exit_logic: Optional[Callable] = None
    ) -> Dict[str, Any]:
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
            Dictionary with comprehensive backtest results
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
            results = self._simple_backtest(aligned_signals, aligned_log_returns, commission, commission_type, slippage)
        
        return results
    
    def _dynamic_stepping_backtest(
        self,
        signals: pd.Series,
        log_returns: pd.Series,
        commission_type: str,
        slippage: float
    ) -> Dict[str, Any]:
        """
        Enhanced backtest with dynamic stepping using logarithmic differences
        
        After entry signal at bar t, skip ahead by lookahead_period LA before checking for next entry.
        Works purely with log returns and cumulative returns.
        Commission costs are subtracted as percentages from trade returns.
        Slippage is applied only at actual entry/exit points.
        """
        position_active = False
        
        trade_returns = []
        strategy_returns = []
        trades = []
        
        # Convert to list for easier indexing
        return_index = list(log_returns.index)
        n_bars = len(return_index)
        
        entry_date = None
        entry_cumulative = 0.0
        i = 0  # Current bar index
        
        # Calculate commission cost percentage once
        commission_cost_pct = self._calculate_commission_cost_percentage()
        
        while i < n_bars:
            current_date = return_index[i]
            current_log_return = log_returns.at[current_date]
            current_signal = signals.get(current_date, 0.0)
            
            # Exit logic (close position)
            if current_signal < 0 and position_active:
                # Apply slippage to exit return (slippage cost reduces the exit return)
                exit_return_with_slippage = current_log_return - slippage
                
                # Calculate trade return including current period with slippage
                trade_return = entry_cumulative + exit_return_with_slippage
                
                # Apply commission cost as percentage reduction (roundtrip = entry + exit)
                total_commission_pct = 2 * commission_cost_pct  # Entry + Exit
                net_trade_return = trade_return - total_commission_pct
                
                trade_returns.append(net_trade_return)
                
                trades.append({
                    'entry_date': entry_date,
                    'exit_date': current_date,
                    'gross_trade_return': trade_return,
                    'commission_cost_pct': total_commission_pct,
                    'slippage_cost': 2 * slippage,  # Entry + Exit slippage
                    'net_trade_return': net_trade_return,
                    'entry_index': i,
                    'exit_index': i
                })
                
                # Add trade return to strategy returns
                strategy_returns.append(net_trade_return)
                
                position_active = False
                entry_cumulative = 0.0
                entry_date = None
                
                # Dynamic stepping: skip ahead after exit
                if self.dynamic_stepping:
                    i += self.lookahead_period
                    continue
            
            # Entry logic (open position)
            elif current_signal > 0 and not position_active:
                # Apply slippage to entry return (slippage cost reduces the entry return)
                entry_return_with_slippage = current_log_return - slippage
                
                # Start accumulating returns with slippage applied to entry
                entry_cumulative = entry_return_with_slippage
                position_active = True
                entry_date = current_date
                
                # Dynamic stepping: skip ahead after entry to prevent overlapping data
                if self.dynamic_stepping:
                    i += self.lookahead_period
                    continue
            
            # Continue holding position
            elif position_active:
                # Accumulate returns while holding position (no slippage during holding)
                entry_cumulative += current_log_return
                strategy_returns.append(0.0)  # No completed trade this period
            else:
                # No position, no return
                strategy_returns.append(0.0)
            
            i += 1
        
        # Close any remaining position at the end
        if position_active:
            final_date = return_index[-1]
            
            # Apply slippage to final exit (market close)
            final_return_with_slippage = -slippage  # Only exit slippage, no market return
            
            # Apply commission cost
            total_commission_pct = 2 * commission_cost_pct  # Entry + Exit
            final_trade_return = entry_cumulative + final_return_with_slippage - total_commission_pct
            
            trade_returns.append(final_trade_return)
            
            trades.append({
                'entry_date': entry_date,
                'exit_date': final_date,
                'gross_trade_return': entry_cumulative + final_return_with_slippage,
                'commission_cost_pct': total_commission_pct,
                'slippage_cost': 2 * slippage,  # Entry + Exit slippage
                'net_trade_return': final_trade_return,
                'entry_index': len(return_index) - 1,
                'exit_index': len(return_index) - 1
            })
            
            strategy_returns.append(final_trade_return)
        
        # Calculate cumulative returns
        cumulative_returns = np.cumsum(strategy_returns)
        total_return = cumulative_returns[-1] if cumulative_returns.size > 0 else 0.0
        total_commission_costs = len(trades) * 2 * commission_cost_pct  # Total commission percentage
        total_slippage_costs = len(trades) * 2 * slippage  # Total slippage costs
        
        return {
            'total_return': total_return,
            'trade_returns': np.array(trade_returns),
            'strategy_returns': np.array(strategy_returns),
            'cumulative_returns': cumulative_returns,
            'trades': trades,
            'num_trades': len(trades),
            'total_commission_costs': total_commission_costs,
            'total_slippage_costs': total_slippage_costs,
            'commission_cost_per_trade_pct': 2 * commission_cost_pct,
            'slippage_cost_per_trade': 2 * slippage,
            'commission_type': commission_type,
            'dynamic_stepping_used': self.dynamic_stepping,
            'lookahead_period': self.lookahead_period,
            'pl_array': np.array(trade_returns)  # For LSM compatibility
        }
    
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
        commission_type: str,
        slippage: float
    ) -> Dict[str, Any]:
        """
        Simple backtesting implementation using logarithmic differences
        Slippage is applied only at actual entry/exit points.
        """
        position_active = False
        
        trade_returns = []
        strategy_returns = []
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
                strategy_returns.append(net_trade_return)
                
                trades.append({
                    'entry_date': entry_date,
                    'exit_date': date,
                    'gross_trade_return': trade_return,
                    'commission_cost_pct': total_commission_pct,
                    'slippage_cost': 2 * slippage,  # Entry + Exit slippage
                    'net_trade_return': net_trade_return
                })
                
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
                strategy_returns.append(0.0)  # No completed trade yet

            # Continue holding position
            elif position_active:
                # Accumulate returns while holding position (no slippage during holding)
                entry_cumulative += current_log_return
                strategy_returns.append(0.0)  # No completed trade yet
            else:
                strategy_returns.append(0.0)  # No position

        # If position is still open, close it
        if position_active:
            # Apply slippage to final exit
            final_return_with_slippage = -slippage  # Only exit slippage, no market return
            
            total_commission_pct = 2 * commission_cost_pct
            final_trade_return = entry_cumulative + final_return_with_slippage - total_commission_pct
            trade_returns.append(final_trade_return)
            strategy_returns.append(final_trade_return)
            
            trades.append({
                'entry_date': entry_date,
                'exit_date': log_returns.index[-1],
                'gross_trade_return': entry_cumulative + final_return_with_slippage,
                'commission_cost_pct': total_commission_pct,
                'slippage_cost': 2 * slippage,  # Entry + Exit slippage
                'net_trade_return': final_trade_return
            })

        # Calculate results
        strategy_returns_array = np.array(strategy_returns)
        cumulative_returns = np.cumsum(strategy_returns_array)
        total_return = cumulative_returns[-1] if cumulative_returns.size > 0 else 0.0
        total_slippage_costs = len(trades) * 2 * slippage  # Total slippage costs
        
        results = {
            'total_return': total_return,
            'trade_returns': np.array(trade_returns),
            'strategy_returns': strategy_returns_array,
            'cumulative_returns': cumulative_returns,
            'trades': trades,
            'num_trades': len(trades),
            'total_commission_costs': len(trades) * 2 * commission_cost_pct,
            'total_slippage_costs': total_slippage_costs,
            'commission_cost_per_trade_pct': 2 * commission_cost_pct,
            'slippage_cost_per_trade': 2 * slippage,
            'slippage_used': slippage,
            'commission_used': commission,
            'pl_array': np.array(trade_returns)  # For LSM compatibility
        }
        
        return results
    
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