"""
Backtesting Module

Basic backtesting engine using vectorbt with integrated trading costs.
"""

from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
# Note: vectorbt import will be added when the package is installed
# import vectorbt as vbt


class Backtester:
    """Vectorized backtesting engine using vectorbt"""
    
    def __init__(
        self, 
        initial_capital: float = 10000.0,
        slippage: float = 0.001,
        commission: float = 0.001
    ):
        """
        Initialize the Backtester
        
        Args:
            initial_capital: Starting capital for backtesting
            slippage: Slippage percentage (e.g., 0.001 for 0.1%)
            commission: Commission percentage per trade
        """
        self.initial_capital = initial_capital
        self.slippage = slippage
        self.commission = commission
    
    def run_backtest(
        self,
        signals: pd.Series,
        prices: pd.Series,
        slippage: Optional[float] = None,
        commission: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Runs backtest with costs included
        
        Args:
            signals: Trading signals (1 for buy, -1 for sell, 0 for hold)
            prices: Price series for the asset
            slippage: Override default slippage
            commission: Override default commission
            
        Returns:
            Dictionary with backtest results
        """
        # Use instance defaults if not provided
        slippage = slippage if slippage is not None else self.slippage
        commission = commission if commission is not None else self.commission
        
        # Align signals and prices using preprocessing function
        from .preprocessing import align_signals_and_prices
        aligned_signals, aligned_prices = align_signals_and_prices(signals, prices)
        
        # Apply slippage to prices
        adjusted_prices = self._apply_slippage(aligned_prices, aligned_signals, slippage)
        
        # Calculate basic returns
        results = self._simple_backtest(aligned_signals, adjusted_prices, commission)
        
        return results
    
    def _apply_slippage(
        self,
        prices: pd.Series,
        signals: pd.Series,
        slippage: float
    ) -> pd.Series:
        """
        Apply slippage to execution prices based on signal direction
        
        Args:
            prices: Original price series
            signals: Trading signals (1=buy, -1=sell, 0=hold)
            slippage: Slippage percentage (e.g., 0.001 for 0.1%)
            
        Returns:
            Price series adjusted for slippage
            
        Note:
            - Buy signals: pay higher price (price * (1 + slippage))
            - Sell signals: receive lower price (price * (1 - slippage))
            - Hold signals: no slippage adjustment
        """
        adjusted_prices = prices.copy()
        
        # Buy signals: pay higher price (add slippage)
        buy_mask = signals > 0
        adjusted_prices.loc[buy_mask] = prices.loc[buy_mask] * (1 + slippage)
        
        # Sell signals: receive lower price (subtract slippage)
        sell_mask = signals < 0
        adjusted_prices.loc[sell_mask] = prices.loc[sell_mask] * (1 - slippage)
        
        return adjusted_prices
    
    def apply_trading_costs(
        self, 
        returns: pd.Series, 
        cost_per_trade: float
    ) -> pd.Series:
        """
        Applies trading costs to returns series
        
        Args:
            returns: Series of returns
            cost_per_trade: Cost per trade (e.g., 0.001 for 0.1%)
            
        Returns:
            Series of returns adjusted for trading costs
            
        Note:
            This method applies a flat cost per trade. For more accurate
            cost modeling, use the integrated commission handling in run_backtest().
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
        prices: pd.Series,
        commission: float
    ) -> Dict[str, Any]:
        """
        Simple backtesting implementation that generates a P/L array.
        
        This is a basic implementation that handles long-only strategies based on
        trading signals (1 for entry, -1 for exit, 0 for hold).
        """
        initial_capital = self.initial_capital
        cash = initial_capital
        position_shares = 0.0
        
        pl_array = []
        equity_curve: list[float] = []
        trades = []
        
        # Signals are already position changes from strategy
        # No need to take diff() again
        trade_events = signals.fillna(0).astype(float)
        
        entry_price = 0.0
        entry_date = None

        for date in prices.index:
            event = trade_events.get(date, 0.0)
            current_price = prices.at[date]

            # Exit/Sell event (close position)
            if event < 0 and position_shares > 0:
                proceeds = position_shares * current_price * (1 - commission)
                # Simple P/L calculation - commission already applied to cash flows
                pnl = proceeds - (entry_price * position_shares)
                
                cash += proceeds
                pl_array.append(pnl)
                trades.append({
                    'exit_date': date,
                    'exit_price': current_price,
                    'pnl': pnl,
                    'entry_date': entry_date,
                    'entry_price': entry_price,
                    'shares': position_shares
                })
                position_shares = 0.0
                entry_price = 0.0
                entry_date = None

            # Entry/Buy event (open position) 
            if event > 0 and position_shares == 0:
                if cash > 0:
                    shares_to_buy = cash / current_price
                    cost = shares_to_buy * current_price
                    if cost <= cash:
                        position_shares = shares_to_buy
                        cash -= cost * (1 + commission)  # Apply commission on buy
                        entry_price = current_price
                        entry_date = date

            equity = cash + (position_shares * current_price)
            equity_curve.append(equity)

        # If position is still open, close it at the last price
        if position_shares > 0:
            last_price = prices.iloc[-1]
            proceeds = position_shares * last_price * (1 - commission)
            pnl = proceeds - (entry_price * position_shares)  # No double commission
            cash += proceeds
            pl_array.append(pnl)
            trades.append({
                'exit_date': prices.index[-1],
                'exit_price': last_price,
                'pnl': pnl,
                'entry_date': entry_date,
                'entry_price': entry_price,
                'shares': position_shares
            })
            position_shares = 0.0
            equity_curve[-1] = cash

        equity_series = pd.Series(equity_curve, index=prices.index)
        
        final_equity = equity_series.iloc[-1] if not equity_series.empty else float(initial_capital)
        initial_capital_float = float(self.initial_capital)
        
        results = {
            'equity_curve': equity_series,
            'final_equity': final_equity,
            'total_return': (final_equity / initial_capital_float) - 1 if initial_capital_float > 0 else 0.0,
            'trades': trades,
            'num_trades': len(trades),
            'initial_capital': self.initial_capital,
            'slippage_used': self.slippage,
            'commission_used': self.commission,
            'pl_array': np.array(pl_array)
        }
        
        return results
    
    def run_vectorbt_backtest(
        self,
        signals: pd.Series,
        prices: pd.Series
    ) -> Dict[str, Any]:
        """
        Run backtest using vectorbt (to be implemented when vectorbt is available)
        
        This method will contain the actual vectorbt implementation:
        
        # Example vectorbt code:
        # entries = signals > 0
        # exits = signals < 0
        # portfolio = vbt.Portfolio.from_signals(
        #     prices, 
        #     entries, 
        #     exits,
        #     init_cash=self.initial_capital,
        #     fees=self.commission,
        #     slippage=self.slippage
        # )
        # return portfolio.stats()
        """
        raise NotImplementedError(
            "vectorbt implementation to be added when package is installed. "
            "Use run_backtest() for basic functionality."
        ) 