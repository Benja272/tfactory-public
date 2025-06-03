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
        
        # Ensure signals and prices are aligned
        from .preprocessing import align_signals_and_prices
        aligned_signals, aligned_prices = align_signals_and_prices(signals, prices)
        
        # Apply slippage to prices
        adjusted_prices = self._apply_slippage(aligned_prices, aligned_signals, slippage)
        
        # Calculate basic returns (this is a simplified version)
        # In a full implementation, this would use vectorbt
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
        Simple backtesting implementation (placeholder for vectorbt)
        
        This is a basic implementation. In Phase 1, this should be replaced
        with proper vectorbt integration once the library is installed.
        """
        # Initialize tracking variables
        position = 0
        cash = self.initial_capital
        equity_curve = []
        trades = []
        
        for date, signal in signals.items():
            current_price = prices.at[date]
            
            # Calculate current equity
            current_equity = cash + (position * current_price)
            equity_curve.append(current_equity)
            
            # Execute trades based on signals
            if signal != 0 and signal != position:
                # Calculate trade size (simple: use all available capital)
                if signal > 0:  # Buy signal
                    if cash > 0:
                        shares_to_buy = cash / current_price
                        cost = shares_to_buy * current_price * (1 + commission)
                        if cost <= cash:
                            position += shares_to_buy
                            cash -= cost
                            trades.append({
                                'date': date,
                                'action': 'buy',
                                'shares': shares_to_buy,
                                'price': current_price,
                                'cost': cost
                            })
                
                elif signal < 0:  # Sell signal
                    if position > 0:
                        proceeds = position * current_price * (1 - commission)
                        cash += proceeds
                        trades.append({
                            'date': date,
                            'action': 'sell',
                            'shares': position,
                            'price': current_price,
                            'proceeds': proceeds
                        })
                        position = 0
        
        # Create results dictionary
        equity_series = pd.Series(equity_curve, index=signals.index)
        
        results = {
            'equity_curve': equity_series,
            'final_equity': equity_series.values[-1],
            'total_return': (equity_series.values[-1] / self.initial_capital) - 1,
            'trades': trades,
            'num_trades': len(trades),
            'initial_capital': self.initial_capital,
            'slippage_used': self.slippage,
            'commission_used': self.commission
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