"""
Strategies Module

This module defines the base Strategy class and concrete strategy implementations.
Strategies can be used by the backtester and optimizer.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import pandas as pd


class Strategy(ABC):
    """Abstract base class for all trading strategies."""

    def __init__(self, params: Dict[str, Any]):
        """
        Initializes the strategy with a dictionary of parameters.

        Args:
            params (Dict[str, Any]): Strategy-specific parameters.
        """
        self.params = params
        self.validate_params()

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generates trading signals based on the strategy's logic.

        Args:
            data (pd.DataFrame): DataFrame with at least 'Open', 'High', 'Low', 'Close' columns.

        Returns:
            pd.Series: A series of trading signals (1 for long, -1 for short, 0 for hold).
        """
        pass

    def validate_params(self):
        """
        Optional method to validate parameters upon initialization.
        Subclasses should override this for parameter checking.
        """
        pass


class MovingAverageCrossStrategy(Strategy):
    """
    A simple moving average (MA) crossover strategy.

    Parameters:
    - fast_window (int): The window size for the fast moving average.
    - slow_window (int): The window size for the slow moving average.
    """

    def validate_params(self):
        """Validates that fast and slow windows are present and correctly ordered."""
        required = ['fast_window', 'slow_window']
        for param in required:
            if param not in self.params:
                raise ValueError(f"Parameter '{param}' is missing for MovingAverageCrossStrategy.")

        if not isinstance(self.params['fast_window'], int) or not isinstance(self.params['slow_window'], int):
            raise TypeError("Moving average windows must be integers.")

        if self.params['fast_window'] >= self.params['slow_window']:
            raise ValueError("The 'fast_window' must be smaller than the 'slow_window'.")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generates signals based on the crossover of two moving averages.

        - Signal = 1: When fast MA crosses above slow MA (buy signal)
        - Signal = -1: When fast MA crosses below slow MA (sell signal)  
        - Signal = 0: No crossover

        Args:
            data (pd.DataFrame): DataFrame with a 'Close' column.

        Returns:
            pd.Series: A series of crossover signals (1, -1, or 0).
        """
        if 'Close' not in data.columns:
            raise ValueError("Input data must contain a 'Close' column.")

        prices = data['Close']
        fast_window = self.params['fast_window']
        slow_window = self.params['slow_window']

        fast_ma = prices.rolling(window=fast_window, min_periods=fast_window).mean()
        slow_ma = prices.rolling(window=slow_window, min_periods=slow_window).mean()

        # Generate direct crossover signals
        signals = pd.Series(0, index=data.index, name="signals")
        
        # Buy signal: fast MA crosses above slow MA
        golden_cross = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
        signals[golden_cross] = 1
        
        # Sell signal: fast MA crosses below slow MA
        death_cross = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
        signals[death_cross] = -1
        
        return signals


class BreakoutStrategy(Strategy):
    """
    A simple breakout strategy that uses High and Low prices.
    
    Parameters:
    - lookback_window (int): The window size for calculating rolling high/low.
    - breakout_threshold (float): Percentage threshold above/below rolling high/low for signal.
    """

    def validate_params(self):
        """Validates that lookback window and threshold are present and valid."""
        required = ['lookback_window', 'breakout_threshold']
        for param in required:
            if param not in self.params:
                raise ValueError(f"Parameter '{param}' is missing for BreakoutStrategy.")

        if not isinstance(self.params['lookback_window'], int) or self.params['lookback_window'] < 1:
            raise ValueError("'lookback_window' must be a positive integer.")

        if not isinstance(self.params['breakout_threshold'], (int, float)) or self.params['breakout_threshold'] <= 0:
            raise ValueError("'breakout_threshold' must be a positive number.")

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Generates signals based on breakouts above/below rolling high/low.

        - Signal = 1: Close breaks above rolling high + threshold (enter long)
        - Signal = -1: Close breaks below rolling low - threshold (exit long/enter short)
        - Signal = 0: No breakout detected.

        Args:
            data (pd.DataFrame): DataFrame with 'High', 'Low', and 'Close' columns.

        Returns:
            pd.Series: A series of trading signals (1, -1, or 0).
        """
        required_cols = ['High', 'Low', 'Close']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            raise ValueError(f"Input data must contain columns: {missing_cols}")

        lookback = self.params['lookback_window']
        threshold = self.params['breakout_threshold']

        # Calculate rolling high and low (shift by 1 to avoid look-ahead bias)
        rolling_high = data['High'].shift(1).rolling(window=lookback, min_periods=lookback).max()
        rolling_low = data['Low'].shift(1).rolling(window=lookback, min_periods=lookback).min()

        # Calculate breakout levels
        upper_breakout = rolling_high * (1 + threshold / 100)
        lower_breakout = rolling_low * (1 - threshold / 100)

        # Generate direct signals (not position states)
        signals = pd.Series(0, index=data.index, name="signals")
        
        # Long signal: Current close breaks above upper breakout
        long_condition = (data['Close'] > upper_breakout) & (data['Close'].shift(1) <= upper_breakout.shift(1))
        signals[long_condition] = 1
        
        # Short signal: Current close breaks below lower breakout
        short_condition = (data['Close'] < lower_breakout) & (data['Close'].shift(1) >= lower_breakout.shift(1))
        signals[short_condition] = -1

        return signals 