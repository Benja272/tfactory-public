"""
Trading Strategies Module

Enhanced to work with OHLCData objects in log space for:
- Better numerical stability in moving averages
- More efficient calculations 
- Optimal performance with permutation testing

Maintains backward compatibility with DataFrame inputs.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Union
import pandas as pd
import numpy as np

from .preprocessing import OHLCData


class Strategy(ABC):
    """
    Enhanced base class for trading strategies with OHLCData support.
    
    Strategies now work natively with log space data for:
    - Better numerical stability (moving averages in log space = geometric means)
    - Improved trend detection
    - Optimal performance with permutation testing
    """
    
    def __init__(self, parameters: Dict[str, Any]):
        """
        Initialize strategy with parameters
        
        Args:
            parameters: Dictionary of strategy parameters
        """
        self.parameters = parameters
        self._validate_parameters()
    
    @abstractmethod
    def _validate_parameters(self) -> None:
        """Validate strategy parameters (implemented by subclasses)"""
        pass
    
    @abstractmethod
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate trading signals from OHLC data.
        
        Args:
            data: OHLCData object (preferred) or DataFrame (legacy compatibility)
            
        Returns:
            Series of trading signals: 1 (buy), -1 (sell), 0 (hold)
        """
        pass
    
    def _ensure_ohlc_data(self, data: Union[OHLCData, pd.DataFrame]) -> OHLCData:
        """
        Convert input data to OHLCData in log space if needed.
        
        Args:
            data: Input data (OHLCData or DataFrame)
            
        Returns:
            OHLCData object in log space
        """
        if isinstance(data, OHLCData):
            return data.to_log_space()
        elif isinstance(data, pd.DataFrame):
            # Legacy DataFrame support - create OHLCData and convert to log space
            from .preprocessing import create_ohlc_data
            return create_ohlc_data(
                dataframe=data,
                symbol="UNKNOWN",  # Fallback for legacy data
                timeframe="1d",
                log_space=True  # Convert to log space for optimal performance
            )
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")


class MovingAverageCrossStrategy(Strategy):
    """
    Enhanced Moving Average Cross strategy optimized for log space.
    
    In log space:
    - Moving averages represent geometric means in price space
    - More stable trend detection
    - Better numerical properties for long time series
    """
    
    def _validate_parameters(self) -> None:
        """Validate MA cross parameters"""
        required_params = ['fast_window', 'slow_window']
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")
        
        fast_window = self.parameters['fast_window']
        slow_window = self.parameters['slow_window']
        
        if not isinstance(fast_window, int) or fast_window <= 0:
            raise ValueError("fast_window must be a positive integer")
        
        if not isinstance(slow_window, int) or slow_window <= 0:
            raise ValueError("slow_window must be a positive integer")
        
        if fast_window >= slow_window:
            raise ValueError("fast_window must be less than slow_window")
    
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate signals using moving average crossover in log space.
        
        Log space moving averages have superior properties:
        - MA(log(price)) = log(geometric_mean(price))
        - More stable for trending markets
        - Less susceptible to outliers
        
        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)
            
        Returns:
            Series of signals: 1 (fast MA > slow MA), -1 (fast MA < slow MA), 0 (otherwise)
        """
        # Ensure we have OHLCData in log space
        ohlc_data = self._ensure_ohlc_data(data)
        
        # Extract parameters
        fast_window = self.parameters['fast_window']
        slow_window = self.parameters['slow_window']
        
        # Work with log close prices (already in log space!)
        log_close = ohlc_data['Close']
        
        # Calculate moving averages in log space
        # This is equivalent to geometric means in price space
        fast_ma = log_close.rolling(window=fast_window, min_periods=fast_window).mean()
        slow_ma = log_close.rolling(window=slow_window, min_periods=slow_window).mean()
        
        # Generate signals based on crossover
        signals = pd.Series(0, index=log_close.index, dtype=int)
        
        # Buy signal: fast MA crosses above slow MA
        buy_condition = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
        signals[buy_condition] = 1
        
        # Sell signal: fast MA crosses below slow MA  
        sell_condition = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))
        signals[sell_condition] = -1
        
        # Hold positions between crossovers
        signals = signals.ffill()  # Forward fill to hold positions
        signals = signals.fillna(0)  # Fill initial NaN values with 0
        
        return signals


class BreakoutStrategy(Strategy):
    """
    Enhanced Breakout strategy optimized for log space.
    
    In log space:
    - Percentage-based breakouts (more meaningful than absolute price levels)
    - Better handling of different price ranges
    - More robust volatility estimation
    """
    
    def _validate_parameters(self) -> None:
        """Validate breakout parameters"""
        required_params = ['lookback_window', 'breakout_threshold']
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")
        
        lookback_window = self.parameters['lookback_window']
        breakout_threshold = self.parameters['breakout_threshold']
        
        if not isinstance(lookback_window, int) or lookback_window <= 0:
            raise ValueError("lookback_window must be a positive integer")
        
        if not isinstance(breakout_threshold, (int, float)) or breakout_threshold <= 0:
            raise ValueError("breakout_threshold must be a positive number")
    
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate signals using breakout detection in log space.
        
        Log space breakouts have better properties:
        - Percentage-based breakouts (e.g., 2% above/below)
        - Scale-invariant across different price levels
        - More meaningful volatility normalization
        
        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)
            
        Returns:
            Series of signals: 1 (upward breakout), -1 (downward breakout), 0 (no breakout)
        """
        # Ensure we have OHLCData in log space
        ohlc_data = self._ensure_ohlc_data(data)
        
        # Extract parameters
        lookback_window = self.parameters['lookback_window']
        breakout_threshold = self.parameters['breakout_threshold']
        
        # Work with log prices (already in log space!)
        log_high = ohlc_data['High']
        log_low = ohlc_data['Low']
        log_close = ohlc_data['Close']
        
        # Calculate rolling max/min in log space
        rolling_max = log_high.rolling(window=lookback_window, min_periods=lookback_window).max()
        rolling_min = log_low.rolling(window=lookback_window, min_periods=lookback_window).min()
        
        # Calculate log space volatility for dynamic thresholding
        log_returns = log_close.diff()
        rolling_vol = log_returns.rolling(window=lookback_window, min_periods=lookback_window).std()
        
        # Adaptive threshold based on volatility (in log space)
        # This represents percentage breakouts in price space
        adaptive_threshold = breakout_threshold * rolling_vol
        
        # Initialize signals
        signals = pd.Series(0, index=log_close.index, dtype=int)
        
        # Upward breakout: price exceeds rolling max by threshold
        upward_breakout = log_close > (rolling_max + adaptive_threshold)
        signals[upward_breakout] = 1
        
        # Downward breakout: price falls below rolling min by threshold
        downward_breakout = log_close < (rolling_min - adaptive_threshold)
        signals[downward_breakout] = -1
        
        return signals


class MeanReversionStrategy(Strategy):
    """
    Enhanced Mean Reversion strategy optimized for log space.
    
    In log space:
    - Z-scores based on log returns (more stable)
    - Better capture of relative deviations
    - Improved mean estimation over time
    """
    
    def _validate_parameters(self) -> None:
        """Validate mean reversion parameters"""
        required_params = ['lookback_window', 'entry_threshold', 'exit_threshold']
        for param in required_params:
            if param not in self.parameters:
                raise ValueError(f"Missing required parameter: {param}")
        
        lookback_window = self.parameters['lookback_window']
        entry_threshold = self.parameters['entry_threshold']
        exit_threshold = self.parameters['exit_threshold']
        
        if not isinstance(lookback_window, int) or lookback_window <= 0:
            raise ValueError("lookback_window must be a positive integer")
        
        if not isinstance(entry_threshold, (int, float)) or entry_threshold <= 0:
            raise ValueError("entry_threshold must be a positive number")
        
        if not isinstance(exit_threshold, (int, float)) or exit_threshold <= 0:
            raise ValueError("exit_threshold must be a positive number")
        
        if exit_threshold >= entry_threshold:
            raise ValueError("exit_threshold must be less than entry_threshold")
    
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate signals using mean reversion in log space.
        
        Log space mean reversion has better properties:
        - Z-scores based on log returns (more stable)
        - Scale-invariant across price levels
        - Better capture of relative price deviations
        
        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)
            
        Returns:
            Series of signals: 1 (mean reversion buy), -1 (mean reversion sell), 0 (hold)
        """
        # Ensure we have OHLCData in log space
        ohlc_data = self._ensure_ohlc_data(data)
        
        # Extract parameters
        lookback_window = self.parameters['lookback_window']
        entry_threshold = self.parameters['entry_threshold']
        exit_threshold = self.parameters['exit_threshold']
        
        # Work with log close prices (already in log space!)
        log_close = ohlc_data['Close']
        
        # Calculate rolling statistics in log space
        rolling_mean = log_close.rolling(window=lookback_window, min_periods=lookback_window).mean()
        rolling_std = log_close.rolling(window=lookback_window, min_periods=lookback_window).std()
        
        # Z-score in log space (represents relative deviations)
        z_score = (log_close - rolling_mean) / rolling_std
        
        # Initialize signals
        signals = pd.Series(0, index=log_close.index, dtype=int)
        current_position = 0
        
        for i in range(len(z_score)):
            if pd.isna(z_score.iloc[i]):
                continue
                
            z = z_score.iloc[i]
            
            if current_position == 0:  # No position
                if z < -entry_threshold:  # Oversold - buy signal
                    signals.iloc[i] = 1
                    current_position = 1
                elif z > entry_threshold:  # Overbought - sell signal
                    signals.iloc[i] = -1
                    current_position = -1
            elif current_position == 1:  # Long position
                if z > -exit_threshold:  # Exit long
                    signals.iloc[i] = 0
                    current_position = 0
                else:
                    signals.iloc[i] = 1  # Hold long
            elif current_position == -1:  # Short position
                if z < exit_threshold:  # Exit short
                    signals.iloc[i] = 0
                    current_position = 0
                else:
                    signals.iloc[i] = -1  # Hold short
        
        return signals 