"""
Simple Moving Average Crossover Strategy

A simple and volatile strategy that generates many trades:
- Buy when fast MA crosses above slow MA
- Sell when fast MA crosses below slow MA
- Should generate many more trades than RSI Range strategy
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Union, List
import sys
import os

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..')
sys.path.insert(0, project_root)

from src.core.strategies import Strategy
from src.preprocessing import OHLCData

class SimpleMAStrategy(Strategy):
    """
    Simple Moving Average Crossover Strategy.
    
    Parameters:
    - fast_period: Fast moving average period (default: 10)
    - slow_period: Slow moving average period (default: 20) 
    - min_holding_period: Minimum bars to hold position (default: 1)
    """
    
    def _validate_parameters(self) -> None:
        """Validate strategy parameters"""
        default_params = {
            'fast_period': 10,
            'slow_period': 20,
            'min_holding_period': 1
        }
        
        for param, default_value in default_params.items():
            if param not in self.parameters:
                self.parameters[param] = default_value
        
        # Validate parameter types and ranges
        fast_period = self.parameters['fast_period']
        slow_period = self.parameters['slow_period']
        min_holding = self.parameters['min_holding_period']
        
        if not isinstance(fast_period, int) or fast_period <= 0:
            raise ValueError("fast_period must be a positive integer")
        
        if not isinstance(slow_period, int) or slow_period <= 0:
            raise ValueError("slow_period must be a positive integer")
            
        if not isinstance(min_holding, int) or min_holding <= 0:
            raise ValueError("min_holding_period must be a positive integer")
        
        if fast_period >= slow_period:
            raise ValueError("fast_period must be less than slow_period")
    
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.Series:
        """
        Generate MA crossover signals.
        
        Signal Logic:
        1. Calculate fast and slow moving averages
        2. Buy when fast MA crosses above slow MA  
        3. Sell when fast MA crosses below slow MA
        4. Respect minimum holding period
        
        Returns:
            Series of signals: 1 (buy), -1 (sell), 0 (hold)
        """
        # Ensure we have OHLCData in price space for MA calculation
        ohlc_data = self._ensure_ohlc_data(data)
        
        # Use price space for moving average calculation
        if ohlc_data.is_log_space:
            price_data = ohlc_data.to_price_space()
        else:
            price_data = ohlc_data
            
        close_prices = price_data['Close']
        
        # Extract parameters
        fast_period = self.parameters['fast_period']
        slow_period = self.parameters['slow_period']
        min_holding = self.parameters['min_holding_period']
        
        # Calculate moving averages
        fast_ma = close_prices.rolling(window=fast_period).mean()
        slow_ma = close_prices.rolling(window=slow_period).mean()
        
        # Check if we should generate entry-only signals (for optimization phases)
        entry_only = self.parameters.get('entry_only', False)
        
        # Generate crossover signals
        signals = pd.Series(0, index=close_prices.index, dtype=int)
        
        if entry_only:
            # ENTRY-ONLY MODE: Generate signals only at crossover points
            for i in range(slow_period, len(close_prices)):
                if pd.isna(fast_ma.iloc[i]) or pd.isna(slow_ma.iloc[i]):
                    continue
                
                # Only signal at actual crossover points
                if fast_ma.iloc[i] > slow_ma.iloc[i] and fast_ma.iloc[i-1] <= slow_ma.iloc[i-1]:
                    # Fast MA crossed above slow MA - ENTRY LONG
                    signals.iloc[i] = 1
                elif fast_ma.iloc[i] < slow_ma.iloc[i] and fast_ma.iloc[i-1] >= slow_ma.iloc[i-1]:
                    # Fast MA crossed below slow MA - ENTRY SHORT
                    signals.iloc[i] = -1
                # All other times: 0 (no entry)
                
        else:
            # CONTINUOUS MODE: Generate position-holding signals (for validation phases)
            current_position = 0
            bars_in_position = 0
            
            for i in range(slow_period, len(close_prices)):
                if pd.isna(fast_ma.iloc[i]) or pd.isna(slow_ma.iloc[i]):
                    continue
                
                bars_in_position += 1
                
                # Check for crossovers only if minimum holding period is met
                if bars_in_position >= min_holding or current_position == 0:
                    
                    if current_position == 0:  # No position
                        if fast_ma.iloc[i] > slow_ma.iloc[i] and fast_ma.iloc[i-1] <= slow_ma.iloc[i-1]:
                            # Fast MA crossed above slow MA - BUY
                            signals.iloc[i] = 1
                            current_position = 1
                            bars_in_position = 0
                        elif fast_ma.iloc[i] < slow_ma.iloc[i] and fast_ma.iloc[i-1] >= slow_ma.iloc[i-1]:
                            # Fast MA crossed below slow MA - SELL  
                            signals.iloc[i] = -1
                            current_position = -1
                            bars_in_position = 0
                    
                    elif current_position == 1:  # Long position
                        if fast_ma.iloc[i] < slow_ma.iloc[i] and fast_ma.iloc[i-1] >= slow_ma.iloc[i-1]:
                            # Fast MA crossed below slow MA - EXIT LONG
                            signals.iloc[i] = 0
                            current_position = 0
                            bars_in_position = 0
                        else:
                            signals.iloc[i] = 1  # Hold long
                    
                    elif current_position == -1:  # Short position  
                        if fast_ma.iloc[i] > slow_ma.iloc[i] and fast_ma.iloc[i-1] <= slow_ma.iloc[i-1]:
                            # Fast MA crossed above slow MA - EXIT SHORT
                            signals.iloc[i] = 0
                            current_position = 0
                            bars_in_position = 0
                        else:
                            signals.iloc[i] = -1  # Hold short
                else:
                    # Maintain current position due to minimum holding period
                    signals.iloc[i] = current_position
        
        return signals
    
    def generate_signals_batch(self, data: Union[OHLCData, pd.DataFrame], param_combinations: List[Dict[str, Any]]) -> List[pd.Series]:
        """
        Vectorized batch signal generation for MA strategy.
        
        Args:
            data: OHLC data
            param_combinations: List of parameter combinations to test
            
        Returns:
            List of signal series (one per parameter combination)
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)
        
        if ohlc_data.is_log_space:
            price_data = ohlc_data.to_price_space()
        else:
            price_data = ohlc_data
            
        close_prices = price_data['Close']
        
        if len(param_combinations) == 0:
            return []
        
        # Extract unique parameters for vectorized computation
        unique_fast_periods = set()
        unique_slow_periods = set()
        
        for params in param_combinations:
            unique_fast_periods.add(params.get('fast_period', 10))
            unique_slow_periods.add(params.get('slow_period', 20))
        
        # Pre-calculate all moving averages
        ma_cache = {}
        for period in unique_fast_periods.union(unique_slow_periods):
            ma_cache[period] = close_prices.rolling(window=period).mean()
        
        print(f"📊 Pre-calculated {len(ma_cache)} moving averages for batch processing")
        
        # Generate signals for each parameter combination
        all_signals = []
        
        for i, params in enumerate(param_combinations):
            try:
                fast_period = params.get('fast_period', 10)
                slow_period = params.get('slow_period', 20)
                min_holding = params.get('min_holding_period', 1)
                
                if fast_period >= slow_period:
                    # Invalid parameters - return empty signals
                    signals = pd.Series(0, index=close_prices.index, dtype=int)
                    all_signals.append(signals)
                    continue
                
                # Get cached moving averages
                fast_ma = ma_cache[fast_period]
                slow_ma = ma_cache[slow_period]
                
                # Generate signals using cached MAs
                entry_only = params.get('entry_only', False)
                signals = self._generate_signals_from_ma_cache(
                    fast_ma, slow_ma, min_holding, close_prices.index, entry_only
                )
                
                all_signals.append(signals)
                
            except Exception as e:
                print(f"Error processing MA parameter combination {i}: {e}")
                # Return empty signals for failed combinations
                empty_signals = pd.Series(0, index=close_prices.index, dtype=int)
                all_signals.append(empty_signals)
        
        return all_signals
    
    def _generate_signals_from_ma_cache(
        self, 
        fast_ma: pd.Series,
        slow_ma: pd.Series, 
        min_holding_period: int,
        index: pd.Index,
        entry_only: bool = False
    ) -> pd.Series:
        """Generate signals from pre-calculated moving averages"""
        signals = pd.Series(0, index=index, dtype=int)
        
        # Find the start index (when slow MA is valid)
        first_valid = slow_ma.first_valid_index()
        if first_valid is not None:
            start_idx = max(index.get_loc(first_valid) + 1, 1)  # Use integer position, not timestamp
        else:
            start_idx = len(index)  # No valid data
        
        if entry_only:
            # ENTRY-ONLY MODE: Generate signals only at crossover points
            for i in range(start_idx, len(index)):
                if pd.isna(fast_ma.iloc[i]) or pd.isna(slow_ma.iloc[i]):
                    continue
                
                # Only signal at actual crossover points
                if fast_ma.iloc[i] > slow_ma.iloc[i] and fast_ma.iloc[i-1] <= slow_ma.iloc[i-1]:
                    # Fast MA crossed above slow MA - ENTRY LONG
                    signals.iloc[i] = 1
                elif fast_ma.iloc[i] < slow_ma.iloc[i] and fast_ma.iloc[i-1] >= slow_ma.iloc[i-1]:
                    # Fast MA crossed below slow MA - ENTRY SHORT
                    signals.iloc[i] = -1
                # All other times: 0 (no entry)
        else:
            # CONTINUOUS MODE: Generate position-holding signals (for validation phases)
            current_position = 0
            bars_in_position = 0
            
            for i in range(start_idx, len(index)):
                if pd.isna(fast_ma.iloc[i]) or pd.isna(slow_ma.iloc[i]):
                    continue
                
                bars_in_position += 1
                
                # Check for crossovers only if minimum holding period is met
                if bars_in_position >= min_holding_period or current_position == 0:
                    
                    if current_position == 0:  # No position
                        if fast_ma.iloc[i] > slow_ma.iloc[i] and fast_ma.iloc[i-1] <= slow_ma.iloc[i-1]:
                            # Fast MA crossed above slow MA - BUY
                            signals.iloc[i] = 1
                            current_position = 1
                            bars_in_position = 0
                        elif fast_ma.iloc[i] < slow_ma.iloc[i] and fast_ma.iloc[i-1] >= slow_ma.iloc[i-1]:
                            # Fast MA crossed below slow MA - SELL
                            signals.iloc[i] = -1
                            current_position = -1
                            bars_in_position = 0
                    
                    elif current_position == 1:  # Long position
                        if fast_ma.iloc[i] < slow_ma.iloc[i] and fast_ma.iloc[i-1] >= slow_ma.iloc[i-1]:
                            # Fast MA crossed below slow MA - EXIT LONG
                            signals.iloc[i] = 0
                            current_position = 0
                            bars_in_position = 0
                        else:
                            signals.iloc[i] = 1  # Hold long
                    
                    elif current_position == -1:  # Short position
                        if fast_ma.iloc[i] > slow_ma.iloc[i] and fast_ma.iloc[i-1] <= slow_ma.iloc[i-1]:
                            # Fast MA crossed above slow MA - EXIT SHORT
                            signals.iloc[i] = 0
                            current_position = 0
                            bars_in_position = 0
                        else:
                            signals.iloc[i] = -1  # Hold short
                else:
                    # Maintain current position due to minimum holding period
                    signals.iloc[i] = current_position
        
        return signals
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Return strategy information for reporting"""
        return {
            'name': 'Simple MA Crossover',
            'description': f'MA crossover with {self.parameters["fast_period"]}/{self.parameters["slow_period"]} periods',
            'parameters': self.parameters,
            'moving_averages': {
                'fast_period': self.parameters['fast_period'],
                'slow_period': self.parameters['slow_period']
            }
        }