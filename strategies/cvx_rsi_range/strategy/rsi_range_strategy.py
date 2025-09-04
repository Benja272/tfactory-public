"""
CVX RSI Range Trading Strategy

RSI-based range trading strategy with frequency filtering for ranging markets.
- Single 'openness' parameter controls RSI threshold flexibility
- Frequency analysis filters for ranging market conditions
- Buy at RSI oversold crossover, sell at RSI overbought crossover
"""

import pandas as pd
import numpy as np
import vectorbt as vbt
from typing import Dict, Any, Union, List, Optional
import sys
import os

# Add project root to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(script_dir, '..', '..', '..')
sys.path.insert(0, project_root)

from src.core.strategies import Strategy
from src.preprocessing import OHLCData


class RSIRangeStrategy(Strategy):
    """
    RSI-based range trading strategy with market condition filtering.
    
    Parameters:
    - rsi_period: RSI calculation period (default: 14)
    - openness: Single parameter controlling RSI threshold flexibility (default: 5)
        - Oversold threshold = 30 - openness
        - Overbought threshold = 70 + openness
    - frequency_lookback: Period for analyzing RSI cross frequency (default: 50)
    - min_frequency: Minimum RSI crosses required for range detection (default: 3)
    - max_frequency: Maximum RSI crosses allowed for range detection (default: 8)
    """
    
    def _validate_parameters(self) -> None:
        """Validate RSI range strategy parameters"""
        # Set default parameters if not provided
        default_params = {
            'rsi_period': 14,
            'openness': 5,
            'frequency_lookback': 50,
            'min_frequency': 3,
            'max_frequency': 8
        }
        
        for param, default_value in default_params.items():
            if param not in self.parameters:
                self.parameters[param] = default_value
        
        # Validate parameter types and ranges
        rsi_period = self.parameters['rsi_period']
        openness = self.parameters['openness']
        frequency_lookback = self.parameters['frequency_lookback']
        min_frequency = self.parameters['min_frequency']
        max_frequency = self.parameters['max_frequency']
        
        if not isinstance(rsi_period, int) or rsi_period <= 0:
            raise ValueError("rsi_period must be a positive integer")
        
        if not isinstance(openness, (int, float)) or openness < 0:
            raise ValueError("openness must be a non-negative number")
        
        if not isinstance(frequency_lookback, int) or frequency_lookback <= 0:
            raise ValueError("frequency_lookback must be a positive integer")
        
        if not isinstance(min_frequency, int) or min_frequency < 0:
            raise ValueError("min_frequency must be a non-negative integer")
        
        if not isinstance(max_frequency, int) or max_frequency < min_frequency:
            raise ValueError("max_frequency must be greater than or equal to min_frequency")
        
        # Validate threshold ranges
        oversold_threshold = 30 - openness
        overbought_threshold = 70 + openness
        
        if oversold_threshold <= 0:
            raise ValueError(f"openness too large: oversold threshold ({oversold_threshold}) must be positive")
        
        if overbought_threshold >= 100:
            raise ValueError(f"openness too large: overbought threshold ({overbought_threshold}) must be less than 100")
    
    def _calculate_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """Calculate RSI indicator using VectorBT"""
        # Try VectorBT RSI first
        rsi_indicator = vbt.RSI.run(prices, window=period)
        return rsi_indicator.rsi


    
    def _count_rsi_crosses(self, rsi: pd.Series, oversold: float, overbought: float, lookback: int) -> pd.Series:
        """Count RSI threshold crosses in lookback window using VectorBT optimizations"""
        crosses = pd.Series(0, index=rsi.index)
        
        # Use VectorBT's vectorized operations for cross detection
        oversold_threshold_series = pd.Series(oversold, index=rsi.index)
        overbought_threshold_series = pd.Series(overbought, index=rsi.index)
        
        # Detect crosses using VectorBT's cross functions
        oversold_crosses_bool = rsi.vbt.crossed_above(oversold_threshold_series)
        overbought_crosses_bool = rsi.vbt.crossed_below(overbought_threshold_series)
        
        # Rolling count of crosses in lookback window
        for i in range(lookback, len(rsi)):
            window_oversold = oversold_crosses_bool.iloc[i-lookback:i].sum()
            window_overbought = overbought_crosses_bool.iloc[i-lookback:i].sum()
            crosses.iloc[i] = window_oversold + window_overbought
        
        return crosses
    
    def generate_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate RSI range trading entry/exit signals with frequency filtering.
        
        This method generates clean entry/exit transitions for matrix backtesting.
        Position tracking is handled internally to prevent double entries.
        
        Signal Logic:
        1. Calculate RSI with specified period
        2. Set thresholds: oversold = 30-openness, overbought = 70+openness
        3. Count RSI crosses in frequency_lookback window
        4. Only trade when cross frequency indicates ranging market
        5. Entry when RSI crosses thresholds (with position tracking)
        6. Exit when RSI crosses opposite thresholds
        
        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)
            
        Returns:
            DataFrame of entry/exit signals: 1 (entry), -1 (exit), 0 (no action)
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)
        
        # Extract parameters
        rsi_period = self.parameters['rsi_period']
        openness = self.parameters['openness']
        frequency_lookback = self.parameters['frequency_lookback']
        min_frequency = self.parameters['min_frequency']
        max_frequency = self.parameters['max_frequency']
        
        # Calculate RSI thresholds
        oversold_threshold = 30 - openness
        overbought_threshold = 70 + openness
        
        # Work with closing prices
        close_prices = ohlc_data['Close']
        
        # Calculate RSI
        rsi = self._calculate_rsi(close_prices, rsi_period)
        
        # Count RSI crosses for range detection
        cross_frequency = self._count_rsi_crosses(rsi, oversold_threshold, overbought_threshold, frequency_lookback)
        
        # Use VectorBT's cross detection for signal generation
        oversold_series = pd.Series(oversold_threshold, index=close_prices.index)
        overbought_series = pd.Series(overbought_threshold, index=close_prices.index)
        
        # Detect RSI crosses using VectorBT
        rsi_crosses_above_oversold = rsi.vbt.crossed_above(oversold_series)
        rsi_crosses_below_overbought = rsi.vbt.crossed_below(overbought_series)
        
        # Apply frequency filter
        frequency_mask = (cross_frequency >= min_frequency) & (cross_frequency <= max_frequency)
        
        # Initialize signals
        signals = pd.Series(0, index=close_prices.index, dtype=int)
        current_position = 0
        
        for i in range(1, len(rsi)):
            if pd.isna(rsi.iloc[i]) or not frequency_mask.iloc[i]:
                continue
            
            if current_position == 0:  # No position
                # Buy signal: RSI crosses above oversold threshold
                if rsi_crosses_above_oversold.iloc[i]:
                    signals.iloc[i] = 1
                    current_position = 1
                # Sell signal: RSI crosses below overbought threshold
                elif rsi_crosses_below_overbought.iloc[i]:
                    signals.iloc[i] = -1
                    current_position = -1
            
            elif current_position == 1:  # Long position
                # Exit long: RSI crosses below overbought threshold
                if rsi_crosses_below_overbought.iloc[i]:
                    signals.iloc[i] = -1  # Exit signal for backtester
                    current_position = 0
                # While holding long position, no signal needed (backtester tracks position)
            
            elif current_position == -1:  # Short position
                # Exit short: RSI crosses above oversold threshold
                if rsi_crosses_above_oversold.iloc[i]:
                    signals.iloc[i] = 1  # Exit signal for backtester  
                    current_position = 0
                # While holding short position, no signal needed (backtester tracks position)
        
        # Convert to DataFrame format for matrix backtesting
        return signals.to_frame('signals')
    
    def generate_holding_signals(self, data: Union[OHLCData, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate RSI range trading position-holding signals for position sizing analysis.
        
        This method generates continuous position states showing what position the
        strategy would hold at each time point, used for position sizing and trade validation.
        
        Signal Logic:
        1. Calculate RSI with specified period
        2. Set thresholds: oversold = 30-openness, overbought = 70+openness  
        3. Count RSI crosses in frequency_lookback window
        4. Only generate positions when cross frequency indicates ranging market
        5. Hold long position when RSI is below overbought threshold after oversold cross
        6. Hold short position when RSI is above oversold threshold after overbought cross
        
        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)
            
        Returns:
            DataFrame of position signals: 1 (long position), -1 (short position), 0 (flat)
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)
        
        # Extract parameters
        rsi_period = self.parameters['rsi_period']
        openness = self.parameters['openness']
        frequency_lookback = self.parameters['frequency_lookback']
        min_frequency = self.parameters['min_frequency']
        max_frequency = self.parameters['max_frequency']
        
        # Calculate RSI thresholds
        oversold_threshold = 30 - openness
        overbought_threshold = 70 + openness
        
        # Work with closing prices
        close_prices = ohlc_data['Close']
        
        # Calculate RSI
        rsi = self._calculate_rsi(close_prices, rsi_period)
        
        # Count RSI crosses for range detection
        cross_frequency = self._count_rsi_crosses(rsi, oversold_threshold, overbought_threshold, frequency_lookback)
        
        # Use VectorBT's cross detection for signal generation
        oversold_series = pd.Series(oversold_threshold, index=close_prices.index)
        overbought_series = pd.Series(overbought_threshold, index=close_prices.index)
        
        # Detect RSI crosses using VectorBT
        rsi_crosses_above_oversold = rsi.vbt.crossed_above(oversold_series)
        rsi_crosses_below_overbought = rsi.vbt.crossed_below(overbought_series)
        
        # Apply frequency filter
        frequency_mask = (cross_frequency >= min_frequency) & (cross_frequency <= max_frequency)
        
        # Initialize position signals (continuous position states)
        positions = pd.Series(0, index=close_prices.index, dtype=int)
        current_position = 0
        
        for i in range(1, len(rsi)):
            if pd.isna(rsi.iloc[i]) or not frequency_mask.iloc[i]:
                positions.iloc[i] = current_position  # Maintain current position
                continue
            
            # Position logic: what position should we hold?
            if current_position == 0:  # No position
                # Enter long: RSI crosses above oversold threshold
                if rsi_crosses_above_oversold.iloc[i]:
                    current_position = 1
                # Enter short: RSI crosses below overbought threshold
                elif rsi_crosses_below_overbought.iloc[i]:
                    current_position = -1
            
            elif current_position == 1:  # Long position
                # Exit long: RSI crosses below overbought threshold
                if rsi_crosses_below_overbought.iloc[i]:
                    current_position = 0
                # Continue holding long position
            
            elif current_position == -1:  # Short position
                # Exit short: RSI crosses above oversold threshold
                if rsi_crosses_above_oversold.iloc[i]:
                    current_position = 0
                # Continue holding short position
            
            positions.iloc[i] = current_position
        
        # Convert to DataFrame format for matrix operations
        return positions.to_frame('holding_signals')
    
    def generate_signals_batch(self, data: Union[OHLCData, pd.DataFrame], param_combinations: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Vectorized signal generation for RSI Range strategy with comprehensive optimization.
        
        This method leverages vectorized RSI calculations and computational reuse to process
        multiple parameter combinations efficiently.
        
        Args:
            data: OHLC data (OHLCData preferred, DataFrame for legacy compatibility)
            param_combinations: List of parameter combinations to test
            
        Returns:
            List of signal series (one per parameter combination)
        """
        # Ensure we have OHLCData in price space
        ohlc_data = self._ensure_ohlc_data(data)
        close_prices = ohlc_data['Close']
        
        if len(param_combinations) == 0:
            return []
        
        # Step 1: Extract unique parameters for vectorized computation
        unique_rsi_periods = set()
        unique_openness_values = set()
        unique_frequency_lookbacks = set()
        
        for params in param_combinations:
            # Use defaults for missing parameters
            unique_rsi_periods.add(params.get('rsi_period', 14))
            unique_openness_values.add(params.get('openness', 5))
            unique_frequency_lookbacks.add(params.get('frequency_lookback', 50))
        
        # Step 2: Pre-calculate RSI for all unique periods using VectorBT (vectorized computation)
        rsi_cache = {}
        for period in unique_rsi_periods:
            try:
                rsi_cache[period] = self._calculate_rsi(close_prices, period)
            except Exception as e:
                print(f"Warning: Failed to calculate RSI for period {period}: {e}")
                rsi_cache[period] = pd.Series(np.nan, index=close_prices.index)
        
        # Step 3: Pre-calculate threshold combinations (vectorized threshold computation)
        threshold_cache = {}
        for openness in unique_openness_values:
            oversold_threshold = 30 - openness
            overbought_threshold = 70 + openness
            
            # Validate thresholds
            if oversold_threshold <= 0 or overbought_threshold >= 100:
                print(f"Warning: Invalid thresholds for openness {openness}: oversold={oversold_threshold}, overbought={overbought_threshold}")
                threshold_cache[openness] = (30, 70)  # Use default thresholds
            else:
                threshold_cache[openness] = (oversold_threshold, overbought_threshold)
        
        # Step 4: Pre-calculate ONLY the frequency combinations that are actually needed
        frequency_cache = {}
        needed_combinations = set()
        
        # First pass: collect only the combinations that are actually used
        for params in param_combinations:
            rsi_period = params.get('rsi_period', 14)
            openness = params.get('openness', 5)
            frequency_lookback = params.get('frequency_lookback', 50)
            needed_combinations.add((rsi_period, openness, frequency_lookback))
        
        print(f"🔄 Computing {len(needed_combinations)} needed frequency combinations (not {len(unique_rsi_periods) * len(unique_openness_values) * len(unique_frequency_lookbacks)} cartesian product)...")
        
        for i, (period, openness, lookback) in enumerate(needed_combinations):
            if i % 10 == 0 or i < 5:
                print(f"   Processing needed combination {i+1}/{len(needed_combinations)}: period={period}, openness={openness}, lookback={lookback}")
            
            cache_key = (period, openness, lookback)
            
            if period in rsi_cache and openness in threshold_cache:
                rsi_series = rsi_cache[period]
                oversold_threshold, overbought_threshold = threshold_cache[openness]
                
                try:
                    frequency_cache[cache_key] = self._count_rsi_crosses(
                        rsi_series, oversold_threshold, overbought_threshold, lookback
                    )
                except Exception as e:
                    print(f"Warning: Failed to calculate frequency for {cache_key}: {e}")
                    frequency_cache[cache_key] = pd.Series(0, index=close_prices.index)
        
        # Step 5: Batch signal generation using cached computations - Matrix format
        signals_matrix = pd.DataFrame(
            index=close_prices.index,
            columns=[f"strategy_{i}" for i in range(len(param_combinations))],
            data=0,
            dtype=int
        )
        
        for i, params in enumerate(param_combinations):
            try:
                # Extract parameters with defaults
                rsi_period = params.get('rsi_period', 14)
                openness = params.get('openness', 5)
                frequency_lookback = params.get('frequency_lookback', 50)
                min_frequency = params.get('min_frequency', 3)
                max_frequency = params.get('max_frequency', 8)
                
                # Get cached computations
                cache_key = (rsi_period, openness, frequency_lookback)
                
                if (rsi_period in rsi_cache and 
                    openness in threshold_cache and 
                    cache_key in frequency_cache):
                    
                    rsi = rsi_cache[rsi_period]
                    oversold_threshold, overbought_threshold = threshold_cache[openness]
                    cross_frequency = frequency_cache[cache_key]
                    
                    # Generate signals using cached data (vectorized where possible)
                    signals = self._generate_signals_from_cache(
                        rsi, oversold_threshold, overbought_threshold, 
                        cross_frequency, min_frequency, max_frequency, close_prices.index
                    )
                    
                    # Populate matrix column
                    signals_matrix.iloc[:, i] = signals.reindex(close_prices.index, fill_value=0)
                    
                else:
                    print(f"Warning: Missing cached data for combination {i}, falling back to sequential")
                    # Fallback to sequential processing
                    temp_strategy = RSIRangeStrategy(params)
                    signals_df = temp_strategy.generate_signals(ohlc_data)
                    
                    # Extract first column if DataFrame
                    signals_column = signals_df.iloc[:, 0] if isinstance(signals_df, pd.DataFrame) else signals_df
                    signals_matrix.iloc[:, i] = signals_column.reindex(close_prices.index, fill_value=0)
                    
            except Exception as e:
                print(f"Error processing parameter combination {i}: {e}")
                # Column already initialized with zeros
        
        return signals_matrix
    
    def _generate_signals_from_cache(
        self, 
        rsi: pd.Series, 
        oversold_threshold: float, 
        overbought_threshold: float,
        cross_frequency: pd.Series,
        min_frequency: int,
        max_frequency: int,
        index: pd.Index
    ) -> pd.Series:
        """
        Generate signals from pre-calculated cached data with optimized position tracking.
        
        This method processes the cached RSI and frequency data to generate trading signals
        using vectorized operations where possible.
        """
        # Initialize signals
        signals = pd.Series(0, index=index, dtype=int)
        current_position = 0
        
        # Use VectorBT's cross detection for vectorized signal generation
        oversold_series = pd.Series(oversold_threshold, index=index)
        overbought_series = pd.Series(overbought_threshold, index=index)
        
        # Detect RSI crosses using VectorBT
        rsi_crosses_above_oversold = rsi.vbt.crossed_above(oversold_series)
        rsi_crosses_below_overbought = rsi.vbt.crossed_below(overbought_series)
        
        # Vectorize the frequency filtering mask
        frequency_mask = (cross_frequency >= min_frequency) & (cross_frequency <= max_frequency)
        
        # Process signals with optimized loop using VectorBT cross detection
        signals_values = signals.values
        frequency_values = frequency_mask.values
        crosses_above_values = rsi_crosses_above_oversold.values
        crosses_below_values = rsi_crosses_below_overbought.values
        
        for i in range(1, len(rsi)):
            if pd.isna(rsi.iloc[i]) or not frequency_values[i]:
                continue
            
            if current_position == 0:  # No position
                # Buy signal: RSI crosses above oversold threshold
                if crosses_above_values[i]:
                    signals_values[i] = 1
                    current_position = 1
                # Sell signal: RSI crosses below overbought threshold
                elif crosses_below_values[i]:
                    signals_values[i] = -1
                    current_position = -1
            
            elif current_position == 1:  # Long position
                # Exit long: RSI crosses below overbought threshold
                if crosses_below_values[i]:
                    signals_values[i] = -1  # Exit signal for backtester
                    current_position = 0
                # While holding long position, no signal needed (backtester tracks position)
            
            elif current_position == -1:  # Short position
                # Exit short: RSI crosses above oversold threshold
                if crosses_above_values[i]:
                    signals_values[i] = 1  # Exit signal for backtester
                    current_position = 0
                # While holding short position, no signal needed (backtester tracks position)
        
        # Update the pandas Series with computed values
        for i, val in enumerate(signals_values):
            signals.iloc[i] = int(val)
        return signals
    
    def calculate_vectorbt_metrics(
        self, 
        signals: pd.Series, 
        price_data: Union[OHLCData, pd.DataFrame],
        initial_cash: float = 10000.0,
        fees: float = 0.001,
        freq: str = '1D'
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive performance metrics using VectorBT.
        
        This method leverages VectorBT's high-performance analytics engine to compute
        advanced risk-adjusted performance metrics beyond basic Sharpe ratio calculations.
        
        Args:
            signals: Trading signals series (1 for buy, -1 for sell, 0 for hold)
            price_data: OHLC price data
            initial_cash: Starting capital for simulation
            fees: Transaction fees as percentage
            freq: Data frequency for annualization
            
        Returns:
            Dictionary containing comprehensive performance metrics
        """
        # Ensure we have OHLCData
        ohlc_data = self._ensure_ohlc_data(price_data)
        close_prices = ohlc_data['Close']
        
        # Convert signals to entry/exit signals for VectorBT
        entries = signals == 1
        exits = signals == -1
        
        # Create VectorBT Portfolio
        portfolio = vbt.Portfolio.from_signals(
            close_prices,
            entries=entries,
            exits=exits,
            init_cash=initial_cash,
            fees=fees,
            freq=freq
        )
        
        # Get returns for additional metrics
        returns = portfolio.returns()
        
        # Calculate comprehensive metrics using VectorBT's actual API
        try:
            # Basic portfolio stats
            portfolio_stats = portfolio.stats()
            
            metrics = {
                # Basic Performance
                'total_return': portfolio.total_return(),
                'total_profit': portfolio.total_profit(),
                'final_value': portfolio.value().iloc[-1],
                'final_cash': portfolio.cash().iloc[-1],
                
                # Trade Statistics from portfolio.trades if available
                'total_trades': portfolio.orders.count(),
                'total_positions': portfolio.trades.count() if hasattr(portfolio.trades, 'count') else 0,
                
                # Extract metrics from portfolio stats
                'sharpe_ratio': portfolio_stats.get('Sharpe Ratio', 0.0) if hasattr(portfolio_stats, 'get') else 0.0,
                'max_drawdown': portfolio_stats.get('Max Drawdown [%]', 0.0) if hasattr(portfolio_stats, 'get') else 0.0,
                'win_rate': portfolio_stats.get('Win Rate [%]', 0.0) if hasattr(portfolio_stats, 'get') else 0.0,
                
                # Risk metrics from returns if available
                'returns_std': returns.std() if len(returns) > 0 else 0.0,
                'returns_mean': returns.mean() if len(returns) > 0 else 0.0,
                'returns_skew': returns.skew() if len(returns) > 0 else 0.0,
                'returns_kurtosis': returns.kurtosis() if len(returns) > 0 else 0.0,
            }
            
            # Try to add additional metrics if methods exist
            try:
                if hasattr(returns.vbt.returns, 'sharpe_ratio'):
                    metrics['vbt_sharpe_ratio'] = returns.vbt.returns.sharpe_ratio()
            except:
                pass
                
            try:
                if hasattr(portfolio.trades, 'win_rate'):
                    metrics['trade_win_rate'] = portfolio.trades.win_rate()
            except:
                pass
                
            try:
                if hasattr(portfolio.trades, 'profit_factor'):
                    metrics['profit_factor'] = portfolio.trades.profit_factor()
            except:
                pass
                
        except Exception as e:
            # Fallback to basic metrics
            metrics = {
                'total_return': portfolio.total_return(),
                'total_profit': portfolio.total_profit(),
                'final_value': portfolio.value().iloc[-1],
                'final_cash': portfolio.cash().iloc[-1],
                'total_trades': portfolio.orders.count(),
                'error': str(e)
            }
        
        # Handle NaN values and ensure all metrics are finite
        for key, value in metrics.items():
            if pd.isna(value) or not np.isfinite(value):
                metrics[key] = 0.0
                
        return metrics
    
    def run_vectorbt_backtest(
        self,
        price_data: Union[OHLCData, pd.DataFrame],
        initial_cash: float = 10000.0,
        fees: float = 0.001,
        freq: str = '1D'
    ) -> 'vbt.Portfolio':
        """
        Run a complete VectorBT backtest using the strategy's current parameters.
        
        Args:
            price_data: OHLC price data
            initial_cash: Starting capital
            fees: Transaction fees as percentage  
            freq: Data frequency
            
        Returns:
            VectorBT Portfolio object with full backtest results
        """
        # Generate signals using current parameters
        signals = self.generate_signals(price_data)
        
        # Ensure we have OHLCData
        ohlc_data = self._ensure_ohlc_data(price_data)
        close_prices = ohlc_data['Close']
        
        # Convert to entry/exit signals
        entries = signals == 1
        exits = signals == -1
        
        # Create and return VectorBT Portfolio
        return vbt.Portfolio.from_signals(
            close_prices,
            entries=entries,
            exits=exits,
            init_cash=initial_cash,
            fees=fees,
            freq=freq
        )
    
    def analyze_vectorbt_performance(
        self,
        portfolio: 'vbt.Portfolio',
        benchmark_returns: Optional[pd.Series] = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive performance analysis using VectorBT Portfolio.
        
        Args:
            portfolio: VectorBT Portfolio object
            benchmark_returns: Optional benchmark returns for comparison
            
        Returns:
            Dictionary with detailed performance analysis
        """
        returns = portfolio.returns()
        
        # Basic performance stats
        stats = {
            'portfolio_stats': portfolio.stats(),
            'trade_stats': portfolio.trades.stats() if portfolio.trades.count() > 0 else {},
            'order_stats': portfolio.orders.stats() if portfolio.orders.count() > 0 else {},
        }
        
        # Benchmark comparison if provided
        if benchmark_returns is not None:
            aligned_benchmark = benchmark_returns.reindex(returns.index, method='ffill')
            stats['alpha'] = returns.vbt.returns.alpha(aligned_benchmark)
            stats['beta'] = returns.vbt.returns.beta(aligned_benchmark)
            stats['information_ratio'] = returns.vbt.returns.information_ratio(aligned_benchmark)
            stats['tracking_error'] = returns.vbt.returns.tracking_error(aligned_benchmark)
            stats['up_capture'] = returns.vbt.returns.up_capture(aligned_benchmark)
            stats['down_capture'] = returns.vbt.returns.down_capture(aligned_benchmark)
        
        return stats
    
    def get_strategy_info(self) -> Dict[str, Any]:
        """Return strategy information for reporting"""
        oversold_threshold = 30 - self.parameters['openness']
        overbought_threshold = 70 + self.parameters['openness']
        
        return {
            'name': 'RSI Range Trading',
            'description': f'RSI range trading with {self.parameters["openness"]} openness parameter',
            'parameters': self.parameters,
            'thresholds': {
                'oversold': oversold_threshold,
                'overbought': overbought_threshold
            },
            'frequency_filter': {
                'lookback': self.parameters['frequency_lookback'],
                'min_crosses': self.parameters['min_frequency'],
                'max_crosses': self.parameters['max_frequency']
            }
        }