"""
Data Fetcher Module

Handles historical and real-time data download using yfinance and ccxt.
Enhanced to return OHLCData objects in log space by default for optimal performance.
Trading costs and slippage are applied during backtesting.
"""

from datetime import date
from typing import Optional, Dict, Any, Union
import pandas as pd
import yfinance as yf
import ccxt

# Import OHLCData from src.preprocessing
from ..preprocessing import OHLCData, create_ohlc_data



class DataFetcher:
    """Handles historical and real-time data download with enhanced OHLCData support"""

    columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    
    def __init__(self):
        """Initialize the DataFetcher"""
        self.exchanges = {}
    
    def get_historical(
        self, 
        symbol: str, 
        start: date, 
        end: date,
        interval: str = "1d",
        return_ohlc_data: bool = True,
        log_space: bool = True
    ) -> Union[OHLCData, pd.DataFrame]:
        """
        Downloads historical data with enhanced OHLCData support
        
        Args:
            symbol: Trading symbol (e.g., 'AAPL', 'BTC-USD')
            start: Start date for data
            end: End date for data
            interval: Data interval ('1d', '1h', etc.)
            return_ohlc_data: If True, return OHLCData object; if False, return DataFrame (legacy)
            log_space: If True and return_ohlc_data=True, return data in log space (default)
            
        Returns:
            OHLCData object (default, optimized for performance) or DataFrame (legacy compatibility)
        """
        try:
            data = yf.download(symbol, start=start, end=end, interval=interval)
            
            if data is None or data.empty:
                raise ValueError(f"No data found for {symbol} between {start} and {end}")
            
            # Handle MultiIndex columns from yfinance
            if isinstance(data.columns, pd.MultiIndex):
                # Flatten MultiIndex columns - take the first level (price type)
                data.columns = data.columns.get_level_values(0)
            
            # Ensure standard column names (Title Case)
            
            # Check if we have the required columns
            missing_columns = []
            for col in ['Open', 'High', 'Low', 'Close']:
                if col not in data.columns:
                    missing_columns.append(col)
            
            if missing_columns:
                raise ValueError(f"Missing required columns {missing_columns} in data for {symbol}")
            
            # Select only the OHLCV columns we need (drop Adj Close if present)
            available_columns = [col for col in self.columns if col in data.columns]
            data = data[available_columns]
            
            # Remove any rows with all NaN values
            data = data.dropna(how='all')
            
            if data.empty:
                raise ValueError(f"No valid data remaining for {symbol} after cleaning")
            
            # Return appropriate format based on parameters
            if return_ohlc_data:
                # Return modern OHLCData object (default)
                return create_ohlc_data(
                    dataframe=data,
                    symbol=symbol,
                    timeframe=interval,
                    log_space=log_space
                )
            else:
                # Return legacy DataFrame for backward compatibility
                return data
            
        except Exception as e:
            raise ValueError(f"Error downloading data for {symbol}: {e}")
    
    def get_historical_legacy(
        self, 
        symbol: str, 
        start: date, 
        end: date,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Legacy method that returns DataFrame (for backward compatibility)
        
        Note: New code should use get_historical() with return_ohlc_data=True (default)
        for better performance and type safety.
        """
        result = self.get_historical(
            symbol=symbol,
            start=start,
            end=end,
            interval=interval,
            return_ohlc_data=False,
            log_space=False
        )
        # Type assertion for legacy compatibility
        assert isinstance(result, pd.DataFrame)
        return result
    
    def get_live(
        self, 
        symbol: str, 
        exchange: str,
        timeframe: str = "1d",
        limit: int = 100,
        return_ohlc_data: bool = True,
        log_space: bool = True
    ) -> Union[OHLCData, pd.DataFrame]:
        """
        Gets live data with ccxt with enhanced OHLCData support
        
        Args:
            symbol: Trading pair (e.g., 'BTC/USDT')
            exchange: Exchange name (e.g., 'binance')
            timeframe: Timeframe ('1d', '1h', etc.)
            limit: Number of candles to fetch
            return_ohlc_data: If True, return OHLCData object; if False, return DataFrame
            log_space: If True and return_ohlc_data=True, return data in log space
            
        Returns:
            OHLCData object (default) or DataFrame (legacy compatibility)
        """
        try:
            if exchange not in self.exchanges:
                exchange_class = getattr(ccxt, exchange)
                self.exchanges[exchange] = exchange_class()
            
            exchange_obj = self.exchanges[exchange]
            ohlcv = exchange_obj.fetch_ohlcv(symbol, timeframe, limit=limit)
            
            df = pd.DataFrame(
                ohlcv, 
                columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Return appropriate format based on parameters
            if return_ohlc_data:
                # Return modern OHLCData object (default)
                return create_ohlc_data(
                    dataframe=df,
                    symbol=symbol,
                    timeframe=timeframe,
                    log_space=log_space
                )
            else:
                # Return legacy DataFrame for backward compatibility
                return df
            
        except Exception as e:
            raise ValueError(f"Error fetching live data for {symbol} on {exchange}: {e}")