"""
Data Fetcher Module

Handles historical and real-time data download using yfinance and ccxt.
Trading costs and slippage are applied during backtesting.
"""

from datetime import date
from typing import Optional, Dict, Any
import pandas as pd
import yfinance as yf
import ccxt


class DataFetcher:
    """Handles historical and real-time data download"""
    
    def __init__(self):
        """Initialize the DataFetcher"""
        self.exchanges = {}
    
    def get_historical(
        self, 
        symbol: str, 
        start: date, 
        end: date,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Downloads historical data with yfinance
        
        Args:
            symbol: Trading symbol (e.g., 'AAPL', 'BTC-USD')
            start: Start date for data
            end: End date for data
            interval: Data interval ('1d', '1h', etc.)
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            data = yf.download(symbol, start=start, end=end, interval=interval)
            if data is None:
                raise ValueError(f"No data found for {symbol} between {start} and {end}")
            return data
        except Exception as e:
            raise ValueError(f"Error downloading data for {symbol}: {e}")
    
    def get_live(
        self, 
        symbol: str, 
        exchange: str,
        timeframe: str = "1d",
        limit: int = 100
    ) -> pd.DataFrame:
        """
        Gets live data with ccxt
        
        Args:
            symbol: Trading pair (e.g., 'BTC/USDT')
            exchange: Exchange name (e.g., 'binance')
            timeframe: Timeframe ('1d', '1h', etc.)
            limit: Number of candles to fetch
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            if exchange not in self.exchanges:
                exchange_class = getattr(ccxt, exchange)
                self.exchanges[exchange] = exchange_class()
            
            exchange_obj = self.exchanges[exchange]
            ohlcv = exchange_obj.fetch_ohlcv(symbol, timeframe, limit=limit)
            
            df = pd.DataFrame(
                ohlcv, 
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            return df
            
        except Exception as e:
            raise ValueError(f"Error fetching live data for {symbol} on {exchange}: {e}") 