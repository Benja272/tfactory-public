"""
Data Fetcher Module

Multi-source data collection and reconciliation system.
Supports Alpha Vantage, Tiingo, Yahoo Finance, and CCXT with automatic reconciliation.
Enhanced to return OHLCData objects in log space by default for optimal performance.
Trading costs and slippage are applied during backtesting.
"""

import os
import logging
import hashlib
import json
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from typing import Optional, Dict, Any, Union, List, Tuple
from pathlib import Path
import pandas as pd
import yfinance as yf
import ccxt
import requests
from tiingo import TiingoClient

# Import OHLCData from src.preprocessing
from ..preprocessing import OHLCData, create_ohlc_data


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataSourceConfig:
    """Configuration for data sources and reconciliation"""
    
    def __init__(
        self,
        equities_priority: Optional[List[str]] = None,
        crypto_priority: Optional[List[str]] = None,
        discrepancy_threshold: float = 0.001,
        cache_ttl_hours: int = 24,
        cache_dir: str = "cache",
        min_sources_required: int = 2,
        config_file: Optional[str] = None
    ):
        # Load from config file if provided
        if config_file:
            config_data = self._load_config_file(config_file)
            data_sources = config_data.get('data_sources', {})
            self.equities_priority = data_sources.get('equities_priority', ['alphavantage', 'tiingo', 'yahoo'])
            self.crypto_priority = data_sources.get('crypto_priority', ['ccxt', 'yahoo'])
            self.discrepancy_threshold = data_sources.get('discrepancy_threshold', 0.001)
            self.cache_ttl_hours = data_sources.get('cache_ttl_hours', 24)
            self.cache_dir = Path(data_sources.get('cache_dir', 'cache'))
            self.min_sources_required = data_sources.get('min_sources_required', 2)
            self.api_keys = config_data.get('api_keys', {})
        else:
            # Use parameters or defaults
            self.equities_priority = equities_priority or ['alphavantage', 'tiingo', 'yahoo']
            self.crypto_priority = crypto_priority or ['ccxt', 'yahoo']
            self.discrepancy_threshold = discrepancy_threshold  # 0.1% default
            self.cache_ttl_hours = cache_ttl_hours
            self.cache_dir = Path(cache_dir)
            self.min_sources_required = min_sources_required
            self.api_keys = {}
        
        # Create cache directory if it doesn't exist
        self.cache_dir.mkdir(exist_ok=True)
    
    def _load_config_file(self, config_file: str) -> Dict[str, Any]:
        """Load configuration from JSON file"""
        try:
            with open(config_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load config file {config_file}: {e}")
            return {}


class DataAPI(ABC):
    """Abstract base class for data APIs"""
    
    def __init__(self, name: str, api_key: Optional[str] = None):
        self.name = name
        self.api_key = api_key
    
    @abstractmethod
    def fetch(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """
        Fetch OHLCV data for given symbol and date range
        
        Args:
            symbol: Trading symbol
            start: Start date (YYYY-MM-DD format)
            end: End date (YYYY-MM-DD format)
            
        Returns:
            DataFrame with columns ['Open','High','Low','Close','Volume'] and datetime index
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if API is available (has API key, etc.)"""
        pass


class AlphaVantageAPI(DataAPI):
    """Alpha Vantage API implementation"""
    
    def __init__(self, api_key: Optional[str] = None):
        api_key = api_key or os.getenv('ALPHA_VANTAGE_API_KEY')
        super().__init__('alphavantage', api_key)
    
    def is_available(self) -> bool:
        return self.api_key is not None
    
    def fetch(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        if not self.is_available():
            raise ValueError(f"Alpha Vantage API key not available")
            
        url = 'https://www.alphavantage.co/query'
        params = {
            'function': 'TIME_SERIES_DAILY_ADJUSTED',
            'symbol': symbol,
            'outputsize': 'full',
            'apikey': self.api_key
        }
        
        response = requests.get(url, params=params)
        response.raise_for_status()
        
        data = response.json()
        if 'Error Message' in data:
            raise ValueError(f"Alpha Vantage error: {data['Error Message']}")
        if 'Note' in data:
            raise ValueError(f"Alpha Vantage rate limit: {data['Note']}")
            
        time_series = data.get('Time Series (Daily)', {})
        if not time_series:
            raise ValueError(f"No data returned from Alpha Vantage for {symbol}")
            
        df = pd.DataFrame.from_dict(time_series, orient='index').astype(float)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        
        # Rename columns to standard format
        df = df.rename(columns={
            '1. open': 'Open',
            '2. high': 'High', 
            '3. low': 'Low',
            '4. close': 'Close',
            '6. volume': 'Volume'
        })
        
        # Filter date range
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        df = df[(df.index >= start_date) & (df.index <= end_date)]
        
        return df[['Open', 'High', 'Low', 'Close', 'Volume']]


class TiingoAPI(DataAPI):
    """Tiingo API implementation"""
    
    def __init__(self, api_key: Optional[str] = None):
        api_key = api_key or os.getenv('TIINGO_API_KEY')
        super().__init__('tiingo', api_key)
        self.client = None
        if self.is_available():
            config = {'api_key': api_key, 'session': True}
            self.client = TiingoClient(config)
    
    def is_available(self) -> bool:
        return self.api_key is not None and TiingoClient is not None
    
    def fetch(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        if not self.is_available() or self.client is None:
            raise ValueError(f"Tiingo API key not available or tiingo package not installed")
            
        try:
            df = self.client.get_dataframe(
                symbol,
                frequency='daily',
                startDate=start,
                endDate=end
            )
            
            if df.empty:
                raise ValueError(f"No data returned from Tiingo for {symbol}")
                
            df.index = pd.to_datetime(df.index)
            
            # Rename columns to standard format
            df = df.rename(columns={
                'open': 'Open',
                'high': 'High',
                'low': 'Low', 
                'close': 'Close',
                'volume': 'Volume'
            })
            
            return df[['Open', 'High', 'Low', 'Close', 'Volume']]
            
        except Exception as e:
            raise ValueError(f"Tiingo API error for {symbol}: {e}")


class YahooFinanceAPI(DataAPI):
    """Yahoo Finance API implementation"""
    
    def __init__(self):
        super().__init__('yahoo')
    
    def is_available(self) -> bool:
        return True  # No API key required
    
    def fetch(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        try:
            data = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
            
            if data is None or data.empty:
                raise ValueError(f"No data returned from Yahoo Finance for {symbol}")
            
            # Handle MultiIndex columns from yfinance
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            
            # Ensure standard column names
            required_cols = ['Open', 'High', 'Low', 'Close']
            missing_cols = [col for col in required_cols if col not in data.columns]
            if missing_cols:
                raise ValueError(f"Missing columns {missing_cols} from Yahoo Finance for {symbol}")
            
            # Select available columns
            available_cols = [col for col in ['Open', 'High', 'Low', 'Close', 'Volume'] if col in data.columns]
            data = data[available_cols]
            
            # Remove rows with all NaN values
            data = data.dropna(how='all')
            
            if data.empty:
                raise ValueError(f"No valid data remaining from Yahoo Finance for {symbol}")
            
            return data
            
        except Exception as e:
            raise ValueError(f"Yahoo Finance API error for {symbol}: {e}")


class CCXTAPI(DataAPI):
    """CCXT API implementation for cryptocurrency data"""
    
    def __init__(self, exchange_id: str = 'binance'):
        super().__init__('ccxt')
        self.exchange_id = exchange_id
        self.exchange = None
    
    def is_available(self) -> bool:
        return hasattr(ccxt, self.exchange_id)
    
    def fetch(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        if not self.is_available():
            raise ValueError(f"CCXT exchange {self.exchange_id} not available")
            
        try:
            if self.exchange is None:
                exchange_class = getattr(ccxt, self.exchange_id)
                self.exchange = exchange_class({})
            
            since = self.exchange.parse8601(f"{start}T00:00:00Z")
            end_ts = self.exchange.parse8601(f"{end}T23:59:59Z")
            
            all_ohlcv = []
            current_since = since
            
            # Fetch data in chunks if needed
            while current_since < end_ts:
                ohlcv = self.exchange.fetch_ohlcv(symbol, '1d', since=current_since, limit=1000)
                if not ohlcv:
                    break
                    
                all_ohlcv.extend(ohlcv)
                current_since = ohlcv[-1][0] + 86400000  # Add 1 day in ms
                
                if len(ohlcv) < 1000:
                    break
            
            if not all_ohlcv:
                raise ValueError(f"No data returned from CCXT for {symbol}")
            
            df = pd.DataFrame(all_ohlcv, columns=[
                'timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'
            ])
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Filter to exact date range
            start_date = pd.to_datetime(start)
            end_date = pd.to_datetime(end)
            df = df[(df.index >= start_date) & (df.index <= end_date)]
            
            return df[['Open', 'High', 'Low', 'Close', 'Volume']]
            
        except Exception as e:
            raise ValueError(f"CCXT API error for {symbol}: {e}")


class DataFetcher:
    """Multi-source data fetcher with automatic reconciliation and caching"""

    columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    
    def __init__(self, config: Optional[DataSourceConfig] = None, config_file: str = 'config.json'):
        """Initialize the DataFetcher with multi-source support"""
        # Try to load from config file if no config provided
        if config is None:
            self.config = DataSourceConfig(config_file=config_file)
        else:
            self.config = config
        self.exchanges = {}
        
        # Initialize available APIs with API keys from config
        api_keys = getattr(self.config, 'api_keys', {})
        self.apis = {
            'alphavantage': AlphaVantageAPI(api_keys.get('alpha_vantage')),
            'tiingo': TiingoAPI(api_keys.get('tiingo')),
            'yahoo': YahooFinanceAPI(),
            'ccxt': CCXTAPI()
        }
    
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
        Downloads historical data with multi-source reconciliation
        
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
        # Convert dates to strings for API calls
        start_str = start.strftime('%Y-%m-%d') if isinstance(start, date) else str(start)
        end_str = end.strftime('%Y-%m-%d') if isinstance(end, date) else str(end)
        
        # Check cache first
        cached_data = self._get_cached_data(symbol, start_str, end_str)
        if cached_data is not None:
            logger.info(f"Using cached data for {symbol} from {start_str} to {end_str}")
            data = cached_data
        else:
            # Fetch from multiple sources and reconcile
            data = self._fetch_and_reconcile(symbol, start_str, end_str)
            
            # Cache the result
            self._cache_data(symbol, start_str, end_str, data)
        
        # Validate data quality
        data = self._validate_data_quality(data, symbol)
        
        # Return appropriate format based on parameters
        if return_ohlc_data:
            return create_ohlc_data(
                dataframe=data,
                symbol=symbol,
                timeframe=interval,
                log_space=log_space
            )
        else:
            return data
    
    def get_historical_simple(
        self, 
        symbol: str, 
        start: date, 
        end: date,
        source_name: str = 'yahoo',
        interval: str = "1d",
        return_ohlc_data: bool = True,
        log_space: bool = True
    ) -> Union[OHLCData, pd.DataFrame]:
        """
        Downloads historical data from a single source (renamed from get_historical)
        
        Args:
            symbol: Trading symbol (e.g., 'AAPL', 'BTC-USD')
            start: Start date for data
            end: End date for data
            source_name: Data source to use ('yahoo', 'alphavantage', 'tiingo', 'ccxt')
            interval: Data interval ('1d', '1h', etc.)
            return_ohlc_data: If True, return OHLCData object; if False, return DataFrame (legacy)
            log_space: If True and return_ohlc_data=True, return data in log space (default)
            
        Returns:
            OHLCData object (default, optimized for performance) or DataFrame (legacy compatibility)
        """
        # Convert dates to strings
        start_str = start.strftime('%Y-%m-%d') if isinstance(start, date) else str(start)
        end_str = end.strftime('%Y-%m-%d') if isinstance(end, date) else str(end)
        
        # Get API and fetch data
        api = self.apis.get(source_name)
        if not api or not api.is_available():
            raise ValueError(f"Source '{source_name}' is not available")
            
        data = api.fetch(symbol, start_str, end_str)
        
        # Validate data quality
        data = self._validate_data_quality(data, symbol)
        
        # Return appropriate format based on parameters
        if return_ohlc_data:
            return create_ohlc_data(
                dataframe=data,
                symbol=symbol,
                timeframe=interval,
                log_space=log_space
            )
        else:
            return data
            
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
        result = self.get_historical_simple(
            symbol=symbol,
            start=start,
            end=end,
            source_name='yahoo',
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
    
    def _get_cache_path(self, symbol: str, start: str, end: str, source: str = 'consolidated') -> Path:
        """Generate cache file path for given parameters"""
        cache_key = f"{symbol}_{start}_{end}_{source}"
        return self.config.cache_dir / f"{cache_key}.parquet"
    
    def _is_cache_valid(self, cache_path: Path) -> bool:
        """Check if cache file is valid (exists and within TTL)"""
        if not cache_path.exists():
            return False
            
        # Check TTL
        file_time = datetime.fromtimestamp(cache_path.stat().st_mtime)
        ttl_delta = timedelta(hours=self.config.cache_ttl_hours)
        return datetime.now() - file_time < ttl_delta
    
    def _get_cached_data(self, symbol: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """Retrieve cached data if available and valid"""
        cache_path = self._get_cache_path(symbol, start, end)
        
        if self._is_cache_valid(cache_path):
            try:
                return pd.read_parquet(cache_path)
            except Exception as e:
                logger.warning(f"Failed to read cache for {symbol}: {e}")
                # Remove corrupted cache file
                cache_path.unlink(missing_ok=True)
        
        return None
    
    def _cache_data(self, symbol: str, start: str, end: str, data: pd.DataFrame):
        """Cache data to disk"""
        cache_path = self._get_cache_path(symbol, start, end)
        
        try:
            data.to_parquet(cache_path)
            logger.debug(f"Cached data for {symbol} to {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to cache data for {symbol}: {e}")
    
    def _determine_source_priority(self, symbol: str) -> List[str]:
        """Determine source priority based on symbol type"""
        # Simple heuristic: crypto symbols usually contain '-' or '/'
        if '-' in symbol or '/' in symbol or symbol.endswith('USDT') or symbol.endswith('USD'):
            return self.config.crypto_priority
        else:
            return self.config.equities_priority
    
    def _fetch_from_sources(self, symbol: str, start: str, end: str) -> Dict[str, pd.DataFrame]:
        """Fetch data from multiple sources"""
        priority_sources = self._determine_source_priority(symbol)
        results = {}
        
        for source_name in priority_sources:
            api = self.apis.get(source_name)
            if not api or not api.is_available():
                logger.debug(f"Source '{source_name}' not available for {symbol}")
                continue
                
            try:
                data = api.fetch(symbol, start, end)
                if not data.empty:
                    results[source_name] = data
                    logger.info(f"Successfully fetched {len(data)} rows from {source_name} for {symbol}")
                else:
                    logger.warning(f"No data returned from {source_name} for {symbol}")
            except Exception as e:
                logger.warning(f"Failed to fetch from {source_name} for {symbol}: {e}")
                continue
        
        return results
    
    def _compute_discrepancy(self, val1: Any, val2: Any) -> float:
        """Compute relative discrepancy between two values"""
        if pd.isna(val1) or pd.isna(val2) or val2 == 0:
            return float('inf')
        return abs((float(val1) - float(val2)) / float(val2))
    
    def _compare_pairwise(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Compare data from multiple sources pairwise"""
        if len(data_dict) < 2:
            return {'discrepancies': {}, 'consensus': list(data_dict.keys())[0] if data_dict else None}
        
        sources = list(data_dict.keys())
        discrepancies = {}
        consensus_votes = {}
        
        # Compare each pair of sources
        for i, source1 in enumerate(sources):
            for j, source2 in enumerate(sources[i+1:], i+1):
                df1, df2 = data_dict[source1], data_dict[source2]
                
                # Align dates
                common_dates = df1.index.intersection(df2.index)
                if len(common_dates) == 0:
                    continue
                    
                pair_key = f"{source1}_vs_{source2}"
                pair_discrepancies = {}
                
                for col in ['Open', 'High', 'Low', 'Close']:
                    if col in df1.columns and col in df2.columns:
                        discrepancies_series = []
                        for date in common_dates:
                            val1 = df1.loc[date, col]
                            val2 = df2.loc[date, col]
                            discrepancy = self._compute_discrepancy(val1, val2)
                            discrepancies_series.append(discrepancy)
                        
                        avg_discrepancy = sum(d for d in discrepancies_series if d != float('inf')) / len(discrepancies_series)
                        pair_discrepancies[col] = avg_discrepancy
                        
                        # Vote for consensus if discrepancy is low
                        if avg_discrepancy < self.config.discrepancy_threshold:
                            consensus_votes[f"{source1}_{source2}"] = consensus_votes.get(f"{source1}_{source2}", 0) + 1
                
                discrepancies[pair_key] = pair_discrepancies
        
        # Determine consensus
        consensus_source = None
        source_scores = {}
        if discrepancies:
            # Simple consensus: pick source with most agreements
            source_scores = {source: 0 for source in sources}
            for pair, score in consensus_votes.items():
                for source in pair.split('_'):
                    if source in source_scores:
                        source_scores[source] += score
            
            if source_scores:
                consensus_source = max(source_scores.keys(), key=lambda x: source_scores[x])
        
        return {
            'discrepancies': discrepancies,
            'consensus': consensus_source,
            'source_scores': source_scores
        }
    
    def _fetch_and_reconcile(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """Fetch data from multiple sources and reconcile discrepancies"""
        # Fetch from all available sources
        source_data = self._fetch_from_sources(symbol, start, end)
        
        if not source_data:
            raise ValueError(f"No data sources available for {symbol}")
        
        if len(source_data) == 1:
            # Only one source available, use it directly
            source_name = list(source_data.keys())[0]
            logger.info(f"Using single source '{source_name}' for {symbol}")
            return list(source_data.values())[0]
        
        # Compare sources and find consensus
        comparison = self._compare_pairwise(source_data)
        
        # Log discrepancies
        self._log_discrepancies(symbol, comparison)
        
        # Select best data source
        consensus_source = comparison['consensus']
        if consensus_source and consensus_source in source_data:
            logger.info(f"Using consensus source '{consensus_source}' for {symbol}")
            return source_data[consensus_source]
        else:
            # Fall back to priority order
            priority_sources = self._determine_source_priority(symbol)
            for source in priority_sources:
                if source in source_data:
                    logger.info(f"Using fallback source '{source}' for {symbol}")
                    return source_data[source]
            
            # Should not reach here, but return first available
            first_source = list(source_data.keys())[0]
            logger.warning(f"Using first available source '{first_source}' for {symbol}")
            return source_data[first_source]
    
    def _log_discrepancies(self, symbol: str, comparison: Dict[str, Any]):
        """Log discrepancy information"""
        discrepancies = comparison.get('discrepancies', {})
        
        if not discrepancies:
            return
            
        logger.info(f"Data source comparison for {symbol}:")
        for pair, disc_dict in discrepancies.items():
            for field, discrepancy in disc_dict.items():
                if discrepancy > self.config.discrepancy_threshold:
                    logger.warning(f"  {pair} {field}: {discrepancy:.4f} (>{self.config.discrepancy_threshold:.4f})")
                else:
                    logger.debug(f"  {pair} {field}: {discrepancy:.4f}")
    
    def _validate_data_quality(self, data: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Validate and clean data quality"""
        initial_rows = len(data)
        
        # Remove rows with negative or zero prices
        price_cols = ['Open', 'High', 'Low', 'Close']
        for col in price_cols:
            if col in data.columns:
                data = data[data[col] > 0]
        
        # Remove rows with NaN in essential columns
        essential_cols = [col for col in price_cols if col in data.columns]
        data = data.dropna(subset=essential_cols)
        
        # Check for sudden price jumps (> 20% daily change)
        if 'Close' in data.columns and len(data) > 1:
            daily_returns = data['Close'].pct_change().abs()
            outlier_threshold = 0.20  # 20% daily change threshold
            outliers = daily_returns > outlier_threshold
            
            if outliers.any():
                outlier_dates = data.index[outliers]
                logger.warning(f"Found {len(outlier_dates)} potential outliers in {symbol} (>{outlier_threshold*100:.0f}% daily change)")
                # Note: We don't remove outliers automatically, just log them
        
        final_rows = len(data)
        if final_rows < initial_rows:
            logger.info(f"Data quality filter removed {initial_rows - final_rows} rows for {symbol}")
        
        if data.empty:
            raise ValueError(f"No valid data remaining for {symbol} after quality validation")
        
        return data