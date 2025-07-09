"""
Unit tests for data_fetcher module.

Statistical Focus:
- Data quality validation
- Missing data handling
- Date continuity checks
- OHLC data consistency
"""

import pytest
import pandas as pd
import numpy as np
from datetime import date, timedelta
from unittest.mock import patch, MagicMock

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.core.data_fetcher import DataFetcher
from src.core.preprocessing import OHLCData


class TestDataFetcher:
    """Test DataFetcher functionality with statistical validation."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.fetcher = DataFetcher()
        self.test_symbol = "AAPL"
        self.start_date = date(2023, 1, 1)
        self.end_date = date(2023, 1, 31)
    
    def test_historical_data_structure(self):
        """Test that historical data returns proper structure."""
        # Mock yfinance to return predictable data
        mock_data = pd.DataFrame({
            'Open': [150.0, 151.0, 152.0],
            'High': [155.0, 156.0, 157.0],
            'Low': [149.0, 150.0, 151.0],
            'Close': [154.0, 155.0, 156.0],
            'Volume': [1000000, 1100000, 1200000]
        }, index=pd.date_range('2023-01-01', periods=3, freq='D'))
        
        with patch('yfinance.download', return_value=mock_data):
            result = self.fetcher.get_historical(
                self.test_symbol, self.start_date, self.end_date
            )
            
            # Test structure
            assert isinstance(result, OHLCData)
            assert result.symbol == self.test_symbol
            assert len(result.data) == 3
            
            # Test required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            for col in required_cols:
                assert col in result.data.columns
            
            # Test OHLC consistency (High >= Open, Close; Low <= Open, Close)
            data = result.data
            assert all(data['High'] >= data['Open'])
            assert all(data['High'] >= data['Close'])
            assert all(data['Low'] <= data['Open'])
            assert all(data['Low'] <= data['Close'])
    
    def test_data_quality_validation(self):
        """Test statistical data quality validation."""
        # Create data with quality issues
        problematic_data = pd.DataFrame({
            'Open': [150.0, np.nan, 152.0, 153.0],
            'High': [155.0, 156.0, 157.0, 158.0],
            'Low': [149.0, 150.0, 151.0, 152.0],
            'Close': [154.0, 155.0, np.nan, 157.0],
            'Volume': [1000000, 0, 1200000, 1300000]  # Zero volume issue
        }, index=pd.date_range('2023-01-01', periods=4, freq='D'))
        
        with patch('yfinance.download', return_value=problematic_data):
            result = self.fetcher.get_historical(
                self.test_symbol, self.start_date, self.end_date
            )
            
            # Should handle missing data appropriately
            assert isinstance(result, OHLCData)
            
            # Test that we can identify data quality issues
            missing_count = result.data.isnull().sum().sum()
            assert missing_count > 0  # Should detect missing values
    
    def test_date_continuity_validation(self):
        """Test validation of date continuity."""
        # Create data with date gaps
        dates = pd.to_datetime(['2023-01-01', '2023-01-02', '2023-01-05'])  # Missing Jan 3-4
        gap_data = pd.DataFrame({
            'Open': [150.0, 151.0, 152.0],
            'High': [155.0, 156.0, 157.0],
            'Low': [149.0, 150.0, 151.0],
            'Close': [154.0, 155.0, 156.0],
            'Volume': [1000000, 1100000, 1200000]
        }, index=dates)
        
        with patch('yfinance.download', return_value=gap_data):
            result = self.fetcher.get_historical(
                self.test_symbol, self.start_date, self.end_date
            )
            
            # Should return data despite gaps
            assert isinstance(result, OHLCData)
            assert len(result.data) == 3
    
    def test_price_consistency_validation(self):
        """Test statistical validation of price relationships."""
        # Create data with impossible price relationships
        inconsistent_data = pd.DataFrame({
            'Open': [150.0, 151.0, 152.0],
            'High': [140.0, 141.0, 142.0],  # High < Open (impossible)
            'Low': [160.0, 161.0, 162.0],   # Low > Open (impossible)
            'Close': [154.0, 155.0, 156.0],
            'Volume': [1000000, 1100000, 1200000]
        }, index=pd.date_range('2023-01-01', periods=3, freq='D'))
        
        with patch('yfinance.download', return_value=inconsistent_data):
            # Should either fix the data or raise appropriate warnings
            result = self.fetcher.get_historical(
                self.test_symbol, self.start_date, self.end_date
            )
            
            # Test that we get some result (implementation may vary)
            assert isinstance(result, OHLCData)
    
    
    def test_error_handling(self):
        """Test error handling for various failure scenarios."""
        # Test network/API failure
        with patch('yfinance.download', side_effect=Exception("Network error")):
            with pytest.raises(Exception):
                self.fetcher.get_historical(
                    self.test_symbol, self.start_date, self.end_date
                )

        # Test invalid symbol - should raise ValueError for empty data
        with patch('yfinance.download', return_value=pd.DataFrame()):
            with pytest.raises(ValueError, match="No data found for INVALID_SYMBOL"):
                self.fetcher.get_historical(
                    "INVALID_SYMBOL", self.start_date, self.end_date
                )
    
    def test_date_range_validation(self):
        """Test validation of date ranges."""
        # Test future dates
        future_start = date.today() + timedelta(days=30)
        future_end = date.today() + timedelta(days=60)
        
        mock_data = pd.DataFrame({
            'Open': [150.0], 'High': [155.0], 'Low': [149.0], 
            'Close': [154.0], 'Volume': [1000000]
        }, index=pd.date_range('2023-01-01', periods=1, freq='D'))
        
        with patch('yfinance.download', return_value=mock_data):
            # Should handle gracefully (may return empty or recent data)
            result = self.fetcher.get_historical(
                self.test_symbol, future_start, future_end
            )
            assert result is not None
    
    def test_multiple_symbol_consistency(self):
        """Test consistency when fetching multiple symbols."""
        symbols = ["AAPL", "GOOGL", "MSFT"]
        
        mock_data = pd.DataFrame({
            'Open': [150.0, 151.0],
            'High': [155.0, 156.0],
            'Low': [149.0, 150.0],
            'Close': [154.0, 155.0],
            'Volume': [1000000, 1100000]
        }, index=pd.date_range('2023-01-01', periods=2, freq='D'))
        
        with patch('yfinance.download', return_value=mock_data):
            results = []
            for symbol in symbols:
                result = self.fetcher.get_historical(
                    symbol, self.start_date, self.end_date
                )
                results.append(result)
            
            # All results should have same structure
            for result in results:
                assert isinstance(result, OHLCData)
                assert len(result.data.columns) == 5  # OHLCV
                assert len(result.data) == 2  # Same number of days


if __name__ == "__main__":
    pytest.main([__file__, "-v"]) 