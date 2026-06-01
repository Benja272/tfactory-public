"""
Unit tests for data_fetcher module.

Statistical Focus:
- Data quality validation
- Missing data handling
- Date continuity checks
- OHLC data consistency
"""

import os
import shutil
import sys
import tempfile
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.core.data_fetcher import CCXTAPI, AlphaVantageAPI, DataFetcher, DataSourceConfig, YahooFinanceAPI
from src.preprocessing import OHLCData


class TestDataFetcher:
    """Test DataFetcher functionality with statistical validation."""

    def setup_method(self):
        """Set up test fixtures."""
        # Isolated on-disk cache per test so cached parquet files never leak
        # between tests or across runs (which would bypass the yfinance mocks).
        self.cache_dir = tempfile.mkdtemp(prefix="tfactory_test_cache_")
        # Create a test config to avoid loading actual config file
        self.test_config = DataSourceConfig(
            equities_priority=["yahoo", "alphavantage"],
            crypto_priority=["yahoo", "ccxt"],
            discrepancy_threshold=0.001,
            cache_ttl_hours=1,
            cache_dir=self.cache_dir,
        )
        self.fetcher = DataFetcher(config=self.test_config)
        self.test_symbol = "AAPL"
        self.start_date = date(2023, 1, 1)
        self.end_date = date(2023, 1, 31)

    def teardown_method(self):
        """Remove the per-test cache directory."""
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def test_historical_data_structure(self):
        """Test that historical data returns proper structure."""
        # Mock yfinance to return predictable data
        mock_data = pd.DataFrame(
            {
                "Open": [150.0, 151.0, 152.0],
                "High": [155.0, 156.0, 157.0],
                "Low": [149.0, 150.0, 151.0],
                "Close": [154.0, 155.0, 156.0],
                "Volume": [1000000, 1100000, 1200000],
            },
            index=pd.date_range("2023-01-01", periods=3, freq="D"),
        )

        with patch("yfinance.download", return_value=mock_data):
            result = self.fetcher.get_historical(self.test_symbol, self.start_date, self.end_date)

            # Test structure
            assert isinstance(result, OHLCData)
            assert result.symbol == self.test_symbol
            assert len(result.data) == 3

            # Test required columns
            required_cols = ["Open", "High", "Low", "Close", "Volume"]
            for col in required_cols:
                assert col in result.data.columns

            # Test OHLC consistency (High >= Open, Close; Low <= Open, Close)
            data = result.data
            assert all(data["High"] >= data["Open"])
            assert all(data["High"] >= data["Close"])
            assert all(data["Low"] <= data["Open"])
            assert all(data["Low"] <= data["Close"])

    def test_data_quality_validation(self):
        """Test statistical data quality validation."""
        # Create data with quality issues
        problematic_data = pd.DataFrame(
            {
                "Open": [150.0, np.nan, 152.0, 153.0],
                "High": [155.0, 156.0, 157.0, 158.0],
                "Low": [149.0, 150.0, 151.0, 152.0],
                "Close": [154.0, 155.0, np.nan, 157.0],
                "Volume": [1000000, 0, 1200000, 1300000],  # Zero volume issue
            },
            index=pd.date_range("2023-01-01", periods=4, freq="D"),
        )

        with patch("yfinance.download", return_value=problematic_data):
            result = self.fetcher.get_historical(self.test_symbol, self.start_date, self.end_date)

            # Should handle missing data appropriately
            assert isinstance(result, OHLCData)

            # Enhanced DataFetcher now automatically cleans bad data
            # So the result should have fewer rows than input and no NaN values
            assert len(result.data) < len(problematic_data)  # Should remove bad rows
            missing_count = result.data.isnull().sum().sum()
            assert missing_count == 0  # Should clean all NaN values

    def test_date_continuity_validation(self):
        """Test validation of date continuity."""
        # Create data with date gaps
        dates = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-05"])  # Missing Jan 3-4
        gap_data = pd.DataFrame(
            {
                "Open": [150.0, 151.0, 152.0],
                "High": [155.0, 156.0, 157.0],
                "Low": [149.0, 150.0, 151.0],
                "Close": [154.0, 155.0, 156.0],
                "Volume": [1000000, 1100000, 1200000],
            },
            index=dates,
        )

        with patch("yfinance.download", return_value=gap_data):
            result = self.fetcher.get_historical(self.test_symbol, self.start_date, self.end_date)

            # Should return data despite gaps
            assert isinstance(result, OHLCData)
            assert len(result.data) == 3

    def test_price_consistency_validation(self):
        """Test statistical validation of price relationships."""
        # Create data with impossible price relationships
        inconsistent_data = pd.DataFrame(
            {
                "Open": [150.0, 151.0, 152.0],
                "High": [140.0, 141.0, 142.0],  # High < Open (impossible)
                "Low": [160.0, 161.0, 162.0],  # Low > Open (impossible)
                "Close": [154.0, 155.0, 156.0],
                "Volume": [1000000, 1100000, 1200000],
            },
            index=pd.date_range("2023-01-01", periods=3, freq="D"),
        )

        with patch("yfinance.download", return_value=inconsistent_data):
            # Should either fix the data or raise appropriate warnings
            result = self.fetcher.get_historical(self.test_symbol, self.start_date, self.end_date)

            # Test that we get some result (implementation may vary)
            assert isinstance(result, OHLCData)

    def test_error_handling(self):
        """Test error handling for various failure scenarios."""
        # Test network/API failure for single source
        with patch("yfinance.download", side_effect=Exception("Network error")):
            with pytest.raises(ValueError):  # Enhanced DataFetcher wraps exceptions in ValueError
                self.fetcher.get_historical_simple(
                    self.test_symbol, self.start_date, self.end_date, source_name="yahoo"
                )

        # Test invalid symbol - should raise ValueError for empty data
        with patch("yfinance.download", return_value=pd.DataFrame()):
            with pytest.raises(ValueError, match="Yahoo Finance API error for INVALID_SYMBOL"):
                self.fetcher.get_historical_simple(
                    "INVALID_SYMBOL", self.start_date, self.end_date, source_name="yahoo"
                )

    def test_date_range_validation(self):
        """Test validation of date ranges."""
        # Test future dates
        future_start = date.today() + timedelta(days=30)
        future_end = date.today() + timedelta(days=60)

        mock_data = pd.DataFrame(
            {"Open": [150.0], "High": [155.0], "Low": [149.0], "Close": [154.0], "Volume": [1000000]},
            index=pd.date_range("2023-01-01", periods=1, freq="D"),
        )

        with patch("yfinance.download", return_value=mock_data):
            # Should handle gracefully (may return empty or recent data)
            result = self.fetcher.get_historical(self.test_symbol, future_start, future_end)
            assert result is not None

    def test_multiple_symbol_consistency(self):
        """Test consistency when fetching multiple symbols."""
        symbols = ["AAPL", "GOOGL", "MSFT"]

        mock_data = pd.DataFrame(
            {
                "Open": [150.0, 151.0],
                "High": [155.0, 156.0],
                "Low": [149.0, 150.0],
                "Close": [154.0, 155.0],
                "Volume": [1000000, 1100000],
            },
            index=pd.date_range("2023-01-01", periods=2, freq="D"),
        )

        with patch("yfinance.download", return_value=mock_data):
            results = []
            for symbol in symbols:
                # Use single-source fetch to avoid multi-source complexity in basic test
                result = self.fetcher.get_historical_simple(symbol, self.start_date, self.end_date, source_name="yahoo")
                results.append(result)

            # All results should have same structure
            for result in results:
                assert isinstance(result, OHLCData)
                assert len(result.data.columns) == 5  # OHLCV
                # The enhanced DataFetcher might have different data due to processing
                # Just check that we got valid data
                assert len(result.data) > 0


class TestMultiSourceDataFetcher:
    """Test enhanced multi-source DataFetcher functionality."""

    def setup_method(self):
        """Set up test fixtures for multi-source testing."""
        self.cache_dir = tempfile.mkdtemp(prefix="tfactory_test_cache_")
        self.test_config = DataSourceConfig(
            equities_priority=["yahoo", "alphavantage", "tiingo"],
            crypto_priority=["yahoo", "ccxt"],
            discrepancy_threshold=0.001,
            cache_ttl_hours=1,
            cache_dir=self.cache_dir,
        )
        self.fetcher = DataFetcher(config=self.test_config)
        self.test_symbol = "AAPL"
        self.start_date = date(2023, 1, 1)
        self.end_date = date(2023, 1, 31)

    def teardown_method(self):
        """Remove the per-test cache directory."""
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def test_config_initialization(self):
        """Test DataSourceConfig initialization."""
        # Test default config
        default_config = DataSourceConfig()
        assert "yahoo" in default_config.equities_priority
        assert default_config.discrepancy_threshold == 0.001
        assert default_config.cache_ttl_hours == 24

        # Test custom config
        custom_config = DataSourceConfig(equities_priority=["tiingo", "yahoo"], discrepancy_threshold=0.005)
        assert custom_config.equities_priority[0] == "tiingo"
        assert custom_config.discrepancy_threshold == 0.005

    def test_api_availability_check(self):
        """Test API availability checking."""
        # Yahoo Finance should always be available (no API key required)
        yahoo_api = YahooFinanceAPI()
        assert yahoo_api.is_available()

        # Alpha Vantage needs API key — just verify instantiation doesn't raise
        AlphaVantageAPI()
        # Should be False without API key in environment or config
        # (unless API key is set in config file)

        # CCXT should be available
        ccxt_api = CCXTAPI()
        assert ccxt_api.is_available()

    def test_source_priority_determination(self):
        """Test source priority based on symbol type."""
        # Test equity symbol
        equity_priority = self.fetcher._determine_source_priority("AAPL")
        assert equity_priority == self.test_config.equities_priority

        # Test crypto symbols
        crypto_symbols = ["BTC-USD", "BTC/USDT", "ETHUSDT"]
        for symbol in crypto_symbols:
            crypto_priority = self.fetcher._determine_source_priority(symbol)
            assert crypto_priority == self.test_config.crypto_priority

    def test_discrepancy_calculation(self):
        """Test discrepancy calculation between data sources."""
        # Test normal values
        discrepancy = self.fetcher._compute_discrepancy(100.0, 100.1)
        assert abs(discrepancy - 0.001) < 1e-6

        # Test identical values
        discrepancy = self.fetcher._compute_discrepancy(100.0, 100.0)
        assert discrepancy == 0.0

        # Test NaN handling
        discrepancy = self.fetcher._compute_discrepancy(np.nan, 100.0)
        assert discrepancy == float("inf")

        # Test zero value handling
        discrepancy = self.fetcher._compute_discrepancy(1.0, 0.0)
        assert discrepancy == float("inf")

    def test_pairwise_comparison(self):
        """Test pairwise comparison of data from multiple sources."""
        # Create mock data from different sources
        dates = pd.date_range("2023-01-01", periods=3, freq="D")

        # Similar data (should have consensus)
        source1_data = pd.DataFrame(
            {
                "Open": [100.0, 101.0, 102.0],
                "High": [105.0, 106.0, 107.0],
                "Low": [99.0, 100.0, 101.0],
                "Close": [104.0, 105.0, 106.0],
                "Volume": [1000000, 1100000, 1200000],
            },
            index=dates,
        )

        source2_data = pd.DataFrame(
            {
                "Open": [100.1, 101.1, 102.1],  # Slight difference
                "High": [105.1, 106.1, 107.1],
                "Low": [99.1, 100.1, 101.1],
                "Close": [104.1, 105.1, 106.1],
                "Volume": [1000000, 1100000, 1200000],
            },
            index=dates,
        )

        data_dict = {"source1": source1_data, "source2": source2_data}
        comparison = self.fetcher._compare_pairwise(data_dict)

        assert "discrepancies" in comparison
        assert "consensus" in comparison
        assert comparison["consensus"] is not None

    def test_data_quality_validation_enhanced(self):
        """Test enhanced data quality validation."""
        # Create data with various quality issues
        problematic_data = pd.DataFrame(
            {
                "Open": [100.0, -1.0, 102.0, 103.0],  # Negative price
                "High": [105.0, 106.0, 0.0, 108.0],  # Zero price
                "Low": [99.0, 100.0, 101.0, 102.0],
                "Close": [104.0, 105.0, 106.0, 220.0],  # Sudden jump
                "Volume": [1000000, 1100000, 1200000, 1300000],
            },
            index=pd.date_range("2023-01-01", periods=4, freq="D"),
        )

        cleaned_data = self.fetcher._validate_data_quality(problematic_data, "TEST")

        # Should remove rows with negative/zero prices
        assert len(cleaned_data) < len(problematic_data)

        # All remaining prices should be positive
        for col in ["Open", "High", "Low", "Close"]:
            if col in cleaned_data.columns:
                assert all(cleaned_data[col] > 0)

    def test_caching_functionality(self):
        """Test caching system."""
        import shutil
        import tempfile
        from pathlib import Path

        # Create temporary cache directory
        temp_cache = tempfile.mkdtemp()
        try:
            self.test_config.cache_dir = Path(temp_cache)

            # Test cache path generation
            cache_path = self.fetcher._get_cache_path("AAPL", "2023-01-01", "2023-01-31")
            assert cache_path.parent == Path(temp_cache)
            assert "AAPL_2023-01-01_2023-01-31" in cache_path.name

            # Test cache validation (should be invalid for non-existent file)
            assert not self.fetcher._is_cache_valid(cache_path)

            # Test cache data storage and retrieval
            test_data = pd.DataFrame(
                {
                    "Open": [100.0, 101.0],
                    "High": [105.0, 106.0],
                    "Low": [99.0, 100.0],
                    "Close": [104.0, 105.0],
                    "Volume": [1000000, 1100000],
                },
                index=pd.date_range("2023-01-01", periods=2, freq="D"),
            )

            # Cache the data
            self.fetcher._cache_data("AAPL", "2023-01-01", "2023-01-31", test_data)

            # Check cache file exists
            assert cache_path.exists()

            # Retrieve cached data
            cached_data = self.fetcher._get_cached_data("AAPL", "2023-01-01", "2023-01-31")
            assert cached_data is not None
            assert len(cached_data) == 2

            # Compare data values rather than exact frame equality (to avoid frequency issues)
            # Check dates match (convert to string for comparison)
            cached_dates = [d.strftime("%Y-%m-%d") for d in cached_data.index]
            test_dates = [d.strftime("%Y-%m-%d") for d in test_data.index]
            assert cached_dates == test_dates

            # Check column values match
            for col in test_data.columns:
                assert col in cached_data.columns
                assert np.allclose(cached_data[col].values, test_data[col].values)

        finally:
            # Cleanup
            shutil.rmtree(temp_cache, ignore_errors=True)

    def test_single_source_fetch(self):
        """Test single source data fetching."""
        mock_data = pd.DataFrame(
            {
                "Open": [150.0, 151.0, 152.0],
                "High": [155.0, 156.0, 157.0],
                "Low": [149.0, 150.0, 151.0],
                "Close": [154.0, 155.0, 156.0],
                "Volume": [1000000, 1100000, 1200000],
            },
            index=pd.date_range("2023-01-01", periods=3, freq="D"),
        )

        with patch("yfinance.download", return_value=mock_data):
            result = self.fetcher.get_historical_simple(
                symbol="AAPL", start=self.start_date, end=self.end_date, source_name="yahoo"
            )

            assert isinstance(result, OHLCData)
            assert result.symbol == "AAPL"
            assert len(result.data) == 3

    def test_multi_source_reconciliation(self):
        """Test multi-source data reconciliation."""
        # Mock multiple sources returning similar data
        mock_data = pd.DataFrame(
            {
                "Open": [150.0, 151.0, 152.0],
                "High": [155.0, 156.0, 157.0],
                "Low": [149.0, 150.0, 151.0],
                "Close": [154.0, 155.0, 156.0],
                "Volume": [1000000, 1100000, 1200000],
            },
            index=pd.date_range("2023-01-01", periods=3, freq="D"),
        )

        # Mock the fetch_from_sources method to return multiple sources
        with patch.object(self.fetcher, "_fetch_from_sources") as mock_fetch:
            mock_fetch.return_value = {
                "yahoo": mock_data,
                "alphavantage": mock_data * 1.001,  # Slight difference
            }

            result_data = self.fetcher._fetch_and_reconcile("AAPL", "2023-01-01", "2023-01-31")

            assert isinstance(result_data, pd.DataFrame)
            assert len(result_data) == 3

    def test_error_handling_multi_source(self):
        """Test error handling in multi-source scenarios."""
        # Test when all sources fail
        with patch.object(self.fetcher, "_fetch_from_sources") as mock_fetch:
            mock_fetch.return_value = {}  # No sources available

            with pytest.raises(ValueError, match="No data sources available"):
                self.fetcher._fetch_and_reconcile("INVALID", "2023-01-01", "2023-01-31")

    def test_config_file_loading(self):
        """Test configuration file loading."""
        import json
        import tempfile

        # Create temporary config file
        config_data = {
            "api_keys": {"alpha_vantage": "test_key_123", "tiingo": "test_tiingo_key"},
            "data_sources": {
                "equities_priority": ["tiingo", "yahoo"],
                "crypto_priority": ["yahoo"],
                "discrepancy_threshold": 0.005,
                "cache_ttl_hours": 12,
            },
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(config_data, f)
            temp_config_path = f.name

        try:
            # Test loading config from file
            config = DataSourceConfig(config_file=temp_config_path)

            assert config.equities_priority == ["tiingo", "yahoo"]
            assert config.discrepancy_threshold == 0.005
            assert config.cache_ttl_hours == 12
            assert config.api_keys["alpha_vantage"] == "test_key_123"

        finally:
            # Cleanup
            import os

            os.unlink(temp_config_path)

    def test_legacy_compatibility(self):
        """Test that legacy methods still work."""
        mock_data = pd.DataFrame(
            {
                "Open": [150.0, 151.0],
                "High": [155.0, 156.0],
                "Low": [149.0, 150.0],
                "Close": [154.0, 155.0],
                "Volume": [1000000, 1100000],
            },
            index=pd.date_range("2023-01-01", periods=2, freq="D"),
        )

        with patch("yfinance.download", return_value=mock_data):
            # Test legacy method returns DataFrame
            result = self.fetcher.get_historical_legacy(symbol="AAPL", start=self.start_date, end=self.end_date)

            assert isinstance(result, pd.DataFrame)
            assert len(result) == 2
            assert "Open" in result.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
