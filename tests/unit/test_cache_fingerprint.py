"""
Unit tests for cache fingerprinting system.

Tests fingerprint generation consistency, metadata extraction, and hash collision detection.
"""

import hashlib
import os
import sys
from typing import Any, Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import pandas as pd

from src.core.tester import PositionSizingConfig, WalkForwardConfig, WindowType
from src.preprocessing import MetricType, OHLCData, create_ohlc_data


class TestDataMetadataExtraction:
    """Test metadata extraction from OHLCData objects."""

    def setup_method(self):
        """Setup test data."""
        # Create sample OHLC data
        dates = pd.date_range(start="2020-01-01", end="2023-12-31", freq="D")
        n_rows = len(dates)

        # Create synthetic price data
        base_price = 100.0
        returns = np.random.normal(0, 0.02, n_rows)
        prices = base_price * np.exp(np.cumsum(returns))

        # Create OHLCV DataFrame
        self.test_df = pd.DataFrame(
            {
                "Open": prices,
                "High": prices * (1 + np.abs(np.random.normal(0, 0.01, n_rows))),
                "Low": prices * (1 - np.abs(np.random.normal(0, 0.01, n_rows))),
                "Close": prices,
                "Volume": np.random.lognormal(10, 0.5, n_rows),
            },
            index=dates,
        )

        self.ohlc_data = create_ohlc_data(self.test_df, symbol="BTC-USD", timeframe="1d", log_space=False)

    def test_extract_data_metadata(self):
        """Test extraction of metadata from OHLCData."""
        # This function will be implemented in fingerprint.py
        expected_metadata = {
            "symbol": "BTC-USD",
            "timeframe": "1d",
            "start_date": "2020-01-01",
            "end_date": "2023-12-31",
            "n_rows": len(self.test_df),
        }

        # Mock implementation for testing
        def extract_data_metadata(ohlc_data: OHLCData) -> Dict[str, Any]:
            data = ohlc_data.data
            return {
                "symbol": ohlc_data.symbol,
                "timeframe": ohlc_data.timeframe,
                "start_date": data.index[0].strftime("%Y-%m-%d"),
                "end_date": data.index[-1].strftime("%Y-%m-%d"),
                "n_rows": len(data),
            }

        metadata = extract_data_metadata(self.ohlc_data)

        assert metadata["symbol"] == expected_metadata["symbol"]
        assert metadata["timeframe"] == expected_metadata["timeframe"]
        assert metadata["start_date"] == expected_metadata["start_date"]
        assert metadata["end_date"] == expected_metadata["end_date"]
        assert metadata["n_rows"] == expected_metadata["n_rows"]
        assert isinstance(metadata["n_rows"], int)

    def test_metadata_consistency(self):
        """Test that metadata extraction is consistent across calls."""

        def extract_data_metadata(ohlc_data: OHLCData) -> Dict[str, Any]:
            data = ohlc_data.data
            return {
                "symbol": ohlc_data.symbol,
                "timeframe": ohlc_data.timeframe,
                "start_date": data.index[0].strftime("%Y-%m-%d"),
                "end_date": data.index[-1].strftime("%Y-%m-%d"),
                "n_rows": len(data),
            }

        metadata1 = extract_data_metadata(self.ohlc_data)
        metadata2 = extract_data_metadata(self.ohlc_data)

        assert metadata1 == metadata2


class TestConfigHashing:
    """Test configuration hashing for fingerprinting."""

    def setup_method(self):
        """Setup test configurations."""
        self.wf_config = WalkForwardConfig(
            train_size=150,
            step_size=80,
            window_type=WindowType.INCREMENTAL,
            metric=MetricType.ROMAD,
            n_permutations=1000,
        )

        self.sizing_config = PositionSizingConfig(min_trades_for_sizing=30, n_clusters=10, max_dd_threshold=0.15)

    def test_config_hash_generation(self):
        """Test configuration hash generation."""

        def generate_config_hash(wf_config: WalkForwardConfig, sizing_config: PositionSizingConfig) -> str:
            """Generate hash from configuration objects."""
            config_dict = {
                "wf_config": {
                    "train_size": wf_config.train_size,
                    "step_size": wf_config.step_size,
                    "window_type": wf_config.window_type.value,
                    "metric": wf_config.metric.value,
                    "n_permutations": wf_config.n_permutations,
                },
                "sizing_config": {
                    "min_trades_for_sizing": sizing_config.min_trades_for_sizing,
                    "n_clusters": sizing_config.n_clusters,
                    "max_dd_threshold": sizing_config.max_dd_threshold,
                },
            }

            # Create deterministic string representation
            config_str = str(sorted(str(config_dict).encode()))
            return hashlib.md5(config_str.encode()).hexdigest()[:8]

        hash1 = generate_config_hash(self.wf_config, self.sizing_config)
        hash2 = generate_config_hash(self.wf_config, self.sizing_config)

        assert hash1 == hash2
        assert len(hash1) == 8
        assert isinstance(hash1, str)

    def test_config_hash_changes_with_parameters(self):
        """Test that config hash changes when parameters change."""

        def generate_config_hash(wf_config: WalkForwardConfig, sizing_config: PositionSizingConfig) -> str:
            config_dict = {
                "wf_config": {
                    "train_size": wf_config.train_size,
                    "step_size": wf_config.step_size,
                    "window_type": wf_config.window_type.value,
                    "metric": wf_config.metric.value,
                    "n_permutations": wf_config.n_permutations,
                },
                "sizing_config": {
                    "min_trades_for_sizing": sizing_config.min_trades_for_sizing,
                    "n_clusters": sizing_config.n_clusters,
                    "max_dd_threshold": sizing_config.max_dd_threshold,
                },
            }

            config_str = str(sorted(str(config_dict).encode()))
            return hashlib.md5(config_str.encode()).hexdigest()[:8]

        original_hash = generate_config_hash(self.wf_config, self.sizing_config)

        # Change configuration
        modified_wf_config = WalkForwardConfig(
            train_size=200,  # Changed from 150
            step_size=80,
            window_type=WindowType.INCREMENTAL,
            metric=MetricType.ROMAD,
            n_permutations=1000,
        )

        modified_hash = generate_config_hash(modified_wf_config, self.sizing_config)

        assert original_hash != modified_hash


class TestFingerprintGeneration:
    """Test complete fingerprint generation."""

    def setup_method(self):
        """Setup test components."""
        # Create test data
        dates = pd.date_range(start="2020-01-01", end="2023-12-31", freq="D")
        n_rows = len(dates)
        prices = 100.0 * np.exp(np.cumsum(np.random.normal(0, 0.02, n_rows)))

        self.test_df = pd.DataFrame(
            {
                "Open": prices,
                "High": prices * 1.01,
                "Low": prices * 0.99,
                "Close": prices,
                "Volume": np.random.lognormal(10, 0.5, n_rows),
            },
            index=dates,
        )

        self.ohlc_data = create_ohlc_data(self.test_df, "BTC-USD", "1d", False)

        # Test parameters
        self.strategy_class = "MovingAverageCrossStrategy"
        self.param_grid = {"fast_window": [5, 10], "slow_window": [20, 30]}

        self.wf_config = WalkForwardConfig()
        self.sizing_config = PositionSizingConfig()

    def test_fingerprint_generation(self):
        """Test complete fingerprint generation."""

        def generate_strategy_fingerprint(
            strategy_class: str,
            param_grid: Dict,
            ohlc_data: OHLCData,
            wf_config: WalkForwardConfig,
            sizing_config: PositionSizingConfig,
        ) -> str:
            """Generate strategy fingerprint from components."""
            # Extract data metadata
            data = ohlc_data.data
            data_metadata = {
                "symbol": ohlc_data.symbol,
                "timeframe": ohlc_data.timeframe,
                "start_date": data.index[0].strftime("%Y-%m-%d"),
                "end_date": data.index[-1].strftime("%Y-%m-%d"),
                "n_rows": len(data),
            }

            # Generate config hash
            config_dict = {
                "wf_config": {
                    "train_size": wf_config.train_size,
                    "step_size": wf_config.step_size,
                    "window_type": wf_config.window_type.value,
                    "metric": wf_config.metric.value,
                    "n_permutations": wf_config.n_permutations,
                },
                "sizing_config": {
                    "min_trades_for_sizing": sizing_config.min_trades_for_sizing,
                    "n_clusters": sizing_config.n_clusters,
                    "max_dd_threshold": sizing_config.max_dd_threshold,
                },
            }
            config_str = str(sorted(str(config_dict).encode()))
            config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]

            # Create readable fingerprint
            param_str = str(sorted(param_grid.items()))
            param_hash = hashlib.md5(param_str.encode()).hexdigest()[:4]

            fingerprint = (
                f"{strategy_class}_{data_metadata['symbol']}_{data_metadata['timeframe']}_"
                f"{data_metadata['start_date']}_{data_metadata['end_date']}_"
                f"{data_metadata['n_rows']}rows_p{param_hash}_c{config_hash}"
            )

            return fingerprint

        fingerprint = generate_strategy_fingerprint(
            self.strategy_class, self.param_grid, self.ohlc_data, self.wf_config, self.sizing_config
        )

        # Verify fingerprint components
        assert self.strategy_class in fingerprint
        assert "BTC-USD" in fingerprint
        assert "1d" in fingerprint
        assert "2020-01-01" in fingerprint
        assert "2023-12-31" in fingerprint
        assert "rows" in fingerprint
        assert len(fingerprint.split("_")) >= 6

    def test_fingerprint_consistency(self):
        """Test that fingerprints are consistent across calls."""

        def generate_strategy_fingerprint(
            strategy_class: str,
            param_grid: Dict,
            ohlc_data: OHLCData,
            wf_config: WalkForwardConfig,
            sizing_config: PositionSizingConfig,
        ) -> str:
            data = ohlc_data.data
            data_metadata = {
                "symbol": ohlc_data.symbol,
                "timeframe": ohlc_data.timeframe,
                "start_date": data.index[0].strftime("%Y-%m-%d"),
                "end_date": data.index[-1].strftime("%Y-%m-%d"),
                "n_rows": len(data),
            }

            config_dict = {
                "wf_config": {
                    "train_size": wf_config.train_size,
                    "step_size": wf_config.step_size,
                    "window_type": wf_config.window_type.value,
                    "metric": wf_config.metric.value,
                    "n_permutations": wf_config.n_permutations,
                },
                "sizing_config": {
                    "min_trades_for_sizing": sizing_config.min_trades_for_sizing,
                    "n_clusters": sizing_config.n_clusters,
                    "max_dd_threshold": sizing_config.max_dd_threshold,
                },
            }
            config_str = str(sorted(str(config_dict).encode()))
            config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]

            param_str = str(sorted(param_grid.items()))
            param_hash = hashlib.md5(param_str.encode()).hexdigest()[:4]

            fingerprint = (
                f"{strategy_class}_{data_metadata['symbol']}_{data_metadata['timeframe']}_"
                f"{data_metadata['start_date']}_{data_metadata['end_date']}_"
                f"{data_metadata['n_rows']}rows_p{param_hash}_c{config_hash}"
            )

            return fingerprint

        fingerprint1 = generate_strategy_fingerprint(
            self.strategy_class, self.param_grid, self.ohlc_data, self.wf_config, self.sizing_config
        )

        fingerprint2 = generate_strategy_fingerprint(
            self.strategy_class, self.param_grid, self.ohlc_data, self.wf_config, self.sizing_config
        )

        assert fingerprint1 == fingerprint2

    def test_fingerprint_uniqueness(self):
        """Test that different configurations produce different fingerprints."""

        def generate_strategy_fingerprint(
            strategy_class: str,
            param_grid: Dict,
            ohlc_data: OHLCData,
            wf_config: WalkForwardConfig,
            sizing_config: PositionSizingConfig,
        ) -> str:
            data = ohlc_data.data
            data_metadata = {
                "symbol": ohlc_data.symbol,
                "timeframe": ohlc_data.timeframe,
                "start_date": data.index[0].strftime("%Y-%m-%d"),
                "end_date": data.index[-1].strftime("%Y-%m-%d"),
                "n_rows": len(data),
            }

            config_dict = {
                "wf_config": {
                    "train_size": wf_config.train_size,
                    "step_size": wf_config.step_size,
                    "window_type": wf_config.window_type.value,
                    "metric": wf_config.metric.value,
                    "n_permutations": wf_config.n_permutations,
                },
                "sizing_config": {
                    "min_trades_for_sizing": sizing_config.min_trades_for_sizing,
                    "n_clusters": sizing_config.n_clusters,
                    "max_dd_threshold": sizing_config.max_dd_threshold,
                },
            }
            config_str = str(sorted(str(config_dict).encode()))
            config_hash = hashlib.md5(config_str.encode()).hexdigest()[:6]

            param_str = str(sorted(param_grid.items()))
            param_hash = hashlib.md5(param_str.encode()).hexdigest()[:4]

            fingerprint = (
                f"{strategy_class}_{data_metadata['symbol']}_{data_metadata['timeframe']}_"
                f"{data_metadata['start_date']}_{data_metadata['end_date']}_"
                f"{data_metadata['n_rows']}rows_p{param_hash}_c{config_hash}"
            )

            return fingerprint

        # Original fingerprint
        original_fingerprint = generate_strategy_fingerprint(
            self.strategy_class, self.param_grid, self.ohlc_data, self.wf_config, self.sizing_config
        )

        # Different strategy class
        different_strategy_fingerprint = generate_strategy_fingerprint(
            "RSIStrategy", self.param_grid, self.ohlc_data, self.wf_config, self.sizing_config
        )

        # Different parameters
        different_params = {"fast_window": [15, 20], "slow_window": [40, 50]}
        different_param_fingerprint = generate_strategy_fingerprint(
            self.strategy_class, different_params, self.ohlc_data, self.wf_config, self.sizing_config
        )

        # All should be different
        assert original_fingerprint != different_strategy_fingerprint
        assert original_fingerprint != different_param_fingerprint
        assert different_strategy_fingerprint != different_param_fingerprint


class TestFingerprintFilesystemSafety:
    """Test that fingerprints are safe for filesystem use."""

    def test_fingerprint_filesystem_safe(self):
        """Test that fingerprints only contain filesystem-safe characters."""

        def generate_strategy_fingerprint(strategy_class: str, param_grid: Dict, symbol: str, timeframe: str) -> str:
            # Simplified fingerprint for testing
            param_str = str(sorted(param_grid.items()))
            param_hash = hashlib.md5(param_str.encode()).hexdigest()[:4]

            fingerprint = f"{strategy_class}_{symbol}_{timeframe}_p{param_hash}"
            return fingerprint

        fingerprint = generate_strategy_fingerprint(
            "MovingAverageCrossStrategy", {"fast_window": [5, 10], "slow_window": [20, 30]}, "BTC-USD", "1d"
        )

        # Check for filesystem-unsafe characters
        unsafe_chars = ["/", "\\", ":", "*", "?", '"', "<", ">", "|"]
        for char in unsafe_chars:
            assert char not in fingerprint

        # Should contain only safe characters
        import re

        safe_pattern = r"^[a-zA-Z0-9._-]+$"
        assert re.match(safe_pattern, fingerprint)


class TestUniverseFingerprintCacheLock:
    """Cache lock #2 (design §1): a portfolio universe fingerprints structurally
    differently from any single-asset key, so old and new caches can never
    collide. Exercises the REAL fingerprint.py functions (not a local mock).
    """

    def setup_method(self):
        from src.core.validation.base.config_classes import PositionSizingLayerConfig, WalkForwardLayerConfig
        from src.preprocessing import MultiMarketOHLC

        dates = pd.date_range(start="2024-01-01", periods=30, freq="D")
        prices_a = 100.0 * np.exp(np.cumsum(np.random.normal(0, 0.01, len(dates))))
        prices_b = 50.0 * np.exp(np.cumsum(np.random.normal(0, 0.01, len(dates))))

        def _market(symbol, prices):
            df = pd.DataFrame({"Open": prices, "High": prices, "Low": prices, "Close": prices}, index=dates)
            return create_ohlc_data(df, symbol, "1d", log_space=False)

        self.single_asset = _market("AAA", prices_a)
        self.universe = MultiMarketOHLC([_market("AAA", prices_a), _market("BBB", prices_b)])
        self.wf_config = WalkForwardLayerConfig()
        self.sizing_config = PositionSizingLayerConfig()

    def test_universe_symbol_token_structurally_differs_from_single_asset(self):
        from src.core.cache.fingerprint import extract_data_metadata

        single_metadata = extract_data_metadata(self.single_asset)
        universe_metadata = extract_data_metadata(self.universe)

        assert universe_metadata["symbol"].startswith("UNIVERSE:")
        assert universe_metadata["symbol"] != single_metadata["symbol"]

    def test_generate_config_hash_changes_with_scheme_and_universe_token(self):
        from src.core.cache.fingerprint import extract_data_metadata, generate_config_hash
        from src.simulation.permutation_scheme import PermutationScheme

        universe_metadata = extract_data_metadata(self.universe)
        universe_token = universe_metadata["symbol"]

        baseline_hash = generate_config_hash(self.wf_config, self.sizing_config)
        portfolio_hash = generate_config_hash(
            self.wf_config,
            self.sizing_config,
            scheme=PermutationScheme.TIME_ALIGNED_JOINT,
            universe_token=universe_token,
        )

        assert portfolio_hash != baseline_hash

    def test_single_asset_config_hash_is_unaffected(self):
        """No existing single-asset fingerprint changes (design §1 lock 2)."""
        from src.core.cache.fingerprint import generate_config_hash

        hash_before_style = generate_config_hash(self.wf_config, self.sizing_config)
        hash_again = generate_config_hash(self.wf_config, self.sizing_config, scheme=None, universe_token=None)

        assert hash_before_style == hash_again
