"""
Integration test for persistent cache system with TesterCore.

This test validates that:
1. Cache configuration works in WalkForwardConfig
2. TesterCore initializes persistent caching correctly
3. Computation-heavy phases check cache and save results
4. Cache hit/miss logic works as expected
5. Multiple runs of same strategy use cached results
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.backtest import Backtester
from src.core.cache import CacheManager
from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy
from src.core.tester import PositionSizingConfig, TesterCore, WalkForwardConfig
from src.preprocessing import OHLCData


class TestPersistentCacheIntegration:
    """Integration tests for persistent caching system."""

    @pytest.fixture
    def temp_cache_dir(self):
        """Create temporary cache directory."""
        temp_dir = tempfile.mkdtemp(prefix="test_cache_")
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def sample_data(self):
        """Seeded random-walk OHLC on a business-day index, so a 5/10 MA cross trades often enough.

        A straight-line price never crosses its own moving averages (no trades, so the
        permutation layer has nothing to test), and a ``Date`` column instead of an index
        leaves the data on an integer index read as 1970 timestamps.
        """
        rng = np.random.default_rng(7)
        n = 600  # long enough for the minimum-trades gate on every permuted replicate
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
        open_ = close * np.exp(rng.normal(0.0, 0.003, n))
        data = pd.DataFrame(
            {
                "Open": open_,
                "High": np.maximum(open_, close) * 1.004,
                "Low": np.minimum(open_, close) * 0.996,
                "Close": close,
                "Volume": [1_000_000] * n,
            },
            index=pd.bdate_range("2023-01-02", periods=n),
        )
        return OHLCData(data, symbol="TEST", timeframe="1d", is_log_space=False)

    @pytest.fixture
    def cache_config(self, temp_cache_dir):
        """Create WalkForwardConfig with caching enabled."""
        return WalkForwardConfig(
            train_size=80,
            step_size=20,  # Larger step size
            min_oos_size=30,  # Smaller OOS size requirement
            n_permutations=50,  # Small for fast testing
            insample_ratio=0.5,  # 300 bars: every permuted replicate clears the minimum-trades gate
            enable_persistent_cache=True,
            cache_dir=temp_cache_dir,
        )

    @pytest.fixture
    def sizing_config(self):
        """Create PositionSizingConfig for testing."""
        return PositionSizingConfig(
            min_trades_for_sizing=20,  # Small for fast testing
            n_clusters=5,  # Small for fast testing
            optimization_method="genetic",
        )

    def test_cache_configuration_integration(self, sample_data, cache_config, sizing_config):
        """Test that cache configuration integrates properly with TesterCore."""
        # Define strategy parameters
        param_grid = {"fast_window": [5], "slow_window": [10]}

        # Initialize TesterCore with cache configuration
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester = TesterCore(
            optimizer=optimizer,
            data=sample_data,
            config=cache_config,
            sizing_config=sizing_config,
        )

        # Verify cache system was initialized
        assert tester._persistent_cache is not None
        assert tester._persistent_cache.cache_dir.exists()

        # Verify cache manager was created
        cache_manager = CacheManager(cache_config.cache_dir)
        overview = cache_manager.get_cache_overview()

        assert overview["statistics"]["total_strategies"] == 0  # No strategies cached yet
        assert overview["health"]["is_healthy"] is True

    def test_comprehensive_validation_caching(self, sample_data, cache_config, sizing_config):
        """Test comprehensive validation with caching integration."""
        # Define strategy parameters
        param_grid = {"fast_window": [5], "slow_window": [10]}

        # Initialize TesterCore
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester = TesterCore(
            optimizer=optimizer,
            data=sample_data,
            config=cache_config,
            sizing_config=sizing_config,
        )

        # First run - should compute and cache all phases
        print("\n--- First run (should compute and cache all phases) ---")
        result1 = tester.run_comprehensive_validation(
            apply_position_sizing=True,
            run_permutation_tests=True,
            run_monkey_test=False,  # Skip monkey test for faster execution
        )

        # Verify result was generated
        assert result1 is not None
        assert hasattr(result1, "in_sample_permutation_test")  # Phase 2 should always run
        print(f"Result attributes: {[attr for attr in dir(result1) if not attr.startswith('_')]}")
        print(f"Layers passed: {result1.layers_passed}/{result1.total_layers}")

        # The key test: cache should have been used and saved
        assert result1.in_sample_permutation_test is not None

        # Check that results were cached
        cache_manager = CacheManager(cache_config.cache_dir)
        overview = cache_manager.get_cache_overview()
        assert overview["statistics"]["total_strategies"] == 1
        assert overview["statistics"]["phase_distribution"]  # Should have multiple phases

        # Second run - should use cache for computation-heavy phases
        print("\n--- Second run (should use cached results) ---")
        result2 = tester.run_comprehensive_validation(
            apply_position_sizing=True, run_permutation_tests=True, run_monkey_test=False
        )

        # Results should be identical (from cache where applicable)
        assert result2 is not None
        print(f"Second run layers passed: {result2.layers_passed}/{result2.total_layers}")

        # Most importantly: the in-sample permutation test should be identical (cached)
        assert result1.in_sample_permutation_test.p_value == result2.in_sample_permutation_test.p_value
        assert result1.in_sample_permutation_test.test_statistic == result2.in_sample_permutation_test.test_statistic

        # Cache should still have only one strategy
        overview = cache_manager.get_cache_overview()
        assert overview["statistics"]["total_strategies"] == 1

    def test_cache_hit_miss_behavior(self, sample_data, cache_config, sizing_config):
        """Test cache hit/miss behavior with different strategy configurations."""
        # First strategy configuration
        param_grid_1 = {"fast_window": [5], "slow_window": [15]}
        optimizer1 = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid_1,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester1 = TesterCore(
            optimizer=optimizer1,
            data=sample_data,
            config=cache_config,
            sizing_config=sizing_config,
        )

        # Run comprehensive validation (cache miss - should compute)
        print("\n--- Cache miss: Computing and saving results ---")
        result1 = tester1.run_comprehensive_validation(
            apply_position_sizing=False, run_permutation_tests=True, run_monkey_test=False
        )
        assert result1 is not None

        # Same configuration again (cache hit - should load)
        print("\n--- Cache hit: Loading cached results ---")
        optimizer1_repeat = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid_1,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester1_repeat = TesterCore(
            optimizer=optimizer1_repeat,
            data=sample_data,
            config=cache_config,
            sizing_config=sizing_config,
        )
        result1_cached = tester1_repeat.run_comprehensive_validation(
            apply_position_sizing=False, run_permutation_tests=True, run_monkey_test=False
        )

        # Results should be identical
        assert result1_cached is not None
        assert result1.in_sample_permutation_test.p_value == result1_cached.in_sample_permutation_test.p_value

    def test_cache_performance_improvement(self, sample_data, cache_config, sizing_config):
        """Test that caching provides performance improvement on repeated runs."""
        import time

        # Define strategy parameters
        param_grid = {"fast_window": [8], "slow_window": [20]}

        # First run - measure time without cache
        optimizer1 = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester1 = TesterCore(
            optimizer=optimizer1,
            data=sample_data,
            config=cache_config,
            sizing_config=sizing_config,
        )

        start_time = time.time()
        result1 = tester1.run_comprehensive_validation(
            apply_position_sizing=False, run_permutation_tests=True, run_monkey_test=False
        )
        first_run_time = time.time() - start_time

        # Second run - measure time with cache
        optimizer2 = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester2 = TesterCore(
            optimizer=optimizer2,
            data=sample_data,
            config=cache_config,
            sizing_config=sizing_config,
        )

        start_time = time.time()
        result2 = tester2.run_comprehensive_validation(
            apply_position_sizing=False, run_permutation_tests=True, run_monkey_test=False
        )
        second_run_time = time.time() - start_time

        # Verify results
        assert result1 is not None
        assert result2 is not None
        assert result1.in_sample_permutation_test.p_value == result2.in_sample_permutation_test.p_value

        # Cache should provide performance improvement (second run should be faster)
        print(f"First run time: {first_run_time:.2f}s")
        print(f"Second run time (cached): {second_run_time:.2f}s")
        print(f"Performance improvement: {(first_run_time - second_run_time) / first_run_time * 100:.1f}%")

        # In most cases, cached run should be faster, but we allow for some variance
        # The key test is that results are identical, indicating cache worked
        assert second_run_time <= first_run_time * 1.1  # Allow 10% variance for timing

    def test_multiple_strategies_caching(self, sample_data, cache_config, sizing_config):
        """Test caching with multiple different strategies (simplified)."""
        # Test different parameter grids to generate different cache entries
        param_grids = [
            {"fast_window": [5], "slow_window": [15]},
            {"fast_window": [10], "slow_window": [20]},
            {"fast_window": [15], "slow_window": [30]},
        ]

        results = []
        for i, param_grid in enumerate(param_grids):
            # Initialize separate TesterCore for each strategy configuration
            optimizer = StrategyOptimizer(
                strategy_class=MovingAverageCrossStrategy,
                param_grid=param_grid,
                backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
            )
            tester = TesterCore(
                optimizer=optimizer,
                data=sample_data,
                config=cache_config,
                sizing_config=sizing_config,
            )

            # Run comprehensive validation to generate cache entries
            result = tester.run_comprehensive_validation(
                apply_position_sizing=False,  # Skip for speed
                run_permutation_tests=True,
                run_monkey_test=False,
            )
            results.append(result)

        # All should succeed
        assert all(r is not None for r in results)

        # Cache should have multiple strategies
        cache_manager = CacheManager(cache_config.cache_dir)
        overview = cache_manager.get_cache_overview()
        assert overview["statistics"]["total_strategies"] >= 2  # At least 2 strategies cached

    def test_cache_disabled_integration(self, sample_data, sizing_config, temp_cache_dir):
        """Test that disabling cache works correctly."""
        # Create config with caching disabled
        no_cache_config = WalkForwardConfig(
            train_size=50,
            step_size=10,
            n_permutations=50,
            insample_ratio=0.5,
            enable_persistent_cache=False,
            cache_dir=temp_cache_dir,
        )

        # Define strategy parameters
        param_grid = {"fast_window": [10], "slow_window": [25]}

        # Initialize TesterCore
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester = TesterCore(
            optimizer=optimizer,
            data=sample_data,
            config=no_cache_config,
            sizing_config=sizing_config,
        )

        # Persistent cache should be None
        assert tester._persistent_cache is None

        # Run test - should work without caching
        result = tester.run_comprehensive_validation(
            apply_position_sizing=False, run_permutation_tests=True, run_monkey_test=False
        )

        assert result is not None

        # Cache directory should not be created or remain empty
        cache_path = Path(temp_cache_dir)
        if cache_path.exists():
            # If directory exists, it should be empty or have no strategies
            cache_manager = CacheManager(temp_cache_dir)
            overview = cache_manager.get_cache_overview()
            assert overview["statistics"]["total_strategies"] == 0

    def test_cache_integrity_after_operations(self, sample_data, cache_config, sizing_config):
        """Test cache integrity after comprehensive validation."""
        # Define strategy parameters
        param_grid = {"fast_window": [12], "slow_window": [26]}

        # Initialize TesterCore
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid=param_grid,
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester = TesterCore(
            optimizer=optimizer,
            data=sample_data,
            config=cache_config,
            sizing_config=sizing_config,
        )

        # Run comprehensive validation to generate multiple cached phases
        result = tester.run_comprehensive_validation(
            apply_position_sizing=True, run_permutation_tests=True, run_monkey_test=False
        )

        # Verify result was generated
        assert result is not None

        # Validate cache integrity
        cache_manager = CacheManager(cache_config.cache_dir)
        validation = cache_manager.validate_cache_integrity()

        assert validation["is_healthy"] is True
        assert validation["total_strategies"] == 1
        assert validation["valid_strategies"] == 1
        assert len(validation["issues"]) == 0

        # Check that phases are cached for the strategy
        overview = cache_manager.get_cache_overview()
        phase_dist = overview["statistics"]["phase_distribution"]

        # Should have cached results for at least one phase
        assert len(phase_dist) >= 1
        assert all(count >= 1 for count in phase_dist.values())

    @staticmethod
    def _run_ma_cross_validation(sample_data, cache_config, sizing_config):
        """One full validation of a 5/10 MA cross with a fresh TesterCore on the shared cache."""
        optimizer = StrategyOptimizer(
            strategy_class=MovingAverageCrossStrategy,
            param_grid={"fast_window": [5], "slow_window": [10]},
            backtester=Backtester(initial_capital=10000, estimated_trade_size_pct=0.1),
        )
        tester = TesterCore(optimizer=optimizer, data=sample_data, config=cache_config, sizing_config=sizing_config)
        return tester.run_comprehensive_validation(
            apply_position_sizing=True, run_permutation_tests=True, run_monkey_test=False
        )

    def test_cached_rerun_keeps_every_layer_verdict(self, sample_data, cache_config, sizing_config):
        """A rerun served from the cache must reach the same verdicts as the run that filled it.

        Failed layers are cached too, so a cache hit can never be read as a pass. The random
        walk has no edge, so the first run fails a gate; the warm rerun must fail it the same way.
        """
        cold = self._run_ma_cross_validation(sample_data, cache_config, sizing_config)
        assert cold.layers_passed < cold.total_layers, "precondition: the no-edge random walk must fail a gate"

        warm = self._run_ma_cross_validation(sample_data, cache_config, sizing_config)
        layer_fields = [
            "layer_1_in_sample_optimization",
            "layer_2_in_sample_permutation",
            "layer_3_walk_forward",
            "layer_4_walk_forward_permutation",
            "layer_5_walk_forward_position_sizing",
        ]
        assert [getattr(warm, f) for f in layer_fields] == [getattr(cold, f) for f in layer_fields]
        assert (warm.layers_passed, warm.total_layers) == (cold.layers_passed, cold.total_layers)
        assert warm.robustness_rating == cold.robustness_rating
        assert warm.deployment_ready == cold.deployment_ready


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
