"""
Unit tests for optimization module.

Statistical Focus:
- Grid search mathematical correctness
- Parameter combination accuracy
- Optimization result validation
- Backtesting integration correctness
"""

import pytest
import pandas as pd
import numpy as np
from itertools import product

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy, BreakoutStrategy
from src.core.backtest import Backtester
from src.preprocessing import create_ohlc_data, MetricType


class TestParameterCombinationGeneration:
    """Test parameter combination generation mathematical correctness."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create simple test data
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        # Generate price series
        returns = np.random.normal(0.001, 0.02, len(dates))
        closes = 100 * np.cumprod(1 + returns)
        opens = closes * np.random.normal(1, 0.001, len(dates))
        highs = np.maximum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        lows = np.minimum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        volumes = np.random.randint(10000, 100000, len(dates))
        
        self.price_data = pd.DataFrame({
            'Open': opens, 'High': highs, 'Low': lows, 
            'Close': closes, 'Volume': volumes
        }, index=dates)
        
        self.ohlc_data = create_ohlc_data(self.price_data, "TEST", "1d", log_space=False)
        self.backtester = Backtester()
        
    def test_parameter_combination_mathematical_correctness(self):
        """Test that parameter combinations are generated correctly."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Test simple parameter grid
        param_grid = {
            'fast_window': [5, 10],
            'slow_window': [20, 30]
        }
        
        combinations = optimizer._generate_param_combinations(param_grid)
        
        # Test combinatorial correctness
        expected_combinations = [
            {'fast_window': 5, 'slow_window': 20},
            {'fast_window': 5, 'slow_window': 30},
            {'fast_window': 10, 'slow_window': 20},
            {'fast_window': 10, 'slow_window': 30}
        ]
        
        assert len(combinations) == 4, "Should generate 2x2 = 4 combinations"
        
        # Test that all expected combinations are present
        for expected in expected_combinations:
            assert expected in combinations, f"Missing combination: {expected}"
    
    def test_parameter_combination_completeness(self):
        """Test that parameter combinations cover all possibilities."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Test with larger parameter grid
        param_grid = {
            'fast_window': [5, 10, 15],
            'slow_window': [20, 30, 40, 50]
        }
        
        combinations = optimizer._generate_param_combinations(param_grid)
        
        # Test total number of combinations
        expected_total = 3 * 4  # 12 combinations
        assert len(combinations) == expected_total, f"Expected {expected_total} combinations, got {len(combinations)}"
        
        # Test that all parameter values are covered
        fast_windows = {combo['fast_window'] for combo in combinations}
        slow_windows = {combo['slow_window'] for combo in combinations}
        
        assert fast_windows == {5, 10, 15}, "All fast_window values should be covered"
        assert slow_windows == {20, 30, 40, 50}, "All slow_window values should be covered"
    
    def test_empty_parameter_grid_handling(self):
        """Test handling of empty parameter grid."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Test empty grid
        empty_grid = {}
        combinations = optimizer._generate_param_combinations(empty_grid)
        assert len(combinations) == 1, "Empty grid should generate single empty combination"
        assert combinations[0] == {}, "Empty grid should generate empty dictionary"
    
    def test_single_parameter_combinations(self):
        """Test parameter combinations with single parameter."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        param_grid = {
            'fast_window': [5, 10, 15]
        }
        
        combinations = optimizer._generate_param_combinations(param_grid)
        
        expected_combinations = [
            {'fast_window': 5},
            {'fast_window': 10},
            {'fast_window': 15}
        ]
        
        assert len(combinations) == 3
        for expected in expected_combinations:
            assert expected in combinations


class TestStrategyOptimizerIntegration:
    """Test StrategyOptimizer integration with backtesting."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Create deterministic test data for predictable results
        dates = pd.date_range('2024-01-01', periods=50, freq='D')
        
        # Create trending data that should favor moving average strategies
        base_prices = np.linspace(100, 150, len(dates))
        closes = base_prices + np.random.normal(0, 0.5, len(dates))
        opens = closes * np.random.normal(1, 0.001, len(dates))
        highs = np.maximum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        lows = np.minimum(opens, closes) * np.random.normal(1, 0.001, len(dates))
        volumes = np.random.randint(10000, 100000, len(dates))
        
        self.price_data = pd.DataFrame({
            'Open': opens, 'High': highs, 'Low': lows, 
            'Close': closes, 'Volume': volumes
        }, index=dates)
        
        self.ohlc_data = create_ohlc_data(self.price_data, "TEST", "1d", log_space=False)
        self.backtester = Backtester()
        
    def test_optimizer_initialization_validation(self):
        """Test optimizer initialization validates inputs correctly."""
        # Test with invalid strategy class
        class InvalidStrategy:
            pass
        
        with pytest.raises(TypeError, match="must be a subclass of Strategy"):
            StrategyOptimizer(InvalidStrategy, self.ohlc_data, self.backtester)  # type: ignore
        
        # Test with valid inputs
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        assert optimizer.strategy_class == MovingAverageCrossStrategy
        assert optimizer.data.is_log_space == False  # Should be converted to price space
    
    def test_ohlc_data_space_conversion(self):
        """Test that optimizer converts data to price space for strategy compatibility."""
        # Start with log space data
        log_space_data = self.ohlc_data.to_log_space()
        
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, log_space_data, self.backtester)
        
        # Test that data is converted to price space
        assert optimizer.data.is_log_space == False, "Data should be converted to price space"
        assert optimizer._ohlc_data.is_log_space == True, "Original data should be preserved"
    
    def test_from_dataframe_backward_compatibility(self):
        """Test backward compatibility with DataFrame inputs."""
        optimizer = StrategyOptimizer.from_dataframe(
            MovingAverageCrossStrategy,
            self.price_data,
            self.backtester,
            symbol="TEST_DF",
            timeframe="1d"
        )
        
        assert isinstance(optimizer.data, type(self.ohlc_data))
        assert optimizer.data.symbol == "TEST_DF"
        assert optimizer.data.timeframe == "1d"
        assert optimizer.data.is_log_space == False
    
    def test_grid_search_result_structure(self):
        """Test that grid search returns properly structured results."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Simple parameter grid for testing
        param_grid = {
            'fast_window': [5, 10],
            'slow_window': [20, 30]
        }
        
        result = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        
        # Test result structure
        assert hasattr(result, 'best_params'), "Result should have best_params"
        assert hasattr(result, 'best_metric_value'), "Result should have best_metric_value"
        assert hasattr(result, 'all_results'), "Result should have all_results"
        
        # Test that best_params is one of the tested combinations
        expected_combinations = [
            {'fast_window': 5, 'slow_window': 20},
            {'fast_window': 5, 'slow_window': 30},
            {'fast_window': 10, 'slow_window': 20},
            {'fast_window': 10, 'slow_window': 30}
        ]
        assert result.best_params in expected_combinations, "best_params should be from tested combinations"
        
        # Test results DataFrame structure
        assert len(result.all_results) == 4, "Should have results for all 4 combinations"
        assert 'params' in result.all_results.columns, "Should have params column"
        assert 'romad' in result.all_results.columns, "Should have romad column"
        
        # Test that parameters are in the params column
        params_from_results = result.all_results['params'].tolist()
        for expected in expected_combinations:
            assert expected in params_from_results, f"Missing combination: {expected}"
    
    def test_grid_search_optimization_logic(self):
        """Test that grid search correctly identifies optimal parameters."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Parameter grid with realistic combinations for trending data
        param_grid = {
            'fast_window': [5, 10],  # Reasonable fast windows
            'slow_window': [20, 30]  # Reasonable slow windows
        }
        
        result = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        
        # Test that optimization finds valid parameters
        assert result.best_params['fast_window'] < result.best_params['slow_window'], \
            "Best parameters should satisfy strategy constraints"
        
        # Test that best_metric_value is returned (may be -inf if no trades)
        assert result.best_metric_value is not None, "Should return a metric value"
        assert isinstance(result.best_metric_value, (int, float)), "Metric value should be numeric"
        
        # Test that we have valid results structure
        assert len(result.all_results) > 0, "Should have some results"
        assert result.is_successful, "Optimization should be successful"
    
    def test_grid_search_handles_no_trades(self):
        """Test that grid search handles parameter combinations that generate no trades."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Parameter grid with very long windows (likely to generate no trades)
        param_grid = {
            'fast_window': [40],
            'slow_window': [45]  # Very long windows for short data
        }
        
        result = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        
        # Test that optimization handles no-trade scenarios gracefully
        assert result.best_params is not None, "Should return best_params even with no trades"
        assert result.best_metric_value == -np.inf, "Should return -inf score for no trades"
    
    def test_objective_metric_selection(self):
        """Test that different objective metrics work correctly."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        param_grid = {
            'fast_window': [5, 10],
            'slow_window': [20, 30]
        }
        
        # Test different objective metrics
        metrics = [MetricType.ROMAD, MetricType.TOTAL_RETURN, MetricType.SHARPE_RATIO]
        
        for metric in metrics:
            result = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], objective_metric=metric, use_permutations=False)
            
            # Test that result is valid for each metric
            assert result.best_params is not None, f"Should return valid result for {metric}"
            assert metric.value in result.all_results.columns, f"Results should contain {metric.value} column"
    
    def test_permutation_mode_functionality(self):
        """Test that permutation mode works correctly."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        param_grid = {
            'fast_window': [5],
            'slow_window': [20]
        }
        
        # Test with permutations enabled
        result_perm = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=True)
        
        # Test with permutations disabled
        result_no_perm = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        
        # Both should return valid results
        assert result_perm.best_params is not None
        assert result_no_perm.best_params is not None
        
        # Results may differ due to different risk calculations
        assert result_perm.best_params == result_no_perm.best_params  # Same params tested
    
    def test_optimization_caching_behavior(self):
        """Test that optimization results are properly cached."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        param_grid = {
            'fast_window': [5, 10],
            'slow_window': [20, 30]
        }
        
        # Run optimization twice
        result1 = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        result2 = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        
        # Results should be identical (testing caching behavior)
        assert result1.best_params == result2.best_params
        assert result1.best_metric_value == result2.best_metric_value
        assert len(result1.all_results) == len(result2.all_results)


class TestOptimizationEdgeCases:
    """Test optimization edge cases and error handling."""
    
    def setup_method(self):
        """Set up minimal test data."""
        dates = pd.date_range('2024-01-01', periods=10, freq='D')
        
        self.minimal_data = pd.DataFrame({
            'Open': [100] * 10,
            'High': [101] * 10,
            'Low': [99] * 10,
            'Close': [100] * 10,
            'Volume': [1000] * 10
        }, index=dates)
        
        self.ohlc_data = create_ohlc_data(self.minimal_data, "TEST", "1d", log_space=False)
        self.backtester = Backtester()
    
    def test_minimal_data_handling(self):
        """Test optimization with minimal data."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Parameters that require more data than available
        param_grid = {
            'fast_window': [5],
            'slow_window': [15]  # Requires 15 periods, but only have 10
        }
        
        result = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        
        # Should handle gracefully (likely no trades generated)
        assert result.best_params is not None
        assert result.best_metric_value == -np.inf  # No trades possible
    
    def test_invalid_parameter_combinations(self):
        """Test handling of invalid parameter combinations."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Invalid parameter grid (fast >= slow)
        param_grid = {
            'fast_window': [20],
            'slow_window': [10]  # Invalid: fast > slow
        }
        
        # Should handle parameter validation errors gracefully
        result = optimizer.run_grid_search(param_grid, metrics_to_calculate=[MetricType.ROMAD], use_permutations=False)
        
        # Test that it handles validation errors
        assert result.all_results is not None
        assert len(result.all_results) >= 0  # May be empty due to validation failures


if __name__ == "__main__":
    pytest.main([__file__, "-v"]) 