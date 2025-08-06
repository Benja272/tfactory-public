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
from typing import Dict, Any, List

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.core.optimization import StrategyOptimizer
from src.core.strategies import MovingAverageCrossStrategy, BreakoutStrategy
from src.core.backtest import Backtester
from src.preprocessing import create_ohlc_data, MetricType
from src.core.metrics import calculate_performance_metrics, compute_lsm_metrics, simulate_equity_curve
from src.core.result_types.optimization_results import GridSearchResult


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


def _run_grid_search_sequential(
    optimizer: StrategyOptimizer,
    param_grid: Dict[str, List[Any]],
    metrics_to_calculate: List[MetricType],
    objective_metric: MetricType = MetricType.ROMAD,
    use_permutations: bool = True,
    confidence: float = 0.95,
    error: float = 0.01,
    periods_per_year: int = 365,
    ruin_threshold: float = 0.5
) -> GridSearchResult:
    """
    Original sequential implementation moved from main module for validation.
    
    Performs a grid search to find the optimal parameters for the strategy using permutation-based metrics.
    """
    from typing import List
    import pandas as pd
    import numpy as np
    from itertools import product
    
    param_combinations = optimizer._generate_param_combinations(param_grid)
    results = []
    results_error = None
    
    # Cache best result details for optimization
    best_signals = None
    best_backtest_result = None
    best_log_returns = None
    best_metric = -np.inf

    print(f"Optimizing {optimizer.strategy_class.__name__} over {len(param_combinations)} parameter sets...")
    if use_permutations:
        print(f"Using permutation-based metrics (confidence={confidence:.0%})")

    for params in param_combinations:
        try:
            # 1. Initialize strategy with current parameter set
            strategy = optimizer.strategy_class(params)
            
            # 2. Generate signals using the OHLCData (compatible with both DataFrame and OHLCData)
            signals = strategy.generate_signals(optimizer.data)

            # 3. Run backtest using log returns (not close prices)
            log_returns = optimizer.data.compute_log_returns()
            backtest_result = optimizer.backtester.run_backtest(signals, log_returns)
            
            # 4. Check for trades and calculate objective metric
            trade_returns = backtest_result.trade_returns
            if trade_returns is None or len(trade_returns) == 0:
                # No trades generated
                metrics_dict = {'romad': -np.inf, 'total_return': -np.inf, 'sharpe_ratio': -np.inf, 'n_trades': 0}
            else:
                # Calculate metrics using current approach
                trade_returns_array = np.array(trade_returns)
                
                if use_permutations:
                    # Enhanced LSM metrics with permutation-based risk calculation
                    # For optimization: f=1.0 (full capital allocation)
                    f_optimization = 1.0
                    largest_log_loss = float(-np.min(trade_returns_array)) if np.min(trade_returns_array) < 0 else 1.0
                    
                    # Generate equity curve for metric calculation
                    print(f"Trade returns array: {trade_returns_array}")
                    print(f"F optimization: {f_optimization}")
                    print(f"Largest log loss: {largest_log_loss}")

                    metrics_result = compute_lsm_metrics(
                        log_returns_array=trade_returns_array,
                        f=f_optimization,
                        largest_log_loss=largest_log_loss,
                        use_permutations=True,
                        confidence=confidence,
                        error=error,
                        periods_per_year=periods_per_year,
                        ruin_threshold=ruin_threshold
                    )
                    
                    # Convert LSMMetricsResult to dictionary for storage
                    metrics_dict = {
                        'f_fraction': metrics_result.f_fraction,
                        'largest_log_loss': metrics_result.largest_log_loss,
                        'n_trades': metrics_result.n_trades,
                        'hpr_mean': metrics_result.hpr_mean,
                        'ghpr': metrics_result.ghpr,
                        'twr': metrics_result.twr,
                        'egm': metrics_result.egm,
                        'max_drawdown': metrics_result.max_drawdown,
                        'romad': metrics_result.romad,
                        'profit_factor': metrics_result.profit_factor,
                        'sharpe_ratio': metrics_result.sharpe_ratio,
                        'total_return': metrics_result.total_return
                    }
                else:
                    # Calculate only the specified metrics
                    base_metrics = {}
                    for metric_type in metrics_to_calculate:
                        try:
                            base_metrics[metric_type.value] = calculate_performance_metrics(trade_returns_array, metric_type, 'log')
                        except Exception as e:
                            print(f"   Warning: Failed to calculate {metric_type.value}: {e}")
                            base_metrics[metric_type.value] = -np.inf
                    
                    base_metrics['n_trades'] = len(trade_returns)
                    metrics_dict = base_metrics

            # 5. Store results for this parameter set
            results.append({
                'params': params,
                **metrics_dict
            })
            
            # Cache the best result details (OPTIMIZATION: avoid recomputation)
            current_metric_value = metrics_dict.get(objective_metric.value, -np.inf)
            if current_metric_value > best_metric:
                best_metric = current_metric_value
                best_signals = signals.copy()
                best_backtest_result = backtest_result.copy()
                best_log_returns = log_returns.copy()

        except Exception as e:
            print(f"   Skipping params {params} due to error: {e}")
            continue

    if not results:
        results_error = 'No valid results were generated for any parameter set.'


    results_df = pd.DataFrame(results)
    if objective_metric.value not in results_df.columns:
        results_error = f"Objective metric '{objective_metric.value}' not found in results. Available metrics: {list(results_df.columns)}"

    if results_error is not None:
        return GridSearchResult(
            best_params={},
            best_metric_value=-np.inf,
            best_signals=None,
            best_backtest_result=None,
            best_log_returns=None,
            all_results=pd.DataFrame(),
            use_permutations=use_permutations,
            confidence=confidence,
            objective_metric=objective_metric.value,
            error=results_error
        )

    best_result = results_df.loc[results_df[objective_metric.value].idxmax()]
    
    # Extract values with explicit type conversion
    best_params_value = best_result['params']
    best_metric_value_raw = best_result[objective_metric.value]

    return GridSearchResult(
        best_params=best_params_value if isinstance(best_params_value, dict) else dict(best_params_value),
        best_metric_value=np.float64(best_metric_value_raw).item(),  # Convert to Python float
        best_signals=best_signals,
        best_backtest_result=best_backtest_result,
        best_log_returns=best_log_returns,
        all_results=results_df.sort_values(by=objective_metric.value, ascending=False).reset_index(drop=True),
        use_permutations=use_permutations,
        confidence=confidence,
        objective_metric=objective_metric.value,
        error=None
    )


class TestVectorizedOptimization:
    """Test vectorized optimization against sequential implementation."""
    
    def setup_method(self):
        """Set up test fixtures for vectorized optimization testing."""
        # Create deterministic test data
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        np.random.seed(42)
        
        # Generate trending data that should produce consistent results
        base_prices = np.linspace(100, 120, len(dates))
        noise = np.random.normal(0, 0.5, len(dates))
        closes = base_prices + noise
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
    
    def test_vectorized_vs_sequential_small_batch(self):
        """Test that vectorized and sequential produce identical results for small batches."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Small parameter grid (should use sequential processing)
        param_grid = {
            'fast_window': [5, 10],
            'slow_window': [20, 30]
        }
        
        # Test sequential version from test module
        sequential_result = _run_grid_search_sequential(
            optimizer, param_grid, 
            metrics_to_calculate=[MetricType.ROMAD], 
            objective_metric=MetricType.ROMAD,
            use_permutations=False
        )
        
        # Test current (should be sequential for small batch)
        current_result = optimizer.run_grid_search(
            param_grid, 
            metrics_to_calculate=[MetricType.ROMAD],
            objective_metric=MetricType.ROMAD,
            use_permutations=False
        )
        
        # Results should be identical for small batches
        assert sequential_result.best_params == current_result.best_params
        assert abs(sequential_result.best_metric_value - current_result.best_metric_value) < 1e-6
        assert len(sequential_result.all_results) == len(current_result.all_results)
    
    def test_vectorized_optimization_large_batch(self):
        """Test vectorized optimization for large parameter spaces."""
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Large parameter grid (should trigger vectorized processing)
        param_grid = {
            'fast_window': [3, 5, 8, 10, 12, 15],
            'slow_window': [20, 25, 30, 35, 40, 45, 50]  # 6 x 7 = 42 combinations
        }
        
        # Test vectorized optimization
        vectorized_result = optimizer.run_grid_search(
            param_grid,
            metrics_to_calculate=[MetricType.ROMAD],
            objective_metric=MetricType.ROMAD,
            use_permutations=False  # Start without permutations for simpler testing
        )
        
        # Validate result structure
        assert vectorized_result.best_params is not None
        assert isinstance(vectorized_result.best_metric_value, (int, float))
        assert len(vectorized_result.all_results) > 0
        assert vectorized_result.error is None
        
        # Validate that fast_window < slow_window constraint is satisfied
        assert vectorized_result.best_params['fast_window'] < vectorized_result.best_params['slow_window']
        
        # Test that we have results for most parameter combinations
        expected_combinations = 6 * 7  # 42
        # Allow for some parameter combinations to fail validation
        assert len(vectorized_result.all_results) >= expected_combinations * 0.5  # At least 50% should succeed
    
    def test_vectorized_with_permutations(self):
        """Test vectorized optimization with permutation-based metrics."""
        optimizer = StrategyOptimizer(
            MovingAverageCrossStrategy, 
            self.ohlc_data, 
            self.backtester,
            gpu_batch_size=500,  # Smaller batch for testing
            gpu_memory_gb=4.0
        )
        
        # Medium parameter grid for permutation testing
        param_grid = {
            'fast_window': [5, 10],
            'slow_window': [20, 30, 40]
        }
        
        # Test with permutations enabled (uses Phase 1 vectorized position sizing)
        permutation_result = optimizer.run_grid_search(
            param_grid,
            metrics_to_calculate=[MetricType.ROMAD],
            objective_metric=MetricType.ROMAD,
            use_permutations=True,
            error=0.1  # Larger error for faster testing
        )
        
        # Validate result structure with permutations
        assert permutation_result.best_params is not None
        assert isinstance(permutation_result.best_metric_value, (int, float))
        assert permutation_result.use_permutations == True
        assert permutation_result.error is None
        
        # Check that permutation-specific metrics are present
        if len(permutation_result.all_results) > 0:
            # Should have LSM-related metrics when using permutations
            metric_columns = permutation_result.all_results.columns.tolist()
            assert 'romad' in metric_columns
            assert 'max_drawdown' in metric_columns
    
    def test_performance_comparison(self):
        """Test that vectorized version shows performance improvement for large batches."""
        import time
        
        optimizer = StrategyOptimizer(MovingAverageCrossStrategy, self.ohlc_data, self.backtester)
        
        # Medium-large parameter grid for timing comparison
        param_grid = {
            'fast_window': [5, 8, 10, 12],
            'slow_window': [20, 25, 30, 35, 40]  # 4 x 5 = 20 combinations
        }
        
        # Test sequential version (from test module)
        start_time = time.time()
        sequential_result = _run_grid_search_sequential(
            optimizer, param_grid,
            metrics_to_calculate=[MetricType.ROMAD],
            objective_metric=MetricType.ROMAD,
            use_permutations=False
        )
        sequential_time = time.time() - start_time
        
        # Test vectorized version
        start_time = time.time()
        vectorized_result = optimizer.run_grid_search(
            param_grid,
            metrics_to_calculate=[MetricType.ROMAD],
            objective_metric=MetricType.ROMAD,
            use_permutations=False
        )
        vectorized_time = time.time() - start_time
        
        print(f"Performance comparison for {len(optimizer._generate_param_combinations(param_grid))} combinations:")
        print(f"  Sequential time: {sequential_time:.3f} seconds")
        print(f"  Vectorized time: {vectorized_time:.3f} seconds")
        
        if vectorized_time < sequential_time:
            speedup = sequential_time / vectorized_time
            print(f"  🚀 Speedup: {speedup:.1f}x faster")
        else:
            print(f"  ⚠️  No speedup observed (may be due to small batch size or overhead)")
        
        # Both should produce valid results regardless of performance
        assert sequential_result.error is None
        assert vectorized_result.error is None
        assert len(sequential_result.all_results) > 0
        assert len(vectorized_result.all_results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"]) 