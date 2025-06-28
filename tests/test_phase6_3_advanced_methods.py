"""
Unit Tests for Phase 6.3 Advanced Simulation Methods

This test suite validates the implementation of Romano-Wolf procedures,
Benjamini-Hochberg FDR control, and core statistical testing functions
after the Phase 3.3 refactoring.
"""

import unittest
import numpy as np
from typing import Dict, List
import warnings
import time
import sys
import os

# Add the src directory to the path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# Import Phase 6.3 components
from src.simulation.romano_wolf import (
    RomanoWolfProcedure,
    BenjaminiHochbergFDR,
    MultipleTestingController,
    RomanoWolfResult,
    FDRResult,
    MultipleTestingResult
)

from src.simulation.statistical_tests import StatisticalTests
from src.simulation.confidence_intervals import ConfidenceIntervals
from src.simulation.autocorr_detection import AutocorrelationDetector
from src.simulation.bootstrap_engine import BootstrapEngine
from src.simulation.advanced_optimization import (
    OptimizationConfig,
    ParallelBootstrapEngine,
    GPUAcceleration,
    MemoryEfficientCache
)
from src.simulation.multiple_testing import (
    StrategyValidator,
    quick_validate_strategies
)


class TestRomanoWolfProcedures(unittest.TestCase):
    """Test Romano-Wolf step-down procedures."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.alpha = 0.05
        self.n_hypotheses = 10
        
        # Generate test statistics with some signal
        self.test_statistics = np.random.normal(0, 1, self.n_hypotheses)
        self.test_statistics[:3] = np.random.normal(2, 1, 3)  # Add signal
        
        # Generate bootstrap null distributions
        self.bootstrap_null_distributions = np.random.normal(0, 1, (100, self.n_hypotheses))
    
    def test_romano_wolf_initialization(self):
        """Test Romano-Wolf procedure initialization."""
        rw_procedure = RomanoWolfProcedure(
            alpha=self.alpha,
            random_state=42
        )
        
        self.assertEqual(rw_procedure.alpha, self.alpha)
        self.assertEqual(rw_procedure.random_state, 42)
    
    def test_romano_wolf_stepdown_procedure(self):
        """Test Romano-Wolf step-down procedure execution."""
        rw_procedure = RomanoWolfProcedure(
            alpha=self.alpha,
            random_state=42
        )
        
        result = rw_procedure.stepdown_procedure(
            self.test_statistics,
            self.bootstrap_null_distributions,
            alternative='two-sided'
        )
        
        # Validate result structure
        self.assertIsInstance(result, RomanoWolfResult)
        self.assertIsInstance(result.rejected_hypotheses, list)
        self.assertIsInstance(result.critical_values, np.ndarray)
        self.assertIsInstance(result.step_down_sequence, list)
        
        # Validate array dimensions
        self.assertEqual(len(result.critical_values), self.n_hypotheses)
        
        # Validate alpha
        self.assertEqual(result.alpha, self.alpha)
        
        # Validate power estimate
        self.assertGreaterEqual(result.power_estimate, 0.0)
        self.assertLessEqual(result.power_estimate, 1.0)
    
    def test_romano_wolf_alternative_tests(self):
        """Test Romano-Wolf with different alternative hypotheses."""
        rw_procedure = RomanoWolfProcedure(alpha=self.alpha, random_state=42)
        
        # Test 'greater' alternative
        result_greater = rw_procedure.stepdown_procedure(
            self.test_statistics,
            self.bootstrap_null_distributions,
            alternative='greater'
        )
        self.assertIsInstance(result_greater, RomanoWolfResult)
        
        # Test 'less' alternative
        result_less = rw_procedure.stepdown_procedure(
            self.test_statistics,
            self.bootstrap_null_distributions,
            alternative='less'
        )
        self.assertIsInstance(result_less, RomanoWolfResult)


class TestBenjaminiHochbergFDR(unittest.TestCase):
    """Test Benjamini-Hochberg FDR control procedures."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.alpha = 0.05
        self.n_hypotheses = 15
        
        # Generate p-values with some signal
        self.p_values = np.random.uniform(0.1, 0.9, self.n_hypotheses)
        self.p_values[:5] = np.random.uniform(0.001, 0.05, 5)  # Add signal
    
    def test_fdr_initialization(self):
        """Test FDR procedure initialization."""
        fdr_procedure = BenjaminiHochbergFDR(alpha=self.alpha)
        
        self.assertEqual(fdr_procedure.alpha, self.alpha)
    
    def test_fdr_procedure(self):
        """Test FDR procedure execution."""
        fdr_procedure = BenjaminiHochbergFDR(alpha=self.alpha)
        
        result = fdr_procedure.fdr_procedure(self.p_values)
        
        # Validate result structure
        self.assertIsInstance(result, FDRResult)
        self.assertIsInstance(result.rejected_hypotheses, list)
        self.assertIsInstance(result.adjusted_p_values, np.ndarray)
        self.assertIsInstance(result.critical_values, np.ndarray)
        
        # Validate array dimensions
        self.assertEqual(len(result.adjusted_p_values), self.n_hypotheses)
        self.assertEqual(len(result.critical_values), self.n_hypotheses)
        
        # Validate alpha and FDR level
        self.assertEqual(result.alpha, self.alpha)
        self.assertGreaterEqual(result.fdr_level, 0.0)
        self.assertLessEqual(result.fdr_level, 1.0)
        
        # Adjusted p-values should be in valid range
        self.assertTrue(np.all(result.adjusted_p_values >= 0.0))
        self.assertTrue(np.all(result.adjusted_p_values <= 1.0))


class TestMultipleTestingController(unittest.TestCase):
    """Test the unified multiple testing controller."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.alpha = 0.05
        self.n_hypotheses = 8
        
        # Generate test statistics and bootstrap distributions
        self.test_statistics = np.random.normal(1, 1, self.n_hypotheses)  # Some signal
        self.bootstrap_nulls = np.random.normal(0, 1, (100, self.n_hypotheses))
        self.p_values = np.random.uniform(0.01, 0.5, self.n_hypotheses)
    
    def test_controller_initialization(self):
        """Test controller initialization."""
        controller = MultipleTestingController(
            alpha=self.alpha,
            method='romano_wolf',
            random_state=42
        )
        
        self.assertEqual(controller.alpha, self.alpha)
        self.assertEqual(controller.method, 'romano_wolf')
    
    def test_romano_wolf_control(self):
        """Test Romano-Wolf error rate control."""
        controller = MultipleTestingController(
            alpha=self.alpha,
            method='romano_wolf',
            random_state=42
        )
        
        result = controller.control_error_rate(
            test_statistics=self.test_statistics,
            bootstrap_null_distributions=self.bootstrap_nulls,
            alternative='two-sided'
        )
        
        self.assertIsInstance(result, MultipleTestingResult)
        self.assertEqual(result.method_used, 'romano_wolf')
        self.assertIsInstance(result.rejected_hypotheses, list)
    
    def test_fdr_control(self):
        """Test FDR error rate control."""
        controller = MultipleTestingController(
            alpha=self.alpha,
            method='fdr_bh',
            random_state=42
        )
        
        result = controller.control_error_rate(
            p_values=self.p_values
        )
        
        self.assertIsInstance(result, MultipleTestingResult)
        self.assertEqual(result.method_used, 'fdr_bh')
        self.assertIsInstance(result.rejected_hypotheses, list)


class TestBootstrapEngine(unittest.TestCase):
    """Test bootstrap engine functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.returns = np.random.normal(0.001, 0.02, 100)
        self.engine = BootstrapEngine(use_gpu=False, random_state=42)
    
    def test_bootstrap_initialization(self):
        """Test bootstrap engine initialization."""
        self.assertFalse(self.engine.use_gpu)
        self.assertEqual(self.engine.random_state, 42)
    
    def test_bootstrap_ttest(self):
        """Test bootstrap t-test."""
        result = self.engine.bootstrap_ttest(
            self.returns,
            null_mean=0.0,
            n_bootstrap=100,
            method='simple'
        )
        
        # Validate result structure
        self.assertIsNotNone(result.statistic)
        self.assertIsNotNone(result.p_value)
        self.assertIsNotNone(result.confidence_interval)
        self.assertIsNotNone(result.effect_size)
        
        # Validate ranges
        self.assertGreaterEqual(result.p_value, 0.0)
        self.assertLessEqual(result.p_value, 1.0)
        
        # Confidence interval should be a tuple
        self.assertIsInstance(result.confidence_interval, tuple)
        self.assertEqual(len(result.confidence_interval), 2)


class TestAdvancedOptimization(unittest.TestCase):
    """Test advanced optimization components."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.config = OptimizationConfig(
            use_gpu=False,
            use_parallel=True,
            random_state=42
        )
    
    def test_optimization_config(self):
        """Test optimization configuration."""
        self.assertFalse(self.config.use_gpu)
        self.assertTrue(self.config.use_parallel)
        self.assertEqual(self.config.random_state, 42)
    
    def test_parallel_bootstrap_engine(self):
        """Test parallel bootstrap engine."""
        engine = ParallelBootstrapEngine(self.config)
        
        # Generate test data
        data = np.random.normal(0, 1, (50, 5))
        
        # Test bootstrap resampling
        result = engine.parallel_bootstrap_resampling(
            data, n_bootstrap=100
        )
        
        self.assertEqual(result.shape, (100, 5))
        self.assertTrue(hasattr(engine, 'last_metrics'))
    
    def test_memory_efficient_cache(self):
        """Test memory-efficient caching."""
        cache = MemoryEfficientCache(max_cache_size_mb=1.0)
        
        # Test storing and retrieving data
        test_data = np.random.normal(0, 1, (100, 10))
        success = cache.put('test_key', test_data)
        self.assertTrue(success)
        
        retrieved = cache.get('test_key')
        self.assertIsNotNone(retrieved)
        np.testing.assert_array_equal(test_data, retrieved)
        
        # Test cache size tracking
        self.assertGreater(cache.current_size_mb, 0)


class TestStrategyValidator(unittest.TestCase):
    """Test high-level strategy validation interface."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        
        # Create synthetic strategy returns
        self.strategy_returns = {
            'Strategy_A': np.random.normal(0.001, 0.02, 100),
            'Strategy_B': np.random.normal(0.0005, 0.015, 100),
            'Strategy_C': np.random.normal(-0.0002, 0.018, 100)
        }
    
    def test_quick_validate_strategies(self):
        """Test quick validation function."""
        result = quick_validate_strategies(
            self.strategy_returns,
            alpha=0.05,
            method='fdr_bh',
            use_gpu=False
        )
        
        # Validate result structure
        self.assertIsNotNone(result.original_result)
        self.assertIsInstance(result.significant_strategies, list)
        self.assertIsInstance(result.insignificant_strategies, list)
        self.assertIsInstance(result.summary_statistics, dict)
        self.assertIsInstance(result.recommendations, list)
    
    def test_strategy_validator(self):
        """Test strategy validator class."""
        validator = StrategyValidator(
            alpha=0.05,
            method='fdr_bh',
            use_gpu=False,
            random_state=42
        )
        
        result = validator.validate_strategy_returns(
            returns_matrix=self.strategy_returns,
            hypothesis_family='returns_vs_zero'
        )
        
        # Validate result
        self.assertIsNotNone(result)
        self.assertEqual(len(result.significant_strategies) + len(result.insignificant_strategies), 3)


class TestIntegrationScenarios(unittest.TestCase):
    """Test integration scenarios combining multiple components."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
    
    def test_complete_workflow(self):
        """Test complete workflow from data to results."""
        # Generate synthetic strategy returns
        n_strategies = 6
        n_days = 100
        
        strategy_returns = {}
        for i in range(n_strategies):
            if i < 2:  # First 2 have positive signal
                daily_returns = np.random.normal(0.002, 0.02, n_days)
            else:  # Rest are noise
                daily_returns = np.random.normal(0.0, 0.02, n_days)
            
            strategy_returns[f'Strategy_{i+1}'] = daily_returns
        
        # Use the high-level interface
        result = quick_validate_strategies(
            strategy_returns,
            alpha=0.05,
            method='auto',
            use_gpu=False
        )
        
        # Validate results
        self.assertIsNotNone(result)
        self.assertEqual(
            len(result.significant_strategies) + len(result.insignificant_strategies),
            n_strategies
        )
        
        # Should have some summary statistics
        self.assertIn('num_strategies', result.summary_statistics)
        self.assertIn('method_used', result.summary_statistics)
        
        # Should have recommendations
        self.assertGreater(len(result.recommendations), 0)


def run_performance_benchmark():
    """Optional performance benchmark."""
    print("Running Phase 6.3 Performance Benchmark...")
    
    # Test different problem sizes
    problem_sizes = [5, 10, 20]
    
    for n_strategies in problem_sizes:
        print(f"\nTesting {n_strategies} strategies:")
        
        # Generate test data
        strategy_returns = {}
        for i in range(n_strategies):
            strategy_returns[f'Strategy_{i+1}'] = np.random.normal(0.001, 0.02, 100)
        
        # Time validation
        start_time = time.time()
        result = quick_validate_strategies(
            strategy_returns,
            alpha=0.05,
            method='fdr_bh',
            use_gpu=False
        )
        validation_time = time.time() - start_time
        
        print(f"  Validation time: {validation_time:.3f}s")
        print(f"  Significant strategies: {len(result.significant_strategies)}")
        print(f"  Method used: {result.original_result.method_used}")


if __name__ == '__main__':
    # Suppress warnings during testing
    warnings.filterwarnings('ignore')
    
    # Run standard test suite
    unittest.main(verbosity=2, exit=False)
    
    # Optionally run performance benchmark
    try:
        run_performance_benchmark()
    except Exception as e:
        print(f"Performance benchmark failed: {e}") 