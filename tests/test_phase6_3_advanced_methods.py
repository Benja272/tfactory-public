"""
Unit Tests for Phase 6.3 Advanced Simulation Methods

This test suite validates the implementation of advanced statistical simulation
methods including Westfall-Young procedures, adaptive FDR, Bayesian testing,
and performance optimization components.
"""

import unittest
import numpy as np
from typing import Dict, List, Iterator
import warnings
import time

# Import Phase 6.3 components
from src.simulation.westfall_young import (
    WestfallYoungProcedure,
    AdaptiveFDRProcedure,
    BayesianMultipleTesting,
    WestfallYoungResult,
    AdaptiveFDRResult
)

from src.simulation.advanced_optimization import (
    ParallelBootstrapEngine,
    StreamingMultipleTesting,
    MemoryEfficientCache,
    GPUAcceleration,
    OptimizationConfig,
    estimate_computational_complexity,
    auto_optimize_config
)


class TestWestfallYoungProcedures(unittest.TestCase):
    """Test Westfall-Young step-down and step-up procedures."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.alpha = 0.05
        self.n_hypotheses = 20
        
        # Generate test p-values with some signal
        self.p_values = np.random.uniform(0.001, 0.999, self.n_hypotheses)
        self.p_values[:5] = np.random.uniform(0.001, 0.01, 5)  # Add some signal
        
        # Generate corresponding test statistics
        self.test_statistics = np.random.normal(0, 1, self.n_hypotheses)
        self.test_statistics[:5] = np.random.normal(2, 1, 5)  # Add signal
    
    def test_westfall_young_step_down_initialization(self):
        """Test Westfall-Young step-down procedure initialization."""
        wy_procedure = WestfallYoungProcedure(
            alpha=self.alpha,
            method='step_down',
            correlation_aware=True,
            random_state=42
        )
        
        self.assertEqual(wy_procedure.alpha, self.alpha)
        self.assertEqual(wy_procedure.method, 'step_down')
        self.assertTrue(wy_procedure.correlation_aware)
        self.assertEqual(wy_procedure.random_state, 42)
    
    def test_westfall_young_step_down_procedure(self):
        """Test Westfall-Young step-down procedure execution."""
        wy_procedure = WestfallYoungProcedure(
            alpha=self.alpha,
            method='step_down',
            random_state=42
        )
        
        result = wy_procedure.westfall_young_procedure(
            self.p_values,
            self.test_statistics,
            n_resamples=100  # Small number for testing
        )
        
        # Validate result structure
        self.assertIsInstance(result, WestfallYoungResult)
        self.assertIsInstance(result.rejected_hypotheses, list)
        self.assertIsInstance(result.adjusted_p_values, np.ndarray)
        self.assertIsInstance(result.critical_values, np.ndarray)
        self.assertIsInstance(result.step_sequence, list)
        
        # Validate array dimensions
        self.assertEqual(len(result.adjusted_p_values), self.n_hypotheses)
        self.assertEqual(len(result.critical_values), self.n_hypotheses)
        
        # Validate alpha and method
        self.assertEqual(result.alpha, self.alpha)
        self.assertEqual(result.method_used, 'step_down')
        
        # Validate power estimate
        self.assertGreaterEqual(result.power_estimate, 0.0)
        self.assertLessEqual(result.power_estimate, 1.0)
    
    def test_westfall_young_step_up_procedure(self):
        """Test Westfall-Young step-up procedure execution."""
        wy_procedure = WestfallYoungProcedure(
            alpha=self.alpha,
            method='step_up',
            random_state=42
        )
        
        result = wy_procedure.westfall_young_procedure(
            self.p_values,
            self.test_statistics,
            n_resamples=100
        )
        
        # Validate result structure
        self.assertIsInstance(result, WestfallYoungResult)
        self.assertEqual(result.method_used, 'step_up')
        
        # Step-up should generally be more powerful than step-down
        # (though not guaranteed in every instance)
        self.assertGreaterEqual(len(result.rejected_hypotheses), 0)
    
    def test_correlation_aware_resampling(self):
        """Test correlation-aware resampling functionality."""
        # Create artificial correlation matrix
        correlation_matrix = np.eye(self.n_hypotheses)
        correlation_matrix[0, 1] = correlation_matrix[1, 0] = 0.5
        
        wy_procedure = WestfallYoungProcedure(
            alpha=self.alpha,
            correlation_aware=True,
            random_state=42
        )
        
        result = wy_procedure.westfall_young_procedure(
            self.p_values,
            self.test_statistics,
            correlation_matrix=correlation_matrix,
            n_resamples=100
        )
        
        self.assertTrue(result.correlation_aware)
        self.assertIsInstance(result.rejected_hypotheses, list)


class TestAdaptiveFDRProcedures(unittest.TestCase):
    """Test adaptive FDR control procedures."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.alpha = 0.05
        self.n_hypotheses = 30
        
        # Generate p-values with known π₀
        self.true_pi0 = 0.7
        self.p_values = []
        
        for i in range(self.n_hypotheses):
            if np.random.random() < self.true_pi0:
                # Null hypothesis: uniform p-value
                p_val = np.random.uniform(0, 1)
            else:
                # Alternative: small p-value
                p_val = np.random.beta(0.5, 5)  # Skewed toward small values
            
            self.p_values.append(max(0.001, min(0.999, p_val)))
        
        self.p_values = np.array(self.p_values)
    
    def test_adaptive_fdr_initialization(self):
        """Test adaptive FDR procedure initialization."""
        adaptive_fdr = AdaptiveFDRProcedure(
            alpha=self.alpha,
            adaptation_method='storey',
            random_state=42
        )
        
        self.assertEqual(adaptive_fdr.alpha, self.alpha)
        self.assertEqual(adaptive_fdr.adaptation_method, 'storey')
        self.assertEqual(adaptive_fdr.random_state, 42)
    
    def test_storey_pi0_estimation(self):
        """Test Storey's π₀ estimation method."""
        adaptive_fdr = AdaptiveFDRProcedure(
            adaptation_method='storey',
            random_state=42
        )
        
        result = adaptive_fdr.adaptive_fdr_control(self.p_values)
        
        # Validate result structure
        self.assertIsInstance(result, AdaptiveFDRResult)
        self.assertIsInstance(result.rejected_hypotheses, list)
        self.assertIsInstance(result.estimated_pi0, float)
        
        # π₀ estimate should be reasonable
        self.assertGreater(result.estimated_pi0, 0.0)
        self.assertLessEqual(result.estimated_pi0, 1.0)
        
        # Should be somewhat close to true π₀ (within reasonable range)
        self.assertLess(abs(result.estimated_pi0 - self.true_pi0), 0.3)
    
    def test_bootstrap_pi0_estimation(self):
        """Test bootstrap π₀ estimation method."""
        adaptive_fdr = AdaptiveFDRProcedure(
            adaptation_method='bootstrap',
            random_state=42
        )
        
        result = adaptive_fdr.adaptive_fdr_control(self.p_values)
        
        self.assertEqual(result.adaptation_method, 'bootstrap')
        self.assertIsInstance(result.estimated_pi0, float)
        self.assertGreater(result.estimated_pi0, 0.0)
        self.assertLessEqual(result.estimated_pi0, 1.0)
    
    def test_two_stage_pi0_estimation(self):
        """Test two-stage π₀ estimation method."""
        adaptive_fdr = AdaptiveFDRProcedure(
            adaptation_method='two_stage',
            random_state=42
        )
        
        result = adaptive_fdr.adaptive_fdr_control(self.p_values)
        
        self.assertEqual(result.adaptation_method, 'two_stage')
        self.assertIsInstance(result.estimated_pi0, float)
    
    def test_sequential_adaptive_fdr(self):
        """Test sequential adaptive FDR control."""
        adaptive_fdr = AdaptiveFDRProcedure(
            adaptation_method='storey',
            random_state=42
        )
        
        result = adaptive_fdr.adaptive_fdr_control(
            self.p_values,
            sequential=True,
            stopping_criterion='fixed_horizon'
        )
        
        self.assertEqual(result.method_used, 'sequential')
        self.assertIsNotNone(result.stopping_time)
        self.assertLessEqual(result.stopping_time, self.n_hypotheses)


class TestBayesianMultipleTesting(unittest.TestCase):
    """Test Bayesian multiple testing approaches."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.alpha = 0.05
        self.n_hypotheses = 25
        
        # Generate test statistics from known mixture
        self.test_statistics = []
        self.true_states = []  # True if null
        
        for i in range(self.n_hypotheses):
            if np.random.random() < 0.6:
                # Null: N(0, 1)
                test_stat = np.random.normal(0, 1)
                self.true_states.append(True)
            else:
                # Alternative: N(±2, 1)
                effect = np.random.choice([-2, 2])
                test_stat = np.random.normal(effect, 1)
                self.true_states.append(False)
            
            self.test_statistics.append(test_stat)
        
        self.test_statistics = np.array(self.test_statistics)
        self.true_states = np.array(self.true_states)
    
    def test_empirical_bayes_posterior(self):
        """Test empirical Bayes posterior computation."""
        bayes_test = BayesianMultipleTesting(
            alpha=self.alpha,
            prior_type='beta_uniform',
            random_state=42
        )
        
        result = bayes_test.bayesian_fdr_control(self.test_statistics)
        
        # Validate result structure
        self.assertIn('rejected_hypotheses', result)
        self.assertIn('posterior_null_probabilities', result)
        self.assertIn('bayesian_fdr', result)
        
        # Validate posterior probabilities
        posterior_probs = result['posterior_null_probabilities']
        self.assertEqual(len(posterior_probs), self.n_hypotheses)
        self.assertTrue(np.all(posterior_probs >= 0.0))
        self.assertTrue(np.all(posterior_probs <= 1.0))
        
        # Bayesian FDR should be reasonable
        bayesian_fdr = result['bayesian_fdr']
        self.assertGreaterEqual(bayesian_fdr, 0.0)
        self.assertLessEqual(bayesian_fdr, 1.0)
    
    def test_spike_slab_mcmc(self):
        """Test spike-and-slab MCMC approach."""
        bayes_test = BayesianMultipleTesting(
            alpha=self.alpha,
            prior_type='spike_slab',
            random_state=42
        )
        
        # Use small MCMC for testing
        result = bayes_test.bayesian_fdr_control(
            self.test_statistics,
            n_mcmc=500,
            burnin=100
        )
        
        self.assertIn('rejected_hypotheses', result)
        self.assertIn('posterior_null_probabilities', result)
        self.assertEqual(result['method_used'], 'bayesian_spike_slab')
    
    def test_normal_mixture_em(self):
        """Test normal mixture EM algorithm."""
        bayes_test = BayesianMultipleTesting(
            alpha=self.alpha,
            prior_type='normal_mixture',
            random_state=42
        )
        
        result = bayes_test.bayesian_fdr_control(self.test_statistics)
        
        self.assertIn('rejected_hypotheses', result)
        self.assertEqual(result['method_used'], 'bayesian_normal_mixture')


class TestAdvancedOptimization(unittest.TestCase):
    """Test performance optimization components."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.config = OptimizationConfig(
            use_parallel=True,
            max_workers=2,
            chunk_size=10,
            random_state=42
        )
    
    def test_optimization_config(self):
        """Test optimization configuration."""
        config = OptimizationConfig(
            use_parallel=True,
            memory_limit_gb=4.0,
            approximation_threshold=5000
        )
        
        self.assertTrue(config.use_parallel)
        self.assertEqual(config.memory_limit_gb, 4.0)
        self.assertEqual(config.approximation_threshold, 5000)
    
    def test_parallel_bootstrap_engine(self):
        """Test parallel bootstrap engine."""
        engine = ParallelBootstrapEngine(self.config)
        
        # Generate synthetic data
        n_samples, n_hypotheses = 50, 10
        data = np.random.normal(0, 1, (n_samples, n_hypotheses))
        
        def mean_statistic(x):
            return np.mean(x)
        
        # Test bootstrap resampling
        bootstrap_results = engine.parallel_bootstrap_resampling(
            data,
            n_bootstrap=20,
            statistic_func=mean_statistic
        )
        
        # Validate results
        self.assertEqual(bootstrap_results.shape, (20, n_hypotheses))
        self.assertFalse(np.any(np.isnan(bootstrap_results)))
    
    def test_computational_complexity_estimation(self):
        """Test computational complexity estimation."""
        complexity = estimate_computational_complexity(
            n_hypotheses=1000,
            n_bootstrap=500,
            method='westfall_young'
        )
        
        # Validate complexity metrics
        self.assertIn('estimated_runtime_seconds', complexity)
        self.assertIn('estimated_memory_mb', complexity)
        self.assertIn('recommended_parallel', complexity)
        self.assertIn('recommended_approximation', complexity)
        
        # Values should be reasonable
        self.assertGreater(complexity['estimated_runtime_seconds'], 0)
        self.assertGreater(complexity['estimated_memory_mb'], 0)
        self.assertIsInstance(complexity['recommended_parallel'], bool)
        self.assertIsInstance(complexity['recommended_approximation'], bool)
    
    def test_auto_optimize_config(self):
        """Test automatic configuration optimization."""
        auto_config = auto_optimize_config(
            n_hypotheses=2000,
            n_bootstrap=1000,
            available_memory_gb=8.0
        )
        
        # Validate configuration
        self.assertIsInstance(auto_config, OptimizationConfig)
        self.assertTrue(auto_config.use_parallel)  # Should recommend parallel for large problems
        self.assertGreater(auto_config.chunk_size, 0)
        self.assertLessEqual(auto_config.memory_limit_gb, 8.0 * 0.8)  # Conservative usage
    
    def test_memory_efficient_cache(self):
        """Test memory-efficient caching system."""
        cache = MemoryEfficientCache(max_cache_size_mb=1.0)
        
        # Test cache operations
        test_array = np.random.normal(0, 1, (10, 10))
        
        # Store array
        success = cache.put("test_key", test_array)
        self.assertTrue(success)
        
        # Retrieve array
        retrieved = cache.get("test_key")
        self.assertIsNotNone(retrieved)
        np.testing.assert_array_equal(test_array, retrieved)
        
        # Test cache size tracking
        self.assertGreater(cache.current_size_mb, 0)
        
        # Clear cache
        cache.clear()
        self.assertEqual(cache.current_size_mb, 0.0)
        self.assertEqual(len(cache.cache), 0)
    
    def test_gpu_acceleration_availability(self):
        """Test GPU acceleration availability check."""
        gpu_accel = GPUAcceleration()
        
        # Should return boolean for availability
        is_available = gpu_accel.is_available()
        self.assertIsInstance(is_available, bool)
        
        # If not available, should handle gracefully
        if not is_available:
            with self.assertRaises(RuntimeError):
                gpu_accel.gpu_bootstrap_resampling(
                    np.random.normal(0, 1, (100, 10)),
                    n_bootstrap=50
                )


class TestStreamingMultipleTesting(unittest.TestCase):
    """Test streaming multiple testing algorithms."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.config = OptimizationConfig(cache_size=20, random_state=42)
    
    def test_streaming_initialization(self):
        """Test streaming multiple testing initialization."""
        streaming = StreamingMultipleTesting(self.config)
        
        self.assertEqual(streaming.processed_count, 0)
        self.assertEqual(streaming.rejected_count, 0)
        self.assertEqual(streaming.running_fdr_estimate, 0.0)
    
    def test_alpha_investing_procedure(self):
        """Test alpha-investing streaming procedure."""
        streaming = StreamingMultipleTesting(self.config)
        
        # Generate simple p-value stream
        def p_value_stream():
            p_values = [0.001, 0.3, 0.02, 0.8, 0.005]
            for p in p_values:
                yield p
        
        # Process stream
        results = list(streaming.online_fdr_control(
            p_value_stream(),
            alpha=0.05,
            method='alpha_investing'
        ))
        
        # Validate results
        self.assertEqual(len(results), 5)
        
        for i, (reject, stats) in enumerate(results):
            self.assertIsInstance(reject, bool)
            self.assertIsInstance(stats, dict)
            self.assertIn('alpha_threshold', stats)
            self.assertIn('processed_count', stats)
            self.assertEqual(stats['processed_count'], i + 1)
    
    def test_lord_procedure(self):
        """Test LORD streaming procedure."""
        streaming = StreamingMultipleTesting(self.config)
        
        def p_value_stream():
            return [0.002, 0.4, 0.01, 0.9, 0.003]
        
        results = list(streaming.online_fdr_control(
            iter(p_value_stream()),
            alpha=0.05,
            method='lord'
        ))
        
        self.assertEqual(len(results), 5)
        
        # Check that method is correctly recorded
        for reject, stats in results:
            self.assertEqual(stats['method'], 'lord')
    
    def test_addis_procedure(self):
        """Test ADDIS streaming procedure."""
        streaming = StreamingMultipleTesting(self.config)
        
        def p_value_stream():
            return [0.001, 0.5, 0.008, 0.7, 0.002]
        
        results = list(streaming.online_fdr_control(
            iter(p_value_stream()),
            alpha=0.05,
            method='addis'
        ))
        
        self.assertEqual(len(results), 5)
        
        # Check ADDIS-specific statistics
        for reject, stats in results:
            self.assertEqual(stats['method'], 'addis')
            self.assertIn('pi0_estimate', stats)


class TestIntegrationScenarios(unittest.TestCase):
    """Test integration scenarios combining multiple Phase 6.3 components."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
    
    def test_large_hypothesis_set_workflow(self):
        """Test workflow for large hypothesis sets."""
        n_hypotheses = 100
        
        # Generate p-values
        p_values = np.random.uniform(0.001, 0.999, n_hypotheses)
        p_values[:10] = np.random.uniform(0.001, 0.01, 10)  # Add signal
        
        # Test complexity estimation
        complexity = estimate_computational_complexity(
            n_hypotheses, 1000, 'westfall_young'
        )
        self.assertIsInstance(complexity, dict)
        
        # Test adaptive FDR
        adaptive_fdr = AdaptiveFDRProcedure(random_state=42)
        result = adaptive_fdr.adaptive_fdr_control(p_values)
        
        self.assertIsInstance(result, AdaptiveFDRResult)
        self.assertGreater(len(result.rejected_hypotheses), 0)
    
    def test_method_comparison_scenario(self):
        """Test scenario comparing different methods."""
        n_hypotheses = 50
        test_statistics = np.random.normal(0, 1, n_hypotheses)
        test_statistics[:8] = np.random.normal(2, 1, 8)  # Add signal
        
        p_values = 2 * (1 - np.abs(test_statistics) / 3)  # Approximate p-values
        p_values = np.clip(p_values, 0.001, 0.999)
        
        # Test Westfall-Young
        wy_procedure = WestfallYoungProcedure(
            method='step_down',
            random_state=42
        )
        wy_result = wy_procedure.westfall_young_procedure(
            p_values, test_statistics, n_resamples=100
        )
        
        # Test Adaptive FDR
        adaptive_fdr = AdaptiveFDRProcedure(random_state=42)
        fdr_result = adaptive_fdr.adaptive_fdr_control(p_values)
        
        # Test Bayesian
        bayes_test = BayesianMultipleTesting(
            prior_type='beta_uniform',
            random_state=42
        )
        bayes_result = bayes_test.bayesian_fdr_control(test_statistics)
        
        # All methods should find some signal
        self.assertGreater(len(wy_result.rejected_hypotheses), 0)
        self.assertGreater(len(fdr_result.rejected_hypotheses), 0)
        self.assertGreater(len(bayes_result['rejected_hypotheses']), 0)


def run_performance_benchmark():
    """Optional performance benchmark (not part of standard test suite)."""
    print("Running Phase 6.3 Performance Benchmark...")
    
    # Test different problem sizes
    problem_sizes = [50, 100, 200]
    
    for n_hypotheses in problem_sizes:
        print(f"\nTesting {n_hypotheses} hypotheses:")
        
        # Generate test data
        p_values = np.random.uniform(0, 1, n_hypotheses)
        test_statistics = np.random.normal(0, 1, n_hypotheses)
        
        # Time Westfall-Young
        start_time = time.time()
        wy_procedure = WestfallYoungProcedure(random_state=42)
        wy_result = wy_procedure.westfall_young_procedure(
            p_values, test_statistics, n_resamples=500
        )
        wy_time = time.time() - start_time
        
        # Time Adaptive FDR
        start_time = time.time()
        adaptive_fdr = AdaptiveFDRProcedure(random_state=42)
        fdr_result = adaptive_fdr.adaptive_fdr_control(p_values)
        fdr_time = time.time() - start_time
        
        print(f"  Westfall-Young: {wy_time:.3f}s ({len(wy_result.rejected_hypotheses)} rejections)")
        print(f"  Adaptive FDR:   {fdr_time:.3f}s ({len(fdr_result.rejected_hypotheses)} rejections)")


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