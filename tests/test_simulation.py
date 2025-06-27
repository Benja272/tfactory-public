"""
Unit tests for Phase 6.1: Bootstrap Engine

Tests for autocorrelation detection, bootstrap resampling, confidence intervals,
and statistical tests with known theoretical results.
"""

import numpy as np
import pytest
from src.simulation import BootstrapEngine, BootstrapResult, AutocorrelationDetector
from src.simulation import StatisticalTests, ConfidenceIntervals


class TestAutocorrelationDetector:
    """Test autocorrelation detection functionality."""
    
    def test_no_autocorrelation(self):
        """Test detection on white noise (no autocorrelation)."""
        np.random.seed(42)
        data = np.random.normal(0, 1, 100)
        
        detector = AutocorrelationDetector()
        autocorr = detector.detect_autocorrelation(data)
        
        # Should be close to zero for white noise
        assert abs(autocorr) < 0.2
    
    def test_strong_autocorrelation(self):
        """Test detection on AR(1) process with strong autocorrelation."""
        np.random.seed(42)
        n = 100
        rho = 0.8
        
        # Generate AR(1) process: x_t = rho * x_{t-1} + epsilon_t
        data = np.zeros(n)
        data[0] = np.random.normal()
        for i in range(1, n):
            data[i] = rho * data[i-1] + np.random.normal(0, 0.5)
        
        detector = AutocorrelationDetector()
        autocorr = detector.detect_autocorrelation(data)
        
        # Should detect strong positive autocorrelation
        assert autocorr > 0.5
    
    def test_method_recommendation(self):
        """Test bootstrap method recommendation based on autocorrelation."""
        detector = AutocorrelationDetector()
        
        # White noise -> simple bootstrap
        np.random.seed(42)
        white_noise = np.random.normal(0, 1, 100)
        method = detector.recommend_method(white_noise, threshold=0.1)
        assert method == 'simple'
        
        # Strong autocorrelation -> stationary bootstrap
        # Create highly autocorrelated data
        rho = 0.9
        autocorr_data = np.zeros(100)
        autocorr_data[0] = np.random.normal()
        for i in range(1, 100):
            autocorr_data[i] = rho * autocorr_data[i-1] + np.random.normal(0, 0.1)
        
        method = detector.recommend_method(autocorr_data, threshold=0.1)
        assert method in ['block', 'stationary']
    
    def test_edge_cases(self):
        """Test edge cases for autocorrelation detection."""
        detector = AutocorrelationDetector()
        
        # Very short data
        short_data = np.array([1.0, 2.0])
        autocorr = detector.detect_autocorrelation(short_data)
        assert isinstance(autocorr, float)
        
        # Constant data
        constant_data = np.ones(50)
        autocorr = detector.detect_autocorrelation(constant_data)
        assert autocorr == 0.0


class TestStatisticalTests:
    """Test statistical test functions."""
    
    def test_one_sample_ttest_known_result(self):
        """Test t-test with known theoretical result."""
        # Normal distribution with known mean
        np.random.seed(42)
        true_mean = 2.0
        data = np.random.normal(true_mean, 1.0, 100)
        
        tests = StatisticalTests()
        t_stat, p_value = tests.one_sample_ttest(data, null_mean=0.0)
        
        # Should reject null hypothesis (mean = 0) strongly
        assert abs(t_stat) > 2.0  # Large t-statistic
        assert p_value < 0.05  # Significant p-value
    
    def test_cohens_d_calculation(self):
        """Test Cohen's d effect size calculation."""
        tests = StatisticalTests()
        
        # Known effect size
        data = np.array([1.0, 1.5, 2.0, 1.8, 2.2])  # Mean ≈ 1.7, std ≈ 0.45
        effect_size = tests.cohens_d(data, null_mean=0.0)
        
        expected_d = 1.7 / np.std(data, ddof=1)
        assert abs(effect_size - expected_d) < 0.01
    
    def test_power_estimation(self):
        """Test statistical power estimation."""
        tests = StatisticalTests()
        
        # Large effect should have high power
        power_large = tests.estimate_power(effect_size=1.0, sample_size=100)
        assert power_large > 0.8
        
        # Small effect should have low power
        power_small = tests.estimate_power(effect_size=0.1, sample_size=20)
        assert power_small < 0.3
    
    def test_sample_size_recommendation(self):
        """Test sample size recommendation."""
        tests = StatisticalTests()
        
        # Large effect should need smaller sample
        n_large = tests.recommend_sample_size(effect_size=1.0, desired_power=0.8)
        assert n_large < 100
        
        # Small effect should need larger sample
        n_small = tests.recommend_sample_size(effect_size=0.2, desired_power=0.8)
        assert n_small > n_large
    
    def test_bootstrap_p_value(self):
        """Test bootstrap p-value calculation."""
        tests = StatisticalTests()
        
        # Create bootstrap distribution centered at zero
        np.random.seed(42)
        bootstrap_dist = np.random.normal(0, 1, 1000)
        
        # Test statistic far from zero should have small p-value
        p_value = tests.bootstrap_p_value(3.0, bootstrap_dist, 'two-tailed')
        assert p_value < 0.01
        
        # Test statistic near zero should have large p-value
        p_value = tests.bootstrap_p_value(0.1, bootstrap_dist, 'two-tailed')
        assert p_value > 0.05


class TestConfidenceIntervals:
    """Test confidence interval methods."""
    
    def test_percentile_interval(self):
        """Test percentile confidence interval."""
        np.random.seed(42)
        bootstrap_dist = np.random.normal(0, 1, 1000)
        
        ci = ConfidenceIntervals()
        lower, upper = ci.percentile_interval(bootstrap_dist, confidence_level=0.95)
        
        # Should contain roughly 95% of the distribution
        assert lower < np.percentile(bootstrap_dist, 5)
        assert upper > np.percentile(bootstrap_dist, 95)
        assert lower < upper
    
    def test_confidence_interval_coverage(self):
        """Test that confidence intervals have correct coverage."""
        np.random.seed(42)
        
        # Simulate many bootstrap distributions
        coverage_count = 0
        n_simulations = 100
        true_mean = 1.0
        
        ci = ConfidenceIntervals()
        
        for _ in range(n_simulations):
            # Generate sample and bootstrap distribution
            sample = np.random.normal(true_mean, 1.0, 50)
            bootstrap_dist = np.random.normal(np.mean(sample), np.std(sample)/np.sqrt(50), 1000)
            
            # Calculate confidence interval
            lower, upper = ci.percentile_interval(bootstrap_dist, confidence_level=0.95)
            
            # Check if true mean is covered
            if lower <= true_mean <= upper:
                coverage_count += 1
        
        coverage_rate = coverage_count / n_simulations
        # Should be approximately 95% (allow some variation due to simulation)
        assert 0.85 <= coverage_rate <= 1.0


class TestBootstrapEngine:
    """Test the main bootstrap engine."""
    
    def test_initialization(self):
        """Test bootstrap engine initialization."""
        engine = BootstrapEngine(use_scipy=True, autocorr_threshold=0.15, random_state=42)
        
        assert engine.autocorr_threshold == 0.15
        assert engine.confidence_level == 0.95  # default
        assert engine.random_state == 42
    
    def test_simple_bootstrap_resampling(self):
        """Test simple bootstrap resampling."""
        np.random.seed(42)
        data = np.array([1, 2, 3, 4, 5])
        
        engine = BootstrapEngine(random_state=42)
        bootstrap_samples = engine.resample(data, n_bootstrap=100, method='simple')
        
        assert bootstrap_samples.shape == (100, 5)
        # All values should be from original data
        for sample in bootstrap_samples:
            assert all(val in data for val in sample)
    
    def test_block_bootstrap_resampling(self):
        """Test block bootstrap resampling."""
        np.random.seed(42)
        data = np.arange(20)  # Sequential data to test block structure
        
        engine = BootstrapEngine(random_state=42)
        bootstrap_samples = engine.resample(data, n_bootstrap=10, method='block')
        
        assert bootstrap_samples.shape == (10, 20)
        # Should preserve some sequential structure (this is a rough test)
        # In practice, this would need more sophisticated validation
    
    def test_auto_method_selection(self):
        """Test automatic bootstrap method selection."""
        engine = BootstrapEngine(random_state=42)
        
        # White noise should use simple bootstrap
        np.random.seed(42)
        white_noise = np.random.normal(0, 1, 100)
        samples_simple = engine.resample(white_noise, n_bootstrap=10, method='auto')
        
        # Should work without errors
        assert samples_simple.shape == (10, 100)
    
    def test_bootstrap_ttest_comprehensive(self):
        """Test comprehensive bootstrap t-test."""
        # Generate data with known properties
        np.random.seed(42)
        true_mean = 1.5
        data = np.random.normal(true_mean, 1.0, 50)
        
        engine = BootstrapEngine(random_state=42)
        result = engine.bootstrap_ttest(
            data, 
            null_mean=0.0, 
            n_bootstrap=1000,
            method='simple',
            ci_method='percentile'
        )
        
        # Validate result structure
        assert isinstance(result, BootstrapResult)
        assert result.p_value > 0.0
        assert result.p_value < 0.05  # Should reject null
        assert len(result.confidence_interval) == 2
        assert result.confidence_interval[0] < result.confidence_interval[1]
        assert result.effect_size > 0  # Positive effect
        assert 0 <= result.statistical_power <= 1
        assert result.method_used in ['simple', 'block', 'stationary']
        assert result.sample_size_recommendation > 0
        assert len(result.bootstrap_distribution) == 1000
    
    def test_bootstrap_ttest_null_case(self):
        """Test bootstrap t-test under null hypothesis."""
        # Generate data from null distribution
        np.random.seed(42)
        data = np.random.normal(0.0, 1.0, 100)
        
        engine = BootstrapEngine(random_state=42)
        result = engine.bootstrap_ttest(data, null_mean=0.0, n_bootstrap=1000)
        
        # Should not reject null hypothesis
        assert result.p_value > 0.05
        assert abs(result.effect_size) < 0.3  # Small effect size
    
    def test_confidence_interval_method(self):
        """Test confidence interval computation."""
        np.random.seed(42)
        data = np.random.normal(2.0, 1.0, 100)
        
        engine = BootstrapEngine(random_state=42)
        
        # Test different CI methods
        ci_percentile = engine.confidence_interval(
            np.mean, data, n_bootstrap=1000, method='percentile'
        )
        
        ci_bc = engine.confidence_interval(
            np.mean, data, n_bootstrap=1000, method='bc'
        )
        
        # Both should be reasonable intervals around the mean
        sample_mean = np.mean(data)
        assert ci_percentile[0] < sample_mean < ci_percentile[1]
        assert ci_bc[0] < sample_mean < ci_bc[1]
    
    def test_edge_cases(self):
        """Test edge cases and error handling."""
        engine = BootstrapEngine()
        
        # Empty data should raise error
        with pytest.raises(ValueError):
            engine.bootstrap_ttest(np.array([]))
        
        # Very small data should still work
        small_data = np.array([1.0, 2.0, 3.0])
        result = engine.bootstrap_ttest(small_data, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)


# Integration test with realistic trading data
class TestTradingDataSimulation:
    """Test bootstrap engine with simulated trading returns."""
    
    def test_realistic_trading_returns(self):
        """Test with realistic trading return characteristics."""
        np.random.seed(42)
        
        # Simulate daily returns with typical characteristics:
        # - Small positive mean (annualized ~5% return)
        # - Realistic volatility (~15% annualized)
        # - Some autocorrelation (momentum effect)
        n_days = 252  # One year of trading days
        daily_return_mean = 0.05 / 252  # 5% annual return
        daily_volatility = 0.15 / np.sqrt(252)  # 15% annual volatility
        
        # Add some autocorrelation
        returns = np.zeros(n_days)
        returns[0] = np.random.normal(daily_return_mean, daily_volatility)
        for i in range(1, n_days):
            momentum = 0.1 * returns[i-1]  # Small momentum effect
            returns[i] = np.random.normal(daily_return_mean + momentum, daily_volatility)
        
        engine = BootstrapEngine(random_state=42)
        result = engine.bootstrap_ttest(
            returns, 
            null_mean=0.0,  # Test if returns significantly different from zero
            n_bootstrap=2000,
            method='auto'  # Should choose block bootstrap due to autocorrelation
        )
        
        # Validate realistic results
        assert isinstance(result, BootstrapResult)
        # With small but positive mean and autocorrelation, should detect some structure
        assert result.autocorrelation != 0.0
        # Method should likely be block or stationary due to autocorrelation
        assert result.method_used in ['block', 'stationary']
        # Effect size should be small but measurable
        assert 0 <= abs(result.effect_size) <= 2.0
        
        print(f"Trading simulation results:")
        print(f"  Method used: {result.method_used}")
        print(f"  Autocorrelation: {result.autocorrelation:.4f}")
        print(f"  P-value: {result.p_value:.4f}")
        print(f"  Effect size: {result.effect_size:.4f}")
        print(f"  Statistical power: {result.statistical_power:.4f}")
        print(f"  95% CI: [{result.confidence_interval[0]:.6f}, {result.confidence_interval[1]:.6f}]")


if __name__ == "__main__":
    # Run tests when script is executed directly
    pytest.main([__file__, "-v"]) 